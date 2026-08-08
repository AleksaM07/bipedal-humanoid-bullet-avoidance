"""Authoritative vectorized Phase 1 AMP/PPO production trainer.

Update order is fixed:
1. collect a real vectorized MJX rollout with the current policy;
2. extract policy AMP windows and insert a sampled subset into replay;
3. sample expert/replay windows and update the discriminator;
4. compute normalized, stopped-gradient style rewards once;
5. freeze the resulting PPO transition reward tensor;
6. update actor, critic, and PPO optimizer for all configured PPO epochs.

The stored transition is never rescored between PPO epochs.
"""

from __future__ import annotations

import json
import hashlib
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from brax.training import types
from brax.training.acme import running_statistics
from brax.training.agents.ppo import losses, networks
from flax import serialization

from amp.loss import flatten_windows, style_reward
from amp.normalizer import normalize
from amp.trainer import (
    amp_discriminator_update_jax,
    amp_policy_sample_jax,
    amp_replay_insert_jax,
    create_amp_state,
)
from amp.types import AMPConfig, AMPTrainState
from motion.features import extract_policy_motion_features
from motion.sampler import sample_motion_windows
from phase1_profiling import Phase1Profiler


@dataclass(frozen=True)
class ProductionAMPConfig:
    """Resolved production update settings."""

    amp: AMPConfig
    rollout_length: int
    ppo_learning_rate: float
    entropy_cost: float
    discounting: float
    gae_lambda: float
    clipping_epsilon: float
    vf_loss_coefficient: float
    reward_scaling: float
    max_grad_norm: float
    ppo_epochs: int
    num_minibatches: int = 1
    normalize_advantage: bool = True


@dataclass
class ProductionAMPState:
    """Complete resumable Phase 1 train state."""

    ppo_params: losses.PPONetworkParams
    ppo_optimizer_state: optax.OptState
    observation_normalizer: running_statistics.RunningStatisticsState
    amp_state: AMPTrainState
    env_state: Any
    rng: jax.Array
    update_step: int
    environment_transitions: int


@dataclass
class ProductionRuntime:
    """Stable JIT kernels and device-resident motion arrays for one run."""

    kernels: dict[str, Any]
    dataset_arrays: tuple[jax.Array, jax.Array, jax.Array]
    compiled: dict[tuple[str, str], Any]

    def execute(
        self,
        name: str,
        *args: Any,
        profiler: Phase1Profiler | None,
        update_index: int,
        transition_count: int,
        stage: str,
    ) -> Any:
        """Compile once per static signature, then execute a named kernel."""
        signature = _shape_signature(args)
        cache_key = (name, signature)
        if cache_key not in self.compiled:
            if profiler is not None:
                profiler.record_compile_signature(name, signature)
                with profiler.stage(
                    f"compile/{name}",
                    update_index=update_index,
                    transition_count=transition_count,
                    capture_memory=profiler.profile_training,
                ):
                    self.compiled[cache_key] = self.kernels[name].lower(
                        *args
                    ).compile()
            else:
                self.compiled[cache_key] = self.kernels[name].lower(*args).compile()
        compiled = self.compiled[cache_key]
        executor = compiled if compiled is not None else self.kernels[name]
        if profiler is None:
            try:
                return executor(*args)
            except Exception as exc:
                if not _is_compiled_callable_warp_mismatch(exc):
                    raise
                self.compiled[cache_key] = None
                return self.kernels[name](*args)
        with profiler.stage(
            stage,
            update_index=update_index,
            transition_count=transition_count,
            synchronize_result=True,
        ) as set_result:
            try:
                result = executor(*args)
            except Exception as exc:
                if not _is_compiled_callable_warp_mismatch(exc):
                    raise
                self.compiled[cache_key] = None
                result = self.kernels[name](*args)
            set_result(result)
        return result


def _is_compiled_callable_warp_mismatch(exc: Exception) -> bool:
    """Detect JAX compiled-call ABI mismatches with closed-over Warp constants."""
    message = str(exc)
    return (
        "Computation compiled for" in message
        and "inputs but called with" in message
    ) or (
        "BatchTracer" in message
        and "not a valid JAX type" in message
    )


def _shape_signature(value: Any) -> str:
    leaves = jax.tree_util.tree_leaves(value)
    details = ";".join(
        f"{tuple(getattr(leaf, 'shape', ()))}:{getattr(leaf, 'dtype', type(leaf).__name__)}"
        for leaf in leaves
    )
    digest = hashlib.sha256(details.encode("utf-8")).hexdigest()[:16]
    return f"leaves={len(leaves)},sha256={digest}"


def _replace_reward(
    transition: types.Transition,
    reward: jax.Array,
) -> types.Transition:
    return types.Transition(
        observation=transition.observation,
        action=transition.action,
        reward=reward,
        discount=transition.discount,
        next_observation=transition.next_observation,
        extras=transition.extras,
    )


def create_production_state(
    rng: jax.Array,
    *,
    env: Any,
    wrapped_env: Any,
    num_envs: int,
    dataset: Any,
    config: ProductionAMPConfig,
    network_config: dict[str, Any],
    profiler: Phase1Profiler | None = None,
) -> tuple[networks.PPONetworks, optax.GradientTransformation, Any, ProductionAMPState]:
    """Initialize vectorized environment, PPO, normalizer, and AMP state."""
    rng, reset_key, policy_key, value_key, amp_key = jax.random.split(rng, 5)
    stage = profiler.stage if profiler is not None else None

    # Match the physics-only Warp smoke path: do not run an eager single-env
    # reset before jit(vmap(reset)). Eager forward on the shared Warp contact
    # buffers is what made production leak int32[naconmax] BatchTracers even
    # after the reset-template fix.
    refresh_template = getattr(env, "_refresh_reset_data_template", None)
    if callable(refresh_template):
        refresh_template()

    reset_keys = jax.random.split(reset_key, num_envs)
    batch_context = (
        stage("env/reset_batch", update_index=0, capture_memory=True)
        if stage
        else nullcontext()
    )
    with batch_context:
        env_state = jax.jit(wrapped_env.reset)(reset_keys)
        jax.block_until_ready(env_state.reward)
    sample_obs = jax.tree_util.tree_map(lambda value: value[0], env_state.obs)
    observation_size = jax.tree_util.tree_map(lambda value: value.shape, sample_obs)

    network_context = stage("ppo/create_networks", update_index=0) if stage else nullcontext()
    with network_context:
        ppo_networks = networks.make_ppo_networks(
            observation_size,
            env.action_size,
            preprocess_observations_fn=running_statistics.normalize,
            **network_config,
        )
    actor_context = stage("ppo/init_actor", update_index=0) if stage else nullcontext()
    with actor_context:
        policy_params = ppo_networks.policy_network.init(policy_key)
    critic_context = stage("ppo/init_critic", update_index=0) if stage else nullcontext()
    with critic_context:
        value_params = ppo_networks.value_network.init(value_key)
    ppo_params = losses.PPONetworkParams(
        policy=policy_params,
        value=value_params,
    )
    optimizer_context = stage("ppo/init_optimizer", update_index=0) if stage else nullcontext()
    with optimizer_context:
        ppo_optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.ppo_learning_rate),
        )
        ppo_optimizer_state = ppo_optimizer.init(ppo_params)
    observation_normalizer = running_statistics.init_state(
        sample_obs,
        std_eps=1e-3,
    )
    input_dim = int(dataset.features.shape[-1]) * config.amp.window_length
    amp_context = stage("amp/init_discriminator", update_index=0) if stage else nullcontext()
    with amp_context:
        _, _, amp_state = create_amp_state(amp_key, config.amp, input_dim)
    state = ProductionAMPState(
        ppo_params=ppo_params,
        ppo_optimizer_state=ppo_optimizer_state,
        observation_normalizer=observation_normalizer,
        amp_state=amp_state,
        env_state=env_state,
        rng=rng,
        update_step=0,
        environment_transitions=0,
    )
    return ppo_networks, ppo_optimizer, wrapped_env, state


def collect_vectorized_rollout(
    *,
    wrapped_env: Any,
    ppo_networks: networks.PPONetworks,
    state: ProductionAMPState,
    feature_layout: dict[str, Any],
    rollout_length: int,
) -> tuple[Any, types.Transition, jax.Array, jax.Array]:
    """Collect actual transitions with a non-unrolled JAX scan."""

    def rollout_step(carry, _):
        current, rng = carry
        rng, action_key = jax.random.split(rng)
        logits = ppo_networks.policy_network.apply(
            state.observation_normalizer,
            state.ppo_params.policy,
            current.obs,
        )
        raw_action = ppo_networks.parametric_action_distribution.sample_no_postprocessing(
            logits,
            action_key,
        )
        action = ppo_networks.parametric_action_distribution.postprocess(raw_action)
        log_prob = ppo_networks.parametric_action_distribution.log_prob(
            logits,
            raw_action,
        )
        value = ppo_networks.value_network.apply(
            state.observation_normalizer,
            state.ppo_params.value,
            current.obs,
        )
        phi_t = extract_policy_motion_features(
            {"qpos": current.data.qpos, "qvel": current.data.qvel},
            feature_layout,
        )
        nxt = wrapped_env.step(current, action)
        phi_t1 = extract_policy_motion_features(
            {"qpos": nxt.data.qpos, "qvel": nxt.data.qvel},
            feature_layout,
        )
        transition = types.Transition(
            observation=current.obs,
            action=action,
            reward=nxt.reward,
            discount=1.0 - nxt.done,
            next_observation=nxt.obs,
            extras={
                "policy_extras": {
                    "raw_action": raw_action,
                    "log_prob": log_prob,
                    "value": value,
                    "distribution_params": logits,
                },
                "state_extras": {
                    "truncation": nxt.info.get(
                        "truncation", jnp.zeros_like(nxt.done)
                    ),
                },
            },
        )
        window = jnp.stack([phi_t, phi_t1], axis=-2)
        return (nxt, rng), (transition, window)

    (current, rng), (time_major_transition, time_major_windows) = jax.lax.scan(
        rollout_step,
        (state.env_state, state.rng),
        xs=None,
        length=rollout_length,
    )
    transition = jax.tree_util.tree_map(
        lambda value: jnp.swapaxes(value, 0, 1),
        time_major_transition,
    )
    windows = jnp.swapaxes(time_major_windows, 0, 1)
    return current, transition, windows, rng


def create_production_runtime(
    *,
    wrapped_env: Any,
    ppo_networks: networks.PPONetworks,
    ppo_optimizer: optax.GradientTransformation,
    dataset: Any,
    config: ProductionAMPConfig,
) -> ProductionRuntime:
    """Build stable, separately compiled kernels for the production update."""
    feature_layout = dataset.feature_layout
    feature_dim = int(dataset.features.shape[-1])
    input_dim = feature_dim * config.amp.window_length
    amp_model, amp_optimizer, _ = create_amp_state(
        jax.random.PRNGKey(0),
        config.amp,
        input_dim,
    )

    def rollout_kernel(env_state, rng, ppo_params, observation_normalizer):
        temporary_state = ProductionAMPState(
            ppo_params=ppo_params,
            ppo_optimizer_state=(),
            observation_normalizer=observation_normalizer,
            amp_state=None,
            env_state=env_state,
            rng=rng,
            update_step=0,
            environment_transitions=0,
        )
        return collect_vectorized_rollout(
            wrapped_env=wrapped_env,
            ppo_networks=ppo_networks,
            state=temporary_state,
            feature_layout=feature_layout,
            rollout_length=config.rollout_length,
        )

    def expert_sampling_kernel(rng, features, valid_frame_mask, frame_counts):
        windows, _, _ = sample_motion_windows(
            rng,
            features,
            valid_frame_mask,
            frame_counts,
            batch_size=config.amp.expert_batch_size,
            window_length=config.amp.window_length,
            frame_stride=config.amp.frame_stride,
            distribution="uniform_by_clip",
        )
        return windows

    def replay_insert_kernel(amp_state, expert_windows, policy_windows):
        return amp_replay_insert_jax(
            amp_state,
            expert_windows,
            policy_windows,
        )

    def policy_sampling_kernel(replay, rng):
        return amp_policy_sample_jax(
            replay,
            rng,
            config.amp.policy_batch_size,
        )

    def discriminator_kernel(
        amp_state,
        normalizer,
        replay,
        expert_norm,
        sampled_policy,
    ):
        return amp_discriminator_update_jax(
            amp_model,
            amp_optimizer,
            amp_state,
            normalizer,
            replay,
            expert_norm,
            sampled_policy,
            config.amp,
        )

    def policy_window_kernel(policy_windows, rng):
        all_windows = policy_windows.reshape(
            (-1, config.amp.window_length, feature_dim)
        )
        insert_count = min(config.amp.policy_batch_size, all_windows.shape[0])
        indices = jax.random.choice(
            rng,
            all_windows.shape[0],
            shape=(insert_count,),
            replace=False,
        )
        return all_windows, all_windows[indices]

    def style_kernel(amp_state, policy_windows, task_reward):
        normalized_windows = normalize(amp_state.normalizer, policy_windows)
        logits = amp_model.apply(
            amp_state.params,
            flatten_windows(normalized_windows),
        )
        style, metrics = style_reward(
            jax.lax.stop_gradient(logits),
            weight=config.amp.style_reward_weight,
            epsilon=config.amp.reward_epsilon,
            clip_max=config.amp.reward_clip_max,
        )
        style_tensor = style.reshape(task_reward.shape)
        frozen_reward = jax.lax.stop_gradient(task_reward + style_tensor)
        return style_tensor, frozen_reward, metrics

    def ppo_kernel(
        ppo_params,
        optimizer_state,
        observation_normalizer,
        transition,
        rng,
    ):
        def loss_fn(params):
            return losses.compute_ppo_loss(
                params,
                observation_normalizer,
                transition,
                rng,
                ppo_networks,
                entropy_cost=config.entropy_cost,
                discounting=config.discounting,
                reward_scaling=config.reward_scaling,
                gae_lambda=config.gae_lambda,
                clipping_epsilon=config.clipping_epsilon,
                normalize_advantage=config.normalize_advantage,
                vf_coefficient=config.vf_loss_coefficient,
            )

        (loss_value, metrics), gradients = jax.value_and_grad(
            loss_fn,
            has_aux=True,
        )(ppo_params)
        updates, next_optimizer_state = ppo_optimizer.update(
            gradients,
            optimizer_state,
            ppo_params,
        )
        next_params = optax.apply_updates(ppo_params, updates)
        return next_params, next_optimizer_state, loss_value, metrics

    kernels = {
        "rollout": jax.jit(rollout_kernel),
        "policy_window_build": jax.jit(policy_window_kernel),
        "expert_sampling": jax.jit(expert_sampling_kernel),
        "replay_insert": jax.jit(replay_insert_kernel),
        "policy_sampling": jax.jit(policy_sampling_kernel),
        "discriminator_update": jax.jit(discriminator_kernel),
        "style_reward": jax.jit(style_kernel),
        "observation_normalizer": jax.jit(running_statistics.update),
        "ppo_update": jax.jit(ppo_kernel),
    }
    dataset_arrays = (
        jax.device_put(jnp.asarray(dataset.features)),
        jax.device_put(jnp.asarray(dataset.valid_frame_mask)),
        jax.device_put(jnp.asarray(dataset.frame_counts)),
    )
    return ProductionRuntime(
        kernels=kernels,
        dataset_arrays=dataset_arrays,
        compiled={},
    )


def production_amp_update(
    *,
    wrapped_env: Any,
    ppo_networks: networks.PPONetworks,
    ppo_optimizer: optax.GradientTransformation,
    state: ProductionAMPState,
    dataset: Any,
    config: ProductionAMPConfig,
    runtime: ProductionRuntime | None = None,
    profiler: Phase1Profiler | None = None,
) -> tuple[ProductionAMPState, dict[str, float]]:
    """Execute the fixed AMP-then-frozen-reward-then-PPO update order."""
    runtime = runtime or create_production_runtime(
        wrapped_env=wrapped_env,
        ppo_networks=ppo_networks,
        ppo_optimizer=ppo_optimizer,
        dataset=dataset,
        config=config,
    )
    started = time.perf_counter()
    update_index = state.update_step
    transition_count = int(state.env_state.reward.shape[0]) * config.rollout_length
    next_env_state, transition, policy_windows, rng = runtime.execute(
        "rollout",
        state.env_state,
        state.rng,
        state.ppo_params,
        state.observation_normalizer,
        profiler=profiler,
        update_index=update_index,
        transition_count=transition_count,
        stage="rollout/start",
    )
    rollout_ready = time.perf_counter()
    rng, select_key, expert_key, amp_key = jax.random.split(rng, 4)
    all_policy_windows, selected_policy_windows = runtime.execute(
        "policy_window_build",
        policy_windows,
        select_key,
        profiler=profiler,
        update_index=update_index,
        transition_count=transition_count,
        stage="amp/policy_window_build",
    )
    expert_windows = runtime.execute(
        "expert_sampling",
        expert_key,
        *runtime.dataset_arrays,
        profiler=profiler,
        update_index=update_index,
        transition_count=transition_count,
        stage="amp/expert_sampling",
    )
    old_amp_params = state.amp_state.params
    replay_before = state.amp_state.replay_buffer.size
    normalizer_amp, replay, expert_norm = runtime.execute(
        "replay_insert",
        state.amp_state,
        expert_windows,
        selected_policy_windows,
        profiler=profiler,
        update_index=update_index,
        transition_count=transition_count,
        stage="amp/replay_insert",
    )
    sampled_policy = runtime.execute(
        "policy_sampling",
        replay,
        amp_key,
        profiler=profiler,
        update_index=update_index,
        transition_count=transition_count,
        stage="amp/policy_sampling",
    )
    amp_state, amp_metrics = runtime.execute(
        "discriminator_update",
        state.amp_state,
        normalizer_amp,
        replay,
        expert_norm,
        sampled_policy,
        profiler=profiler,
        update_index=update_index,
        transition_count=transition_count,
        stage="amp/discriminator_update",
    )
    style_tensor, frozen_reward, style_metrics = runtime.execute(
        "style_reward",
        amp_state,
        all_policy_windows,
        transition.reward,
        profiler=profiler,
        update_index=update_index,
        transition_count=transition_count,
        stage="amp/style_reward",
    )
    frozen_transition = _replace_reward(transition, frozen_reward)
    normalizer = runtime.execute(
        "observation_normalizer",
        state.observation_normalizer,
        transition.observation,
        profiler=profiler,
        update_index=update_index,
        transition_count=transition_count,
        stage="ppo/build_batch",
    )
    amp_ready = time.perf_counter()
    old_ppo_params = state.ppo_params
    ppo_params = state.ppo_params
    optimizer_state = state.ppo_optimizer_state
    ppo_metrics: dict[str, jax.Array] = {}
    ppo_loss_value = jnp.array(0.0)
    for epoch_index in range(config.ppo_epochs):
        rng, ppo_key = jax.random.split(rng)
        ppo_params, optimizer_state, ppo_loss_value, ppo_metrics = runtime.execute(
            "ppo_update",
            ppo_params,
            optimizer_state,
            normalizer,
            frozen_transition,
            ppo_key,
            profiler=profiler,
            update_index=update_index,
            transition_count=transition_count,
            stage=f"ppo/minibatch_update[{epoch_index}]",
        )
    jax.block_until_ready(ppo_loss_value)
    update_ready = time.perf_counter()
    per_env_style = jnp.mean(style_tensor, axis=1)
    next_env_state.info["last_amp_style"] = per_env_style
    transition_count = int(transition.reward.size)
    new_state = ProductionAMPState(
        ppo_params=ppo_params,
        ppo_optimizer_state=optimizer_state,
        observation_normalizer=normalizer,
        amp_state=amp_state,
        env_state=next_env_state,
        rng=rng,
        update_step=state.update_step + 1,
        environment_transitions=state.environment_transitions + transition_count,
    )
    total_seconds = update_ready - started
    metrics = {
        **{key: float(value) for key, value in amp_metrics.items()},
        **{key: float(value) for key, value in style_metrics.items()},
        **{
            f"ppo/{key}": float(value)
            for key, value in ppo_metrics.items()
            if jnp.ndim(value) == 0
        },
        "ppo/loss": float(ppo_loss_value),
        "reward/task_mean": float(jnp.mean(transition.reward)),
        "reward/style_mean": float(jnp.mean(style_tensor)),
        "reward/style_std": float(jnp.std(style_tensor)),
        "reward/style_min": float(jnp.min(style_tensor)),
        "reward/style_max": float(jnp.max(style_tensor)),
        "reward/frozen_total_mean": float(jnp.mean(frozen_reward)),
        "reward/nonfinite_count": float(
            jnp.sum(~jnp.isfinite(frozen_reward))
        ),
        "amp/replay_size_before": float(replay_before),
        "amp/replay_size_after": float(amp_state.replay_buffer.size),
        "amp/discriminator_param_delta": _tree_l2_delta(
            old_amp_params,
            amp_state.params,
        ),
        "ppo/policy_param_delta": _tree_l2_delta(
            old_ppo_params.policy,
            ppo_params.policy,
        ),
        "ppo/value_param_delta": _tree_l2_delta(
            old_ppo_params.value,
            ppo_params.value,
        ),
        "timing/rollout_seconds": rollout_ready - started,
        "timing/amp_seconds": amp_ready - rollout_ready,
        "timing/ppo_seconds": update_ready - amp_ready,
        "timing/update_seconds": total_seconds,
        "throughput/transitions_per_second": transition_count / max(total_seconds, 1e-9),
        "throughput/ppo_updates_per_second": config.ppo_epochs / max(update_ready - amp_ready, 1e-9),
        "throughput/amp_updates_per_second": 1.0 / max(amp_ready - rollout_ready, 1e-9),
        "environment_transitions": float(new_state.environment_transitions),
        "update_step": float(new_state.update_step),
    }
    return new_state, metrics


def _tree_l2_delta(before: Any, after: Any) -> float:
    total = sum(
        jnp.sum(jnp.square(new - old))
        for old, new in zip(
            jax.tree_util.tree_leaves(before),
            jax.tree_util.tree_leaves(after),
        )
    )
    return float(jnp.sqrt(total))


def restore_jax_pytree(path: str | Path, template: Any) -> Any:
    """Restore a Flax payload and normalize host NumPy leaves to JAX arrays."""
    restored = serialization.from_bytes(template, Path(path).read_bytes())
    return jax.tree_util.tree_map(
        lambda leaf: jnp.asarray(leaf)
        if isinstance(leaf, (np.ndarray, np.generic))
        else leaf,
        restored,
    )


def save_production_checkpoint(
    path: str | Path,
    state: ProductionAMPState,
    metadata: dict[str, Any],
    profiler: Phase1Profiler | None = None,
) -> Path:
    """Save all PPO, AMP, normalizer, RNG, env/curriculum, and goal state."""
    prepare_context = (
        profiler.stage(
            "checkpoint/prepare",
            update_index=state.update_step,
            transition_count=state.environment_transitions,
        )
        if profiler is not None
        else nullcontext()
    )
    with prepare_context:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        payloads = {
            "ppo_params.msgpack": state.ppo_params,
            "ppo_optimizer.msgpack": state.ppo_optimizer_state,
            "observation_normalizer.msgpack": state.observation_normalizer,
            "rng.msgpack": state.rng,
        }
        env_leaves, _ = jax.tree_util.tree_flatten(state.env_state)
        checkpoint_metadata = {
            **metadata,
            "schema_version": 1,
            "update_step": state.update_step,
            "environment_transitions": state.environment_transitions,
            "environment_state_leaf_count": len(env_leaves),
            "update_order": [
                "rollout",
                "policy_windows_to_replay",
                "discriminator_update",
                "freeze_style_reward",
                "ppo_update",
            ],
        }
    host_context = (
        profiler.stage(
            "checkpoint/device_to_host",
            update_index=state.update_step,
            transition_count=state.environment_transitions,
        )
        if profiler is not None
        else nullcontext()
    )
    with host_context:
        host_env_leaves = jax.device_get(env_leaves)
    write_context = (
        profiler.stage(
            "checkpoint/write",
            update_index=state.update_step,
            transition_count=state.environment_transitions,
        )
        if profiler is not None
        else nullcontext()
    )
    with write_context:
        for filename, value in payloads.items():
            (target / filename).write_bytes(serialization.to_bytes(value))
        np.savez(
            target / "environment_state.npz",
            **{
                f"leaf_{index:05d}": np.asarray(value)
                for index, value in enumerate(host_env_leaves)
            },
        )
        from amp.checkpoint import save_amp_checkpoint

        save_amp_checkpoint(target / "amp", state.amp_state, metadata)
        (target / "phase1_metadata.json").write_text(
            json.dumps(checkpoint_metadata, indent=2),
            encoding="utf-8",
        )
    return target


def load_production_checkpoint(
    path: str | Path,
    *,
    template: ProductionAMPState,
) -> tuple[ProductionAMPState, dict[str, Any]]:
    """Restore every state component needed to continue deterministically."""
    source = Path(path)
    metadata = json.loads(
        (source / "phase1_metadata.json").read_text(encoding="utf-8")
    )
    from amp.checkpoint import load_amp_checkpoint

    amp_state, amp_metadata = load_amp_checkpoint(
        source / "amp",
        params_template=template.amp_state.params,
        optimizer_template=template.amp_state.optimizer_state,
    )

    def restore(filename: str, value: Any) -> Any:
        return restore_jax_pytree(source / filename, value)

    template_leaves, env_tree = jax.tree_util.tree_flatten(template.env_state)
    env_arrays = np.load(source / "environment_state.npz")
    expected_leaf_count = int(metadata["environment_state_leaf_count"])
    if expected_leaf_count != len(template_leaves):
        raise ValueError(
            "Checkpoint environment state structure does not match runtime template."
        )
    env_leaves = [
        jnp.asarray(env_arrays[f"leaf_{index:05d}"])
        for index in range(expected_leaf_count)
    ]
    restored_env_state = jax.tree_util.tree_unflatten(env_tree, env_leaves)
    state = ProductionAMPState(
        ppo_params=restore("ppo_params.msgpack", template.ppo_params),
        ppo_optimizer_state=restore(
            "ppo_optimizer.msgpack",
            template.ppo_optimizer_state,
        ),
        observation_normalizer=restore(
            "observation_normalizer.msgpack",
            template.observation_normalizer,
        ),
        amp_state=amp_state,
        env_state=restored_env_state,
        rng=restore("rng.msgpack", template.rng),
        update_step=int(metadata["update_step"]),
        environment_transitions=int(metadata["environment_transitions"]),
    )
    return state, {**amp_metadata, **metadata}


def train_phase1_amp(
    *,
    env: Any,
    wrapped_env: Any,
    dataset: Any,
    num_envs: int,
    num_timesteps: int,
    config: ProductionAMPConfig,
    network_config: dict[str, Any],
    seed: int,
    checkpoint_dir: Path | None,
    checkpoint_metadata: dict[str, Any],
    metrics_path: Path,
    restore_checkpoint: Path | None = None,
    progress_fn: Callable[[int, dict[str, float]], None] | None = None,
    checkpoint_interval_updates: int | None = None,
    profiler: Phase1Profiler | None = None,
) -> tuple[ProductionAMPState, dict[str, float], Path | None]:
    """Run the authoritative Phase 1 trainer without auto-launching elsewhere."""
    phase_context = (
        profiler.stage("phase1/start", update_index=0)
        if profiler is not None
        else nullcontext()
    )
    with phase_context:
        networks_value, optimizer, wrapped_env, state = create_production_state(
            jax.random.PRNGKey(seed),
            env=env,
            wrapped_env=wrapped_env,
            num_envs=num_envs,
            dataset=dataset,
            config=config,
            network_config=network_config,
            profiler=profiler,
        )
    transfer_context = (
        profiler.stage(
            "motion/device_transfer",
            update_index=0,
            synchronize_result=True,
            capture_memory=True,
        )
        if profiler is not None
        else nullcontext()
    )
    with transfer_context as set_result:
        runtime = create_production_runtime(
            wrapped_env=wrapped_env,
            ppo_networks=networks_value,
            ppo_optimizer=optimizer,
            dataset=dataset,
            config=config,
        )
        if profiler is not None:
            set_result(runtime.dataset_arrays)
    if restore_checkpoint is not None:
        metadata_path = Path(restore_checkpoint) / "phase1_metadata.json"
        if metadata_path.exists():
            saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            saved_backend = saved_metadata.get("physics_backend")
            requested_backend = checkpoint_metadata.get("physics_backend")
            if (
                saved_backend is not None
                and requested_backend is not None
                and saved_backend != requested_backend
            ):
                raise ValueError(
                    "Cannot restore Phase 1 environment state across physics "
                    f"backends: checkpoint={saved_backend}, "
                    f"requested={requested_backend}."
                )
        state, _ = load_production_checkpoint(restore_checkpoint, template=state)
    updates = max(
        1,
        math.ceil(
            max(0, num_timesteps - state.environment_transitions)
            / (num_envs * config.rollout_length)
        ),
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    last_metrics: dict[str, float] = {}
    interval = checkpoint_interval_updates or max(1, updates // 10)
    for update_index in range(updates):
        state, last_metrics = production_amp_update(
            wrapped_env=wrapped_env,
            ppo_networks=networks_value,
            ppo_optimizer=optimizer,
            state=state,
            dataset=dataset,
            config=config,
            runtime=runtime,
            profiler=profiler,
        )
        update_context = (
            profiler.stage(
                "phase1/update_complete",
                update_index=state.update_step,
                transition_count=state.environment_transitions,
            )
            if profiler is not None
            else nullcontext()
        )
        with update_context:
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(last_metrics) + "\n")
            if progress_fn is not None:
                progress_fn(state.environment_transitions, last_metrics)
        if profiler is not None:
            timing = {
                key: value
                for key, value in last_metrics.items()
                if key.startswith("timing/")
            }
            if state.update_step == 1:
                profiler.observations["first_update_timings"] = timing
            else:
                profiler.observations.setdefault("steady_update_timings", []).append(
                    timing
                )
        if (
            checkpoint_dir is not None
            and (update_index + 1) % interval == 0
            and update_index + 1 < updates
        ):
            save_production_checkpoint(
                checkpoint_dir / str(state.environment_transitions),
                state,
                checkpoint_metadata,
                profiler,
            )
    final_checkpoint = None
    if checkpoint_dir is not None:
        final_checkpoint = checkpoint_dir / str(state.environment_transitions)
        save_production_checkpoint(
            final_checkpoint,
            state,
            checkpoint_metadata,
            profiler,
        )
    if profiler is not None:
        with profiler.stage(
            "phase1/end",
            update_index=state.update_step,
            transition_count=state.environment_transitions,
        ):
            pass
    return state, last_metrics, final_checkpoint
