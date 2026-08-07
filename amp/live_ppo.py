"""Technical live AMP + Brax PPO integration loop.

This is a small project-owned loop for Phase 1 smoke testing. It reuses Brax PPO
networks and PPO loss, but keeps the rollout/update order explicit so AMP
features, rewards, replay, and checkpoint state can be tested before long runs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax
from brax.training.acme import running_statistics
from brax.training import types
from brax.training.agents.ppo import losses, networks
from flax import serialization

from amp.loss import flatten_windows, style_reward
from amp.normalizer import normalize
from amp.trainer import amp_update, create_amp_state
from amp.types import AMPConfig, AMPTrainState
from config import EnvConfig, TrainConfig
from motion.dataset import load_processed_dataset
from motion.features import extract_policy_motion_features
from motion.sampler import sample_motion_windows
from train import make_environment, patch_jax_for_brax_compatibility


@dataclass(frozen=True)
class LiveAMPConfig:
    """Small live PPO+AMP smoke configuration."""

    amp: AMPConfig = AMPConfig()
    rollout_length: int = 4
    ppo_learning_rate: float = 3e-4
    entropy_cost: float = 1e-4
    discounting: float = 0.97
    gae_lambda: float = 0.95
    clipping_epsilon: float = 0.3
    vf_loss_coefficient: float = 0.5
    desired_forward_speed: float = 0.45
    task_weight: float = 1.0
    stability_weight: float = 0.2
    regularization_weight: float = 0.01


@dataclass
class LiveAMPState:
    """Checkpointable live AMP/PPO state."""

    ppo_params: Any
    ppo_optimizer_state: optax.OptState
    amp_state: AMPTrainState
    step: int


def identity_normalizer_params(obs: Any) -> running_statistics.RunningStatisticsState:
    """Create identity running-statistics params for dict observations."""
    mean = jax.tree_util.tree_map(jnp.zeros_like, obs)
    std = jax.tree_util.tree_map(jnp.ones_like, obs)
    summed_variance = jax.tree_util.tree_map(jnp.ones_like, obs)
    return running_statistics.RunningStatisticsState(
        mean=mean,
        std=std,
        count=jnp.array(1.0),
        summed_variance=summed_variance,
    )


def tree_l2_delta(a: Any, b: Any) -> float:
    """Return L2 delta between two pytrees."""
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    total = sum(jnp.sum(jnp.square(x - y)) for x, y in zip(leaves_a, leaves_b))
    return float(jnp.sqrt(total))


def stack_time_batch(values: list[Any]) -> Any:
    """Stack time-major leaves then add batch-major layout [B, T, ...]."""
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0)[None, ...], *values)


def rollout_policy(
    env: Any,
    ppo_networks: networks.PPONetworks,
    ppo_params: losses.PPONetworkParams,
    state: Any,
    rng: jax.Array,
    feature_layout: dict[str, Any],
    normalizer_params: running_statistics.RunningStatisticsState,
    config: LiveAMPConfig,
) -> tuple[Any, types.Transition, jax.Array, dict[str, jax.Array]]:
    """Collect one real env rollout with AMP policy windows."""
    obs_list = []
    next_obs_list = []
    action_list = []
    raw_action_list = []
    reward_list = []
    discount_list = []
    log_prob_list = []
    value_list = []
    logits_list = []
    truncation_list = []
    policy_windows = []
    reward_parts = {
        "reward/task": [],
        "reward/style": [],
        "reward/stability": [],
        "reward/regularization": [],
        "reward/pre_override_total": [],
        "reward/final_total": [],
    }

    current = state
    for _ in range(config.rollout_length):
        rng, action_key = jax.random.split(rng)
        obs_batched = jax.tree_util.tree_map(lambda x: x[None, ...], current.obs)
        logits = ppo_networks.policy_network.apply(
            normalizer_params,
            ppo_params.policy,
            obs_batched,
        )
        raw_action = ppo_networks.parametric_action_distribution.sample_no_postprocessing(
            logits,
            action_key,
        )
        action = ppo_networks.parametric_action_distribution.postprocess(raw_action)
        log_prob = ppo_networks.parametric_action_distribution.log_prob(logits, raw_action)
        value = ppo_networks.value_network.apply(
            normalizer_params,
            ppo_params.value,
            obs_batched,
        )
        phi_t = extract_policy_motion_features(
            {"qpos": current.data.qpos, "qvel": current.data.qvel},
            feature_layout,
        )
        nxt = env.step(current, action[0])
        phi_t1 = extract_policy_motion_features(
            {"qpos": nxt.data.qpos, "qvel": nxt.data.qvel},
            feature_layout,
        )
        window = jnp.stack([phi_t, phi_t1], axis=0)
        task_reward = jnp.exp(
            -2.0 * jnp.square(phi_t1[1] - config.desired_forward_speed)
        )
        stability_reward = jnp.clip(phi_t1[0] / 1.2, 0.0, 1.5)
        regularization_reward = -jnp.mean(jnp.square(action[0]))

        obs_list.append(current.obs)
        next_obs_list.append(nxt.obs)
        action_list.append(action[0])
        raw_action_list.append(raw_action[0])
        reward_list.append(task_reward + config.stability_weight * stability_reward + config.regularization_weight * regularization_reward)
        discount_list.append(1.0 - nxt.done)
        log_prob_list.append(log_prob[0])
        value_list.append(value[0])
        logits_list.append(logits[0])
        truncation_list.append(nxt.info.get("truncation", jnp.array(0.0)))
        policy_windows.append(window)
        reward_parts["reward/task"].append(task_reward)
        reward_parts["reward/style"].append(jnp.array(0.0))
        reward_parts["reward/stability"].append(stability_reward)
        reward_parts["reward/regularization"].append(regularization_reward)
        reward_parts["reward/pre_override_total"].append(reward_list[-1])
        reward_parts["reward/final_total"].append(reward_list[-1])
        current = nxt

    transition = types.Transition(
        observation=stack_time_batch(obs_list),
        action=jnp.stack(action_list, axis=0)[None, ...],
        reward=jnp.stack(reward_list, axis=0)[None, ...],
        discount=jnp.stack(discount_list, axis=0)[None, ...],
        next_observation=stack_time_batch(next_obs_list),
        extras={
            "policy_extras": {
                "raw_action": jnp.stack(raw_action_list, axis=0)[None, ...],
                "log_prob": jnp.stack(log_prob_list, axis=0)[None, ...],
                "value": jnp.stack(value_list, axis=0)[None, ...],
                "distribution_params": jnp.stack(logits_list, axis=0)[None, ...],
            },
            "state_extras": {
                "truncation": jnp.stack(truncation_list, axis=0)[None, ...],
            },
        },
    )
    return (
        current,
        transition,
        jnp.stack(policy_windows, axis=0)[None, ...],
        {key: jnp.mean(jnp.stack(values)) for key, values in reward_parts.items()},
    )


def replace_transition_reward(
    transition: types.Transition,
    reward: jax.Array,
) -> types.Transition:
    """Return transition with fixed reward tensor."""
    return types.Transition(
        observation=transition.observation,
        action=transition.action,
        reward=reward,
        discount=transition.discount,
        next_observation=transition.next_observation,
        extras=transition.extras,
    )


def create_live_state(
    rng: jax.Array,
    env: Any,
    dataset: Any,
    config: LiveAMPConfig,
) -> tuple[
    networks.PPONetworks,
    optax.GradientTransformation,
    running_statistics.RunningStatisticsState,
    Any,
    LiveAMPState,
]:
    """Initialize Brax PPO networks, optimizer, and AMP state."""
    sample = env.reset(rng)
    obs_size = jax.tree_util.tree_map(lambda x: tuple(x.shape), sample.obs)
    normalizer_params = identity_normalizer_params(sample.obs)
    ppo_networks = networks.make_ppo_networks(
        obs_size,
        env.action_size,
        policy_hidden_layer_sizes=(64, 64),
        value_hidden_layer_sizes=(64, 64),
        policy_obs_key="state",
        value_obs_key="privileged_state",
    )
    rng, policy_key, value_key, amp_key = jax.random.split(rng, 4)
    ppo_params = losses.PPONetworkParams(
        policy=ppo_networks.policy_network.init(policy_key),
        value=ppo_networks.value_network.init(value_key),
    )
    ppo_optimizer = optax.adam(config.ppo_learning_rate)
    ppo_optimizer_state = ppo_optimizer.init(ppo_params)
    input_dim = int(dataset.features.shape[-1]) * config.amp.window_length
    _, _, amp_state = create_amp_state(amp_key, config.amp, input_dim)
    return (
        ppo_networks,
        ppo_optimizer,
        normalizer_params,
        sample,
        LiveAMPState(
            ppo_params=ppo_params,
            ppo_optimizer_state=ppo_optimizer_state,
            amp_state=amp_state,
            step=0,
        ),
    )


def live_amp_ppo_update(
    rng: jax.Array,
    env: Any,
    ppo_networks: networks.PPONetworks,
    ppo_optimizer: optax.GradientTransformation,
    normalizer_params: running_statistics.RunningStatisticsState,
    env_state: Any,
    live_state: LiveAMPState,
    dataset: Any,
    config: LiveAMPConfig,
) -> tuple[Any, LiveAMPState, dict[str, float]]:
    """Run one live rollout, AMP update, fixed reward computation, and PPO update."""
    rng, rollout_key, expert_key, amp_key, ppo_key = jax.random.split(rng, 5)
    next_env_state, transition, policy_windows_batched, reward_parts = rollout_policy(
        env,
        ppo_networks,
        live_state.ppo_params,
        env_state,
        rollout_key,
        dataset.feature_layout,
        normalizer_params,
        config,
    )
    policy_windows = policy_windows_batched.reshape(
        (-1, config.amp.window_length, dataset.features.shape[-1])
    )
    expert_windows, _, _ = sample_motion_windows(
        expert_key,
        jnp.asarray(dataset.features),
        jnp.asarray(dataset.valid_frame_mask),
        jnp.asarray(dataset.frame_counts),
        batch_size=policy_windows.shape[0],
        window_length=config.amp.window_length,
        frame_stride=config.amp.frame_stride,
        distribution="uniform_by_clip",
    )

    amp_model, amp_optimizer, _ = create_amp_state(
        jax.random.PRNGKey(123),
        config.amp,
        int(dataset.features.shape[-1]) * config.amp.window_length,
    )
    old_amp_params = live_state.amp_state.params
    amp_state, amp_metrics = amp_update(
        amp_key,
        amp_model,
        amp_optimizer,
        live_state.amp_state,
        expert_windows,
        policy_windows,
        config.amp,
    )
    logits = amp_model.apply(
        amp_state.params,
        flatten_windows(normalize(amp_state.normalizer, policy_windows)),
    )
    style, style_metrics = style_reward(
        jax.lax.stop_gradient(logits),
        weight=config.amp.style_reward_weight,
        epsilon=config.amp.reward_epsilon,
        clip_max=config.amp.reward_clip_max,
    )
    style_reward_tensor = style.reshape((1, config.rollout_length))
    fixed_reward = jax.lax.stop_gradient(transition.reward + style_reward_tensor)
    transition = replace_transition_reward(transition, fixed_reward)

    def ppo_loss_fn(params):
        value, metrics = losses.compute_ppo_loss(
            params,
            normalizer_params,
            transition,
            ppo_key,
            ppo_networks,
            entropy_cost=config.entropy_cost,
            discounting=config.discounting,
            gae_lambda=config.gae_lambda,
            clipping_epsilon=config.clipping_epsilon,
            vf_coefficient=config.vf_loss_coefficient,
            normalize_advantage=False,
        )
        return value, metrics

    old_ppo_params = live_state.ppo_params
    (ppo_loss, ppo_metrics), grads = jax.value_and_grad(ppo_loss_fn, has_aux=True)(
        live_state.ppo_params
    )
    updates, ppo_optimizer_state = ppo_optimizer.update(
        grads,
        live_state.ppo_optimizer_state,
        live_state.ppo_params,
    )
    ppo_params = optax.apply_updates(live_state.ppo_params, updates)
    new_live_state = LiveAMPState(
        ppo_params=ppo_params,
        ppo_optimizer_state=ppo_optimizer_state,
        amp_state=amp_state,
        step=live_state.step + 1,
    )
    metrics = {
        **amp_metrics,
        **{key: float(value) for key, value in style_metrics.items()},
        **{key: float(value) for key, value in reward_parts.items()},
        "amp/live_reward_raw": float(style_metrics["amp/style_reward_raw"]),
        "amp/live_reward_weighted": float(style_metrics["amp/style_reward_weighted"]),
        "amp/replay_size": int(amp_state.replay_buffer.size),
        "amp/replay_fill_ratio": float(amp_state.replay_buffer.size / amp_state.replay_buffer.data.shape[0]),
        "amp/cold_start": float(live_state.amp_state.replay_buffer.size < config.amp.policy_batch_size),
        "ppo/loss": float(ppo_loss),
        "ppo/policy_param_delta": tree_l2_delta(old_ppo_params.policy, ppo_params.policy),
        "ppo/value_param_delta": tree_l2_delta(old_ppo_params.value, ppo_params.value),
        "amp/discriminator_param_delta": tree_l2_delta(old_amp_params, amp_state.params),
        "amp/policy_window_shape_0": float(policy_windows.shape[0]),
        "amp/policy_window_shape_1": float(policy_windows.shape[1]),
        "amp/policy_window_shape_2": float(policy_windows.shape[2]),
    }
    metrics["reward/style"] = float(jnp.mean(style_reward_tensor))
    metrics["reward/final_total"] = float(jnp.mean(fixed_reward))
    metrics["reward/pre_override_total"] = float(jnp.mean(transition.reward))
    for key, value in ppo_metrics.items():
        if jnp.ndim(value) == 0:
            metrics[f"ppo/{key}"] = float(value)
    return next_env_state, new_live_state, metrics


def save_live_checkpoint(path: str | Path, state: LiveAMPState, metadata: dict[str, Any]) -> None:
    """Save PPO and AMP live state."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    (target / "ppo_params.msgpack").write_bytes(serialization.to_bytes(state.ppo_params))
    (target / "ppo_optimizer.msgpack").write_bytes(
        serialization.to_bytes(state.ppo_optimizer_state)
    )
    from amp.checkpoint import save_amp_checkpoint

    save_amp_checkpoint(target / "amp", state.amp_state, metadata)
    (target / "live_metadata.json").write_text(
        json.dumps({"step": state.step, **metadata}, indent=2),
        encoding="utf-8",
    )


def load_live_checkpoint(
    path: str | Path,
    *,
    template: LiveAMPState,
) -> tuple[LiveAMPState, dict[str, Any]]:
    """Load PPO and AMP live state."""
    source = Path(path)
    from amp.checkpoint import load_amp_checkpoint

    ppo_params = serialization.from_bytes(
        template.ppo_params,
        (source / "ppo_params.msgpack").read_bytes(),
    )
    ppo_optimizer_state = serialization.from_bytes(
        template.ppo_optimizer_state,
        (source / "ppo_optimizer.msgpack").read_bytes(),
    )
    amp_state, amp_metadata = load_amp_checkpoint(
        source / "amp",
        params_template=template.amp_state.params,
        optimizer_template=template.amp_state.optimizer_state,
    )
    metadata = json.loads((source / "live_metadata.json").read_text(encoding="utf-8"))
    return (
        LiveAMPState(
            ppo_params=ppo_params,
            ppo_optimizer_state=ppo_optimizer_state,
            amp_state=amp_state,
            step=int(metadata["step"]),
        ),
        {**metadata, **amp_metadata},
    )


def run_live_amp_ppo_smoke(output_dir: str | Path, *, updates: int = 2) -> dict[str, Any]:
    """Run a tiny real-env live AMP/PPO smoke and checkpoint roundtrip."""
    patch_jax_for_brax_compatibility()
    env = make_environment(
        EnvConfig(
            command_profile="forward_slow",
            reference_gait="none",
            xml_path="generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml",
        )
    )
    amp_config = AMPConfig(
        dataset_path="artifacts/motion/cmu_walk_amp_initial_v1/processed_dataset.npz",
        expert_batch_size=4,
        policy_batch_size=4,
        replay_capacity=64,
    )
    config = LiveAMPConfig(amp=amp_config, rollout_length=4)
    dataset = load_processed_dataset(amp_config.dataset_path)
    rng = jax.random.PRNGKey(0)
    ppo_networks, ppo_optimizer, normalizer_params, env_state, live_state = create_live_state(
        rng,
        env,
        dataset,
        config,
    )
    history = []
    for update_index in range(updates):
        rng, update_key = jax.random.split(rng)
        env_state, live_state, metrics = live_amp_ppo_update(
            update_key,
            env,
            ppo_networks,
            ppo_optimizer,
            normalizer_params,
            env_state,
            live_state,
            dataset,
            config,
        )
        metrics["update_index"] = update_index
        history.append(metrics)
    out = Path(output_dir)
    ckpt = out / "live_amp_checkpoint"
    metadata = {
        "motion_manifest_hash": dataset.metadata.get("manifest", {}).get("manifest_sha256"),
        "feature_config_hash": dataset.metadata.get("manifest", {}).get("feature_config", {}).get("sha256"),
        "xml_hash": dataset.metadata.get("target", {}).get("xml_sha256"),
    }
    save_live_checkpoint(ckpt, live_state, metadata)
    loaded, loaded_metadata = load_live_checkpoint(ckpt, template=live_state)
    result = {
        "updates": updates,
        "history": history,
        "checkpoint_dir": str(ckpt),
        "resume_step": loaded.step,
        "resume_replay_size": int(loaded.amp_state.replay_buffer.size),
        "metadata_xml_hash": loaded_metadata.get("xml_hash"),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "live_amp_ppo_smoke_result.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    return result
