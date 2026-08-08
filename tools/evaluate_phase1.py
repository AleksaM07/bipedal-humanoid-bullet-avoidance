"""Deterministic Phase 1 goal/scenario and speed-capability evaluator."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import losses, networks
from flax import serialization
from mujoco import mjx

from amp.checkpoint import load_amp_checkpoint
from amp.loss import flatten_windows, style_reward
from amp.normalizer import normalize
from amp.trainer import create_amp_state
from amp.types import AMPConfig
from config import EnvConfig, default_biomechanics_ppo_config
from evaluation.phase1_metrics import experimental_status, summarize_rows
from goal_locomotion import (
    APPROACH,
    GoalState,
    goal_command,
    update_goal_state,
)
from motion.dataset import load_processed_dataset
from motion.features import extract_policy_motion_features
from phase1_termination import termination_reason_name
from train import make_environment


def find_run_file(checkpoint: Path, filename: str) -> Path:
    for path in (checkpoint, *checkpoint.parents):
        candidate = path / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {filename} above {checkpoint}")


def load_runtime(
    checkpoint: Path,
    *,
    physics_backend: str | None = None,
) -> tuple[Any, Any, Any, Any, Any, dict]:
    run_config = json.loads(find_run_file(checkpoint, "config.json").read_text(encoding="utf-8"))
    allowed = {field.name for field in fields(EnvConfig)}
    env_values = {key: value for key, value in run_config["env"].items() if key in allowed}
    env_values["random_motion_init"] = False
    env_values["random_heading_init"] = False
    if physics_backend is not None:
        env_values["physics_backend"] = physics_backend
        env_values["playground_impl"] = (
            "warp" if physics_backend == "mjx_warp" else "jax"
        )
    env = make_environment(EnvConfig(**env_values), enable_erfi=False)
    if not (checkpoint / "phase1_metadata.json").exists():
        from evaluate import load_ppo_policy

        policy = load_ppo_policy(checkpoint, deterministic=True)
        return env, None, policy, None, None, run_config
    sample = env.reset(jax.random.PRNGKey(0))
    ppo_config = default_biomechanics_ppo_config()
    saved_network = run_config.get("brax_ppo", {}).get("network_factory", {})
    network_config = dict(ppo_config.network_factory)
    for key in (
        "policy_hidden_layer_sizes",
        "value_hidden_layer_sizes",
        "policy_obs_key",
        "value_obs_key",
    ):
        if key in saved_network:
            value = saved_network[key]
            network_config[key] = tuple(value) if isinstance(value, list) else value
    ppo_networks = networks.make_ppo_networks(
        jax.tree_util.tree_map(lambda value: value.shape, sample.obs),
        env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
        **network_config,
    )
    policy_key, value_key = jax.random.split(jax.random.PRNGKey(1))
    params_template = losses.PPONetworkParams(
        policy=ppo_networks.policy_network.init(policy_key),
        value=ppo_networks.value_network.init(value_key),
    )
    params = serialization.from_bytes(
        params_template,
        (checkpoint / "ppo_params.msgpack").read_bytes(),
    )
    normalizer_template = running_statistics.init_state(sample.obs, std_eps=1e-3)
    normalizer = serialization.from_bytes(
        normalizer_template,
        (checkpoint / "observation_normalizer.msgpack").read_bytes(),
    )
    train_values = run_config["train"]
    dataset = load_processed_dataset(train_values["amp_dataset"])
    amp_config = AMPConfig(
        dataset_path=train_values["amp_dataset"],
        feature_config_path=train_values.get(
            "amp_feature_config",
            "configs/motion/amp_features_phase1_v2.yaml",
        ),
        style_reward_weight=float(train_values.get("amp_style_reward_weight", 0.2)),
    )
    amp_model, _, amp_template = create_amp_state(
        jax.random.PRNGKey(2),
        amp_config,
        int(dataset.features.shape[-1]) * amp_config.window_length,
    )
    amp_state, _ = load_amp_checkpoint(
        checkpoint / "amp",
        params_template=amp_template.params,
        optimizer_template=amp_template.optimizer_state,
    )
    return env, ppo_networks, params, normalizer, (dataset, amp_model, amp_state, amp_config), run_config


def set_scenario_state(
    env: Any,
    scenario: dict,
    seed: int,
) -> tuple[Any, GoalState | None]:
    state = env.reset(jax.random.PRNGKey(seed))
    qpos = state.data.qpos.at[:2].set(jnp.asarray(scenario["initial_position"]))
    qpos = qpos.at[3:7].set(env._apply_heading(qpos[3:7], jnp.asarray(scenario["initial_yaw"])))
    data = state.data.replace(qpos=qpos, qvel=jnp.zeros_like(state.data.qvel))
    data = mjx.forward(env.mjx_model, data)
    info = dict(state.info)
    target_position = jnp.asarray(scenario["target_position"], dtype=jnp.float32)
    target_yaw = jnp.asarray(scenario["target_final_yaw"], dtype=jnp.float32)
    distance = jnp.linalg.norm(target_position - data.qpos[:2])
    external_goal = GoalState(
        target_xy=target_position[None, :],
        final_yaw=target_yaw[None],
        phase=jnp.array([APPROACH], dtype=jnp.int32),
        dwell_counter=jnp.zeros((1,), dtype=jnp.int32),
        previous_distance=distance[None],
        connected_goals_count=jnp.zeros((1,), dtype=jnp.int32),
    )
    if env._config.get("goal_conditioned", False):
        info["target_position"] = target_position
        info["target_final_yaw"] = target_yaw
        info["goal_phase"] = jnp.array(APPROACH, dtype=jnp.int32)
        info["dwell_counter"] = jnp.array(0, dtype=jnp.int32)
        info["connected_goals_count"] = jnp.array(0, dtype=jnp.int32)
        info["previous_target_distance"] = distance
        goal_state = env._goal_state_from_info(info)
        external_goal = None
    else:
        goal_state = external_goal
    info["command"] = goal_command(
        goal_state,
        data.qpos[:2][None, :],
        env._root_yaw(data)[None],
        env._goal_config,
    )[0]
    obs = env._get_obs(data, info)
    return state.replace(data=data, obs=obs, info=info, done=jnp.array(0.0)), external_goal


def evaluate_scenario(
    env: Any,
    ppo_networks: Any,
    params: Any,
    normalizer: Any,
    amp_runtime: tuple,
    scenario: dict,
    seed: int,
    video_path: Path | None,
) -> dict[str, Any]:
    if amp_runtime is not None:
        dataset, amp_model, amp_state, amp_config = amp_runtime
    else:
        dataset = amp_model = amp_state = amp_config = None
    state, external_goal = set_scenario_state(env, scenario, seed)
    start = np.asarray(state.data.qpos[:2], dtype=np.float64)
    target = np.asarray(scenario["target_position"], dtype=np.float64)
    straight_distance = float(np.linalg.norm(target - start))
    previous_xy = start
    previous_action = np.zeros(env.action_size)
    previous_velocity = np.asarray(state.data.qvel[:2], dtype=np.float64)
    path_length = 0.0
    success_step = None
    final_position_error = None
    final_yaw_error = None
    values: dict[str, list[float]] = {
        key: []
        for key in (
            "foot_slip",
            "action_rate",
            "mechanical_power",
            "upright",
            "root_height",
            "velocity_smoothness",
            "amp_style_reward",
            "speed",
        )
    }
    renderer = None
    frames: list[np.ndarray] = []
    if video_path is not None:
        renderer = mujoco.Renderer(env.mj_model, height=480, width=640)
    termination = "none"
    policy_rng = jax.random.PRNGKey(seed + 50_000)
    for step in range(int(scenario["time_limit"])):
        if external_goal is not None:
            info = dict(state.info)
            info["command"] = goal_command(
                external_goal,
                state.data.qpos[:2][None, :],
                env._root_yaw(state.data)[None],
                env._goal_config,
            )[0]
            state = state.replace(info=info, obs=env._get_obs(state.data, info))
        if ppo_networks is None:
            policy_rng, action_key = jax.random.split(policy_rng)
            action, _ = params(state.obs, action_key)
        else:
            logits = ppo_networks.policy_network.apply(
                normalizer,
                params.policy,
                jax.tree_util.tree_map(lambda value: value[None, ...], state.obs),
            )
            action = ppo_networks.parametric_action_distribution.mode(logits)[0]
        if dataset is not None:
            phi_t = extract_policy_motion_features(
                {"qpos": state.data.qpos, "qvel": state.data.qvel},
                dataset.feature_layout,
            )
        next_state = env.step(state, action)
        if dataset is not None:
            phi_t1 = extract_policy_motion_features(
                {"qpos": next_state.data.qpos, "qvel": next_state.data.qvel},
                dataset.feature_layout,
            )
            window = jnp.stack([phi_t, phi_t1], axis=0)[None, ...]
            logits_amp = amp_model.apply(
                amp_state.params,
                flatten_windows(normalize(amp_state.normalizer, window)),
            )
            style, _ = style_reward(
                logits_amp,
                weight=amp_config.style_reward_weight,
                epsilon=amp_config.reward_epsilon,
                clip_max=amp_config.reward_clip_max,
            )
            style_value = float(style[0])
        else:
            style_value = None
        xy = np.asarray(next_state.data.qpos[:2], dtype=np.float64)
        velocity = np.asarray(next_state.data.qvel[:2], dtype=np.float64)
        path_length += float(np.linalg.norm(xy - previous_xy))
        values["foot_slip"].append(float(next_state.metrics["foot_slip"]))
        values["action_rate"].append(float(np.linalg.norm(np.asarray(action) - previous_action)))
        joint_velocity = np.asarray(next_state.data.qvel)[np.asarray(env._actuator_dof_indices)]
        actuator_force = np.asarray(next_state.data.qfrc_actuator)[np.asarray(env._actuator_dof_indices)]
        values["mechanical_power"].append(float(np.mean(np.abs(joint_velocity * actuator_force))))
        values["upright"].append(float(next_state.metrics["torso_up"]))
        values["root_height"].append(float(next_state.data.qpos[2]))
        values["velocity_smoothness"].append(float(np.linalg.norm(velocity - previous_velocity) / env.dt))
        if style_value is not None:
            values["amp_style_reward"].append(style_value)
        values["speed"].append(float(np.linalg.norm(velocity)))
        if external_goal is not None:
            old_external_goal = external_goal
            external_goal, external_metrics = update_goal_state(
                jax.random.fold_in(policy_rng, step),
                external_goal,
                next_state.data.qpos[:2][None, :],
                env._root_yaw(next_state.data)[None],
                jnp.linalg.norm(next_state.data.qvel[:2])[None],
                jnp.array([6], dtype=jnp.int32),
                env._goal_config,
                upright=env._torso_up(next_state.data)[None],
            )
            connected_before = int(old_external_goal.connected_goals_count[0])
            connected_after = int(external_goal.connected_goals_count[0])
            goal_distance = float(external_metrics["goal/distance"][0])
            goal_yaw_error = float(external_metrics["goal/yaw_error"][0])
        else:
            connected_before = int(state.info["connected_goals_count"])
            connected_after = int(next_state.info["connected_goals_count"])
            goal_distance = float(next_state.metrics["goal/distance"])
            goal_yaw_error = float(next_state.metrics["goal/yaw_error"])
        if connected_after > connected_before:
            if success_step is None:
                success_step = step + 1
                final_position_error = goal_distance
                final_yaw_error = goal_yaw_error
        if renderer is not None and step % 2 == 0:
            host_data = mjx.get_data(env.mj_model, next_state.data)
            renderer.update_scene(host_data)
            frames.append(renderer.render())
        previous_xy = xy
        previous_action = np.asarray(action)
        previous_velocity = velocity
        state = next_state
        if bool(state.done):
            termination = termination_reason_name(int(state.info["termination_reason"]))
            break
    if renderer is not None:
        renderer.close()
        video_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import imageio.v3 as iio

            iio.imwrite(video_path, np.asarray(frames), fps=max(1, int(round(1.0 / (2 * env.dt)))))
        except (ImportError, OSError, ValueError):
            video_path.with_suffix(".unavailable.txt").write_text(
                "Video encoding unavailable; install imageio[ffmpeg].\n",
                encoding="utf-8",
            )
    connected = (
        int(external_goal.connected_goals_count[0])
        if external_goal is not None
        else int(state.info["connected_goals_count"])
    )
    return {
        "scenario_id": scenario["scenario_id"],
        "category": scenario["category"],
        "seed": seed,
        "goal_success": success_step is not None,
        "connected_goals": connected,
        "time_to_goal_seconds": None if success_step is None else success_step * env.dt,
        "path_length": path_length,
        "path_efficiency": straight_distance / path_length if path_length > 1e-9 else 0.0,
        "final_position_error": final_position_error,
        "final_yaw_error_rad": final_yaw_error,
        "dwell_success": success_step is not None,
        "fall": termination.startswith("fall"),
        "termination_reason": termination,
        "foot_slip": float(np.mean(values["foot_slip"])) if values["foot_slip"] else None,
        "action_rate": float(np.mean(values["action_rate"])) if values["action_rate"] else None,
        "mechanical_power": float(np.mean(values["mechanical_power"])) if values["mechanical_power"] else None,
        "upright": float(np.mean(values["upright"])) if values["upright"] else None,
        "root_stability": float(np.std(values["root_height"])) if values["root_height"] else None,
        "velocity_smoothness": float(np.mean(values["velocity_smoothness"])) if values["velocity_smoothness"] else None,
        "amp_style_reward": float(np.mean(values["amp_style_reward"])) if values["amp_style_reward"] else None,
        "mean_speed": float(np.mean(values["speed"])) if values["speed"] else None,
    }


def write_outputs(output: Path, payload: dict[str, Any]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "phase1_evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    rows = payload["scenarios"] + payload["speed_sweep"]
    if rows:
        columns = sorted({key for row in rows for key in row})
        with (output / "phase1_evaluation.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    summary = payload["summary"]
    lines = [
        "# Phase 1 Evaluation Summary",
        "",
        f"Experimental status: `{payload['experimental_status']}`",
        f"Goal success rate: `{summary.get('goal_success_rate')}`",
        f"Fall rate: `{summary.get('fall_rate')}`",
        f"Highest acceptable tested speed: `{payload.get('highest_acceptable_speed')}`",
        "",
        "AMP score is reported alongside independent slip, action-rate, power, upright, root-stability, velocity-smoothness, and fall proxies; it is not treated as standalone proof of naturalness.",
    ]
    (output / "PHASE1_EVALUATION_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scenario-manifest", type=Path, default=Path("evaluation/scenarios/phase1_goal_v1.json"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--video-output", type=Path)
    parser.add_argument("--metrics-output", type=Path, default=Path("artifacts/phase1_results/evaluation"))
    parser.add_argument("--speed-sweep", default="0.0,0.4,0.6,0.8,1.0,1.2")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument(
        "--physics-backend",
        choices=["mjx_jax", "mjx_warp"],
        default=None,
        help="Override saved training backend. Use mjx_jax for CPU eval.",
    )
    args = parser.parse_args()
    if args.device == "cpu":
        import jax

        jax.config.update("jax_default_device", jax.devices("cpu")[0])
        if args.physics_backend is None:
            args.physics_backend = "mjx_jax"
    checkpoint = args.checkpoint.resolve()
    manifest_path = args.scenario_manifest if args.scenario_manifest.is_absolute() else PROJECT_ROOT / args.scenario_manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    env, ppo_networks, params, normalizer, amp_runtime, _ = load_runtime(
        checkpoint,
        physics_backend=args.physics_backend,
    )
    rows = []
    for index, scenario in enumerate(manifest["scenarios"]):
        video = None
        if args.video_output is not None:
            video = args.video_output / f"{scenario['scenario_id']}.mp4"
        rows.append(
            evaluate_scenario(
                env,
                ppo_networks,
                params,
                normalizer,
                amp_runtime,
                scenario,
                args.seed + int(scenario["seed"]),
                video,
            )
        )
    speed_rows = []
    for index, speed in enumerate(float(value) for value in args.speed_sweep.split(",") if value.strip()):
        distance = 0.0 if speed == 0.0 else max(0.5, 2.0 * speed)
        scenario = {
            "scenario_id": f"speed_{speed:.2f}",
            "seed": 1000 + index,
            "initial_position": [0.0, 0.0],
            "initial_yaw": 0.0,
            "target_position": [distance, 0.0],
            "target_final_yaw": 0.0,
            "time_limit": 500,
            "category": "speed_sweep",
        }
        row = evaluate_scenario(env, ppo_networks, params, normalizer, amp_runtime, scenario, args.seed + 1000 + index, None)
        row["commanded_speed"] = speed
        row["speed_tracking_error"] = None if row["mean_speed"] is None else abs(row["mean_speed"] - speed)
        speed_rows.append(row)
    acceptable = [
        row["commanded_speed"]
        for row in speed_rows
        if row["goal_success"] and not row["fall"] and (row["foot_slip"] or 0.0) < 0.2
    ]
    payload = {
        "schema_version": 1,
        "checkpoint": str(checkpoint),
        "seed": args.seed,
        "seed_count": 1,
        "experimental_status": experimental_status(1),
        "scenario_manifest": str(manifest_path),
        "scenarios": rows,
        "speed_sweep": speed_rows,
        "highest_acceptable_speed": max(acceptable) if acceptable else None,
        "summary": summarize_rows(rows),
    }
    write_outputs(args.metrics_output, payload)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
