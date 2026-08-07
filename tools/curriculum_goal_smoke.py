"""Run tiny curriculum and goal-state technical smoke checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from curriculum import (
    CurriculumConfig,
    command_for_level,
    init_curriculum_state,
    load_curriculum_checkpoint,
    save_curriculum_checkpoint,
    update_curriculum_state,
)
from goal_locomotion import (
    DWELL,
    GoalConfig,
    goal_observation,
    goal_reward,
    init_goal_state,
    joystick_goal_adapter,
    update_goal_state,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/curriculum_goal_smoke")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = CurriculumConfig(ema_alpha=1.0, min_episodes_before_promotion=2)
    curriculum = init_curriculum_state(4)
    commands = command_for_level(jax.random.PRNGKey(0), curriculum.level, cfg)
    for _ in range(2):
        curriculum = update_curriculum_state(
            curriculum,
            jnp.array([True, True, False, False]),
            jnp.array([False, False, True, True]),
            cfg,
        )
    ckpt = out / "curriculum_state.npz"
    save_curriculum_checkpoint(ckpt, curriculum)
    loaded_curriculum = load_curriculum_checkpoint(ckpt)

    root = jnp.zeros((2, 2), dtype=jnp.float32)
    yaw = jnp.zeros((2,), dtype=jnp.float32)
    goal_cfg = GoalConfig(dwell_steps=1, min_distance=0.1, max_distance=0.1)
    goal = init_goal_state(jax.random.PRNGKey(1), root, yaw, jnp.array([0, 3]), goal_cfg)
    goal.phase = jnp.array([DWELL, DWELL])
    new_goal, goal_metrics = update_goal_state(
        jax.random.PRNGKey(2),
        goal,
        root,
        yaw,
        jnp.zeros((2,)),
        jnp.array([0, 3]),
        goal_cfg,
    )
    reward, reward_metrics = goal_reward(
        goal,
        new_goal,
        root,
        yaw,
        jnp.zeros((2,)),
        jnp.ones((2,)) * 0.1,
        goal_cfg,
    )
    obs = goal_observation(new_goal, root, yaw)
    joystick_target, _ = joystick_goal_adapter(jnp.array([[0.0, 0.0], [1.0, 0.0]]), root, yaw)
    result = {
        "commands_shape": list(commands.shape),
        "curriculum_level": [int(x) for x in loaded_curriculum.level],
        "promotion_count": [int(x) for x in loaded_curriculum.promotion_count],
        "goal_observation_shape": list(obs.shape),
        "connected_goals_count": [int(x) for x in new_goal.connected_goals_count],
        "goal_reward_mean": float(jnp.mean(reward)),
        "goal_success": [float(x) for x in goal_metrics["goal/success"]],
        "reward_success_bonus": [float(x) for x in reward_metrics["reward/success_bonus"]],
        "joystick_zero_target_current": bool(jnp.allclose(joystick_target[0], root[0])),
    }
    (out / "curriculum_goal_smoke_result.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
