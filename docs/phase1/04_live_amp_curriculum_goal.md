# Phase 1 Minibatch 4 + 5 Live AMP, Curriculum, Goal

Date: 2026-08-06

Scope: live AMP reward/PPO technical integration, JAX-safe locomotion
curriculum utilities, JAX-safe goal locomotion utilities, presets, tests, and
smoke artifacts. No projectiles, obstacle navigation, global planner, AMASS,
arm actuators, XML physics changes, CBF, mixture-of-experts, latent/action
residual, domain randomization, ERFI/RAO, or rough terrain were implemented.

## 1. Live AMP PPO Integration

Implemented in `amp/live_ppo.py`.

The technical loop uses:

- real `BiomechanicsJoystickEnv` rollout states;
- central `extract_policy_motion_features`;
- policy AMP windows shaped `[batch, 2, 19]`;
- expert windows from `cmu_walk_amp_initial_v1`;
- AMP discriminator update;
- stopped-gradient AMP style reward;
- Brax PPO networks and `brax.training.agents.ppo.losses.compute_ppo_loss`;
- PPO actor/value parameter update;
- checkpoint save/load for PPO and AMP state.

This is a project-owned technical loop for integration validation. It does not
replace the long-run Brax `ppo.train` path for legacy presets.

## 2. Data Flow

```text
env step
-> qpos/qvel policy features
-> [phi_t, phi_t+1] policy windows
-> replay buffer
-> expert/policy discriminator batch
-> discriminator update
-> style reward with stop_gradient
-> fixed PPO reward tensor
-> Brax PPO loss/update
```

The same transition reward is used for the PPO update, avoiding reward changes
between PPO epochs in the technical smoke.

## 3. Reward Composition

Bootstrap technical reward:

```text
r = task_forward_tracking
  + amp_style_reward
  + stability_height
  + small_action_regularization
```

Logged groups include:

- `reward/task`;
- `reward/style`;
- `reward/stability`;
- `reward/regularization`;
- `reward/pre_override_total`;
- `reward/final_total`.

## 4. Live AMP Smoke

Command:

```powershell
python tools\live_amp_ppo_smoke.py --updates 1 --output-dir artifacts\amp_live_smoke\phase1_amp_bootstrap_v16
```

Result:

- policy window shape: `[4, 2, 19]`;
- `amp/nonfinite_count=0`;
- discriminator parameter delta: `0.0622`;
- policy parameter delta: `0.0337`;
- value parameter delta: `0.0519`;
- resume step: `1`;
- replay size: `4`.

## 5. Curriculum

Implemented in `curriculum.py`.

Levels:

| Level | Meaning |
| ---: | --- |
| 0 | standing |
| 1 | slow forward |
| 2 | normal forward |
| 3 | fast forward |
| 4 | mixed forward speed |
| 5 | turning in place |
| 6 | heading-conditioned movement |
| 7 | stop from motion |

Per-env state is JAX arrays:

- `level`;
- success/failure counts;
- rolling success EMA;
- episodes at level;
- promotion/demotion counts.

Promotion/demotion thresholds are experimentally selected and configurable.

## 6. Command Distribution

Internal command:

```text
desired_forward_speed
desired_lateral_speed
desired_yaw_rate
```

Initial speed ranges:

- standing: `0.0`;
- slow: `0.3-0.6 m/s`;
- normal: `0.4-0.8 m/s`;
- fast: `0.6-1.0 m/s`.

Lateral speed remains zero in this phase. Yaw appears in turning/heading levels.

## 7. Goal Locomotion

Implemented in `goal_locomotion.py`.

Actor target observation is local-heading frame:

```text
relative_target_x
relative_target_y
distance_to_target
sin(final_yaw_error)
cos(final_yaw_error)
current_task_phase
```

No absolute global XY is included.

State machine:

```text
APPROACH=0
BRAKE=1
ORIENT=2
DWELL=3
RESAMPLE=4
```

Success requires position, speed, yaw, and consecutive dwell steps. A connected
target resamples without physics reset and increments `connected_goals_count`.

## 8. Goal Reward

Grouped reward terms:

- goal progress;
- braking;
- final orientation;
- dwell;
- success bonus;
- AMP style;
- final total.

Progress is reset on target resampling to avoid reward spikes.

## 9. Joystick Adapter

`joystick_goal_adapter` maps joystick direction/magnitude to the same goal
interface. Zero joystick maps to current position and standing objective.

## 10. Evaluation Manifest

Added:

```text
evaluation/scenarios/phase1_goal_v1.json
```

Categories:

- `short_front`;
- `long_front`;
- `lateral`;
- `behind`;
- `large_turn`;
- `stop_and_orient`;
- `connected_targets`.

## 11. Presets

Active presets:

- `phase1_amp_bootstrap_v16`;
- `phase1_locomotion_curriculum_v16`;
- `phase1_goal_locomotion_v16`.

All use canonical v16, ERFI off, DR off.

## 12. Remaining Limitations

- The live AMP loop is a technical project-owned loop, not a full replacement
  for long-run Brax `ppo.train`.
- Curriculum and goal utilities are implemented and tested, but not yet wired
  deeply into the production env reward/observation path.
- CPU smoke validates mechanics, not gait quality.

