# Phase 1 Final Report

## Project Objective

Phase 1 implements simulation-only, flat-terrain, goal-conditioned natural humanoid locomotion on canonical v16 with 18 actions. The task is approach, brake, stop, orient to an independently sampled yaw, dwell for exactly 1.5 seconds, and receive connected targets without a physics reset. Joystick input remains a secondary adapter to the same goal policy.

Implementation status: `PHASE1_IMPLEMENTATION_COMPLETE`.

Experimental status: `PHASE1_EXPERIMENTS_NOT_RUN`.

## Architecture

`train.py` selects exactly one mode: `legacy_ppo`, `phase1_amp_ppo`, `phase1_amp_curriculum`, or `phase1_amp_goal`. Legacy direct-BVH remains on Brax PPO. All AMP modes use `amp/production.py`; an AMP-labelled preset cannot silently enter legacy PPO.

The production update order is rollout, real-state AMP feature extraction, replay insertion, discriminator update, one-time stopped-gradient style reward calculation, then PPO epochs over the fixed reward tensor.

## XML And Motion Dataset

- XML: `generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml`
- Actions: 18
- Motion manifest: `configs/motion/cmu_walk_amp_initial_v1.yaml`
- AMP features: `configs/motion/amp_features_phase1_v2.yaml`
- Calibrated expert walking speed: approximately 0.4-0.53 m/s

Random initialization samples standing or a valid selected motion phase, random heading, and a controlled perturbation. Fallen/get-up states are excluded and invalid sampled poses fall back to standing.

## AMP Design

The discriminator, optimizer, normalizer, and static replay buffer train with actual policy windows from MJX qpos/qvel. The style reward is normalized consistently with discriminator inputs and enters the PPO reward with stop-gradient. AMP remains active in curriculum and goal modes.

## Curriculum Design

Each vectorized environment stores level, success EMA, episodes/windows at level, success/failure counts, and promotion/demotion counts as fixed-shape JAX arrays. Levels are standing, slow forward, normal forward, fast forward, mixed forward, turn in place, velocity plus heading, and stop from motion.

Initial speed bands remain near the calibrated expert distribution. Bands toward 2.0 m/s are configuration-only experimental extrapolation and are not automatically unlocked. Promotion uses independent linear and yaw tracking, survival, upright, AMP quality, and stop success. Defaults are project engineering choices, not literature claims.

## Goal Task

The actor receives local target x/y, distance, and sine/cosine final-yaw error. It receives no global target and no explicit goal phase. The critic additionally receives global robot/target position, exact target yaw, phase, curriculum level, and dwell progress.

Goal state lives in the real MJX state info: target position, independent final yaw, phase, dwell counter, connected-goal count, and previous distance. The state machine is `APPROACH -> BRAKE -> ORIENT -> DWELL -> RESAMPLE`. Resample preserves qpos/qvel and does not terminate the episode.

## Reward Design

The production goal reward exposes progress, braking, approach heading, final orientation, dwell, one-time success bonus, AMP style, stability, regularization/contact, and termination. Progress is previous minus current target distance and is zeroed on resample. The legacy command task is not duplicated in goal mode.

## Training Pipeline

Production checkpoints contain actor, critic, PPO optimizer, observation normalizer, discriminator, AMP optimizer, AMP normalizer, replay buffer, AMP step, wrapped environment state including curriculum/goal state, RNG, transition count, and XML/motion/feature/resolved-config hashes.

## Evaluation Protocol

The deterministic manifest covers short front, long front, lateral, behind, large turn, stop/orient, and connected targets. Metrics include task success, category success, connected goals, time, path efficiency, position/yaw error, dwell, falls and termination reasons. Naturalness reports AMP score alongside slip, action rate, mechanical power, upright, root stability, velocity smoothness, and fall rate. A speed sweep reports the measured capability frontier.

## Baselines

- A: unchanged direct-BVH tracking baseline
- B: AMP with fixed/simple task distribution and no automatic curriculum
- C: AMP plus per-env locomotion and goal curriculum, proposed system

Main comparisons use the same canonical XML, seed set, transition budget, scenarios, evaluation code, and hardware. Non-comparable budgets are flagged by the aggregator.

## Efficiency Analysis

`tools/benchmark_phase1_training.py` sweeps 128, 256, 512, and 1024 environments, records first-update compile/warmup time, rollout time, PPO time, AMP overhead, transitions/s, update rates, allocator warnings, and OOM. The prior 4-4.5 GiB warning is treated as an allocator/performance observation unless execution fails.

## Known Limitations

- Long GPU quality experiments have not been run.
- The initial expert subset does not directly support natural 2 m/s walking.
- Promotion and reward defaults require evaluation-driven tuning.
- Video export depends on an available `imageio` FFmpeg backend.
- RTX 2060 optimal environment count remains unmeasured for the full trainer.

## Experimental Results

`PENDING_GPU_EXPERIMENT`

## Acceptance Criteria

| Criterion | Threshold | Measured value | Seed count | Status | Evidence/artifact |
| --- | ---: | --- | ---: | --- | --- |
| Simple/front success | >=90% | PENDING_GPU_EXPERIMENT | 0 | PENDING | `artifacts/phase1_results/` |
| Aggregate direction success | >=80% | PENDING_GPU_EXPERIMENT | 0 | PENDING | evaluation JSON/CSV |
| Dwell | 1.5 s | implementation: 75 x 0.02 s | 0 | PRELIMINARY | environment integration test |
| Final yaw error | <= configured 15 deg | PENDING_GPU_EXPERIMENT | 0 | PENDING | evaluation JSON |
| Stable across seeds | >=3 seeds | 0 | 0 | PENDING | aggregate JSON |
| Naturalness vs AMP baseline | no major collapse | PENDING_GPU_EXPERIMENT | 0 | PENDING | independent proxies plus AMP |
| Connected target without physics reset | required | implementation test | 0 | PRELIMINARY | production integration test |
| ERFI and DR | both off | enforced in Phase 1 modes | N/A | PASS | startup validation/config |
| Behind target support | required | scenario and sampler implemented | 0 | PRELIMINARY | scenario manifest |
| Useful speed range | >1 useful speed | PENDING_GPU_EXPERIMENT | 0 | PENDING | speed sweep |

Implementation completion is not research success. Any failed threshold must be reported as `EXPERIMENTAL_CRITERIA_NOT_YET_MET`.
