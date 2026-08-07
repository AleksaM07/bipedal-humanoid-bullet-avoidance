# Phase 1 Minibatch 2.5 + 3 Calibration And AMP Bootstrap

Date: 2026-08-06

Scope: motion calibration, visual preview, initial AMP subset, and a minimal
technical AMP implementation. This minibatch does not implement
goal-conditioned locomotion, locomotion curriculum, projectiles, obstacle
avoidance, AMASS, arm actuators, XML physics changes, CBF, mixture-of-experts,
or latent residuals.

## 1. Root Units And Scaling

The previous dataset treated raw BVH translation values as meters, producing
average root speeds around 15-29 m/s. That is not physically plausible walking.

Checked interpretations:

| Interpretation | Mean speed | Mean rough skeleton/root scale | Finding |
| --- | ---: | ---: | --- |
| raw meters | 21.93 m/s | tens of meters | impossible |
| centimeters | 0.22 m/s | too small for CMU human scale | unlikely |
| inches | 0.56 m/s | plausible slow/normal walk root motion | selected |
| skeleton-height ratio | configurable | needs visual calibration | not enabled |
| leg-length ratio | configurable | needs visual calibration | not enabled |

Decision: use `fixed_scale: 0.0254`, marked `MODEL_CALIBRATED`.

Scaling applies to root position, root height, displacement, and root linear
velocity. It does not apply to joint angles, angular velocities, or quaternions.

Full dataset cache key changed from `afe84ffd0a7ef0fea1f30703ab146835` to:

```text
a5a9c6cf90afef46c3078f685be0f4d9
```

## 2. Corrected Clip Speeds

| clip | status | frames before | frames after | duration | average root speed | mapped DoFs | warnings | valid AMP windows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `02_01.bvh` | accepted_with_warnings | 343 | 143 | 2.850 | 0.532 | 6 | large angular jump | 142 |
| `02_02.bvh` | accepted | 298 | 125 | 2.475 | 0.732 | 6 | none | 124 |
| `05_01.bvh` | accepted | 598 | 250 | 4.975 | 0.397 | 6 | none | 249 |
| `06_01.bvh` | accepted_with_warnings | 494 | 206 | 4.108 | 0.469 | 6 | large angular jump | 205 |
| `07_01.bvh` | accepted | 316 | 132 | 2.625 | 0.616 | 6 | none | 131 |
| `07_02.bvh` | accepted | 329 | 138 | 2.733 | 0.597 | 6 | none | 137 |
| `07_03.bvh` | accepted | 415 | 173 | 3.450 | 0.461 | 6 | none | 172 |
| `07_06.bvh` | accepted | 417 | 174 | 3.467 | 0.557 | 6 | none | 173 |
| `07_07.bvh` | accepted | 379 | 158 | 3.150 | 0.600 | 6 | none | 157 |
| `07_08.bvh` | accepted | 362 | 151 | 3.008 | 0.619 | 6 | none | 150 |

## 3. Visual Preview

Preview tool:

```powershell
python tools\render_motion_dataset.py --dataset artifacts\motion\cmu_walk_amp_initial_v1\processed_dataset.npz --xml generated_models\human_male_180cm_75kg_standard_trainfast_v16.xml --all-clips
```

Output:

```text
artifacts/motion_previews/cmu_walk_amp_initial_v1/
```

All four selected subset clips rendered successfully. Each preview shows root
path, side/root-height view, root speed, and mapped joint traces. These are
kinematic previews only, not proof of dynamic feasibility.

## 4. Joint Limits

After fixing root scale and using the target neutral pose consistently, the
initial ten-clip report no longer has joint-limit exceedance warnings. The
pipeline still records exact per-joint min/max, target range, outside-frame
count, percent outside, and max exceedance in:

```text
artifacts/motion/cmu_walk_phase1_v1/validation_report.json
```

Default policy remains `warn`; no silent clamping.

## 5. Torso/Pelvis Decision

Investigated source candidates: `Hips`, `lowerback`, `Chest`, `Chest2`.
Target candidates: `abdomen_x/y/z`, `pelvis_x/y/z`.

Decision for this batch: keep torso/pelvis mappings disabled and marked
`ambiguous`/`provisional` until visual calibration is stronger. The final AMP
feature layout remains minimal. This avoids teaching the discriminator from
unverified trunk-axis semantics.

## 6. Selected Feature Layout

Final feature config:

```text
configs/motion/amp_features_phase1_v2.yaml
```

Feature dim: `19`.

Groups:

- root height: 1;
- local root linear velocity: 3;
- local root angular velocity: 3;
- six leg joint positions: 6;
- six leg joint velocities: 6;
- body/contact groups disabled.

Expert and policy feature extractors share the same layout and are tested.

## 7. Initial AMP Subset

Initial subset manifest:

```text
configs/motion/cmu_walk_amp_initial_v1.yaml
```

Selected clips:

| clip | reason |
| --- | --- |
| `02_01.bvh` | plausible calibrated speed, no joint-limit issue; angular warning kept visible |
| `05_01.bvh` | slow clean walking clip |
| `06_01.bvh` | useful normal walking variation; angular warning kept visible |
| `07_03.bvh` | no warnings and reasonable calibrated speed |

Subset dataset:

```text
features_shape=(4, 250, 19)
cache_key=7df63e1baee703103be4180d40769caf
```

## 8. AMP Architecture

New package:

```text
amp/
```

Modules:

- `discriminator.py`: Flax MLP discriminator;
- `loss.py`: expert/policy BCE loss, gradient penalty, style reward transform;
- `normalizer.py`: shared running feature normalizer;
- `replay_buffer.py`: static-shape JAX replay buffer;
- `checkpoint.py`: discriminator/optimizer/normalizer/replay metadata save/load;
- `trainer.py`: tiny technical AMP update loop used by smoke tests.

`phase1_amp_bootstrap_v16` is now an implemented opt-in preset using canonical
v16, flat terrain, ERFI off, and DR off. `phase1_goal_locomotion_v16` remains a
placeholder.

## 9. Discriminator, Loss, Reward

Discriminator:

- MLP hidden layers `(256, 128)`;
- activation `tanh`;
- logits output.

Loss:

- expert label: 1;
- policy label: 0;
- sigmoid BCE expert term;
- sigmoid BCE policy term;
- gradient penalty around expert samples;
- AdamW optimizer.

Style reward:

```text
-log(1 - sigmoid(logit) + epsilon)
```

Then clipped and multiplied by configurable style weight. Smoke value remained
finite.

These are registered as implementation/engineering defaults for the minimal
bootstrap, not as claimed paper-equation reproductions.

## 10. Replay Buffer And Normalization

Replay buffer:

- static shape `(capacity, window_length, feature_dim)`;
- circular insert;
- deterministic JAX sampling;
- cold start supported.

Normalizer:

- shared expert/policy running mean/variance/count;
- checkpointed with discriminator and replay buffer state.

## 11. Checkpoint/Resume

AMP checkpoint contains:

- discriminator params;
- optimizer state;
- feature normalizer mean/variance/count;
- replay buffer data/index/size;
- step;
- motion manifest hash;
- feature config hash;
- XML hash.

Smoke checkpoint resumed at step `2` with replay size `16`.

## 12. Smoke Result

Command:

```powershell
python tools\amp_smoke_train.py --preset phase1_amp_bootstrap_v16 --updates 2 --expert-batch-size 8 --policy-batch-size 8 --output-dir artifacts\amp_smoke\phase1_amp_bootstrap_v16
```

Result summary:

```text
feature_dim=19
window_shape=[2, 19]
amp/nonfinite_count=0
amp/style_reward_weighted=0.1411
resume_step=2
resume_replay_size=16
```

This is a technical smoke only. It does not demonstrate policy quality.

## 13. GPU Command For User

Run this from the WSL CUDA JAX environment after confirming CUDA-enabled
`jaxlib`:

```bash
python tools/build_motion_dataset.py --manifest configs/motion/cmu_walk_amp_initial_v1.yaml
python tools/amp_smoke_train.py --preset phase1_amp_bootstrap_v16 --updates 5 --expert-batch-size 64 --policy-batch-size 64 --output-dir artifacts/amp_smoke/wsl_gpu_phase1_amp_bootstrap_v16
python train.py --preset phase1_amp_bootstrap_v16 --debug-run --device gpu --timesteps 200 --num-envs 128 --num-evals 0 --episode-length 100 --batch-size 128 --no-checkpoints --out artifacts/benchmarks/amp_gpu_smoke_runs
```

Do not treat this as a serious training run.

## 14. Remaining Risks

- Preview is kinematic, not dynamic.
- Torso/pelvis mapping is still not enabled.
- AMP smoke uses synthetic policy-like negative windows for discriminator
  technical validation; full PPO transition integration remains the next step.
- GPU execution was not attempted here because previous local JAX environment
  did not expose CUDA.

