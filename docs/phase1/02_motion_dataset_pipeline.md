# Phase 1 Minibatch 2 Motion Dataset Pipeline

Date: 2026-08-06

Scope: motion dataset pipeline only. This minibatch did not implement an AMP
discriminator, AMP style reward, AMP replay buffer, goal-conditioned locomotion,
curriculum, projectiles, obstacle avoidance, AMASS, arm actuators, or XML
physics changes.

Canonical model:

```text
generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml
```

Initial motion input:

```text
BVH_walking_animation/tier1_debug_10.txt
```

The legacy direct-BVH reference workflow in `bvh_reference.py` remains in place.
The new pipeline lives under `motion/` and is used by the new build/inspect
tools only.

## 1. Architecture

New modules:

- `motion/manifest.py`: YAML loading, path resolution, content hashes, legacy
  `.txt` list conversion.
- `motion/bvh_loader.py`: BVH parser wrapper and hierarchy metadata.
- `motion/skeleton_mapping.py`: explicit YAML mapping and transform helpers.
- `motion/preprocessing.py`: coordinate conversion, heading normalization,
  resampling, quaternion generation, velocities.
- `motion/retargeting.py`: BVH-to-v16 target representation.
- `motion/features.py`: feature layout and motion/policy feature APIs.
- `motion/sampler.py`: JAX temporal window sampler.
- `motion/cache.py`: content-addressed cache.
- `motion/validation.py`: validation, joint-limit, and loopability reports.
- `motion/dataset.py`: build/save/load orchestration.

CLI tools:

```text
tools/build_motion_dataset.py
tools/inspect_motion_dataset.py
```

Configs:

```text
configs/motion/cmu_walk_phase1_v1.yaml
configs/motion/cmu_to_biomechanics_v1.yaml
configs/motion/amp_features_phase1_v2.yaml
```

## 2. Manifest Schema

The initial manifest is versioned with `schema_version: 1` and records:

- `dataset_id`;
- `source_format`;
- source `.txt` list path and hash;
- skeleton mapping path and hash;
- feature config path and hash;
- canonical v16 XML path and hash;
- preprocessing options;
- sampling options;
- explicit clip entries with enabled flag, tags, unknown CMU metadata, and
  content hash.

Relative paths are resolved repo-root-first, then manifest-location-relative.
Generated manifests can still be created from existing one-path-per-line `.txt`
lists with `motion.manifest.manifest_from_txt`.

## 3. Skeleton Mapping

The mapping is explicit in `configs/motion/cmu_to_biomechanics_v1.yaml`.

Mapped with documented transform:

| Source | Target |
| --- | --- |
| `LeftHip.Xrotation` | `left_hip_x` |
| `RightHip.Xrotation` | `right_hip_x` |
| `LeftKnee.Xrotation` | `left_knee_z` |
| `RightKnee.Xrotation` | `right_knee_z` |
| `LeftAnkle.Xrotation` | `left_ankle_y` |
| `RightAnkle.Xrotation` | `right_ankle_y` |

Ambiguous and not enabled in Phase 1:

- hip lateral/twist;
- abdomen/trunk;
- ankle roll until visual calibration.

Ignored for Phase 1:

- shoulders;
- elbows;
- wrists;
- head.

No fuzzy runtime mapping is used.

## 4. Coordinate System

Documented convention:

- CMU BVH root translation is treated as `[X lateral, Y up, Z forward]`.
- MuJoCo root translation is `[X forward, Y left, Z up]`.
- Conversion is `[bvh_z, bvh_x, bvh_y]`.
- Root yaw is approximated from `Hips.Yrotation`.
- Quaternions are stored in `xyzw` convention.
- `normalize_heading=true` subtracts the initial global yaw and root XY offset.
- Root height, local velocities, and relative joint configuration are preserved.

This is a conservative Phase 1 conversion. Full 3D BVH joint orientation/FK is
not used as a target yet.

## 5. Scaling

After Minibatch 2.5 calibration, default scaling method is:

```text
fixed_scale = 0.0254
```

This treats CMU-converted BVH translations as inches and converts root
translation/height/linear velocity to meters. The config also supports
`skeleton_height_ratio` and `leg_length_ratio`, but these are not enabled.
Reports include estimated source height, target height placeholder, applied
scale, method, and scale warnings.

## 6. Resampling

BVH clips are resampled from approximately 120 Hz to 50 Hz. Output has:

```text
frame_dt = 0.02
control_hz = 50
```

Implementation:

- linear interpolation for root translation;
- angle unwrapping before scalar joint/yaw interpolation;
- normalized yaw quaternions after resampling;
- finite-difference velocities from resampled signals.

Tests cover 120 Hz to 50 Hz duration/count, angular wrap, and quaternion
normalization.

## 7. Processed Format

The saved `.npz` stores padded static-shape arrays:

- `features`: `num_clips x max_frames x feature_dim`;
- `qpos`: `num_clips x max_frames x nq`;
- `qvel`: `num_clips x max_frames x nv`;
- `root_position`;
- `root_orientation`;
- `root_linear_velocity_local`;
- `root_angular_velocity_local`;
- `joint_positions`;
- `joint_velocities`;
- `valid_frame_mask`;
- `frame_counts`;
- JSON `metadata`;
- JSON `feature_layout`.

Current generated shape:

```text
features_shape = (10, 250, 19)
feature_dim = 19
```

## 8. Feature Layout

Generated machine-readable layout:

```text
artifacts/motion/amp_features_phase1_v2.json
artifacts/motion/cmu_walk_phase1_v1/feature_layout.json
```

Feature order:

| Group | Size |
| --- | ---: |
| `root_height` | 1 |
| `root_linear_velocity` | 3 |
| `root_angular_velocity` | 3 |
| `joint_positions` | 6 |
| `joint_velocities` | 6 |
| `body_positions` | 0 |
| `body_velocities` | 0 |
| `contacts_optional` | 0 |

Global XY and global yaw are excluded. Body/contact groups are present in the
layout but disabled until validated.

APIs:

```python
extract_motion_features(motion_state, feature_config)
extract_policy_motion_features(env_state, feature_config)
```

Both use the same order and shape.

## 9. Temporal Windows

Sampler API:

```python
sample_motion_windows(
    rng,
    features,
    valid_frame_mask,
    frame_counts,
    batch_size=...,
    window_length=2,
    frame_stride=1,
)
```

Default sampling distribution:

```text
uniform_by_clip
```

Each of the ten clips has expected probability `0.1`, avoiding accidental
dominance by longer clips. This is an experimental Phase 1 choice.

## 10. Cache

Content-addressed cache path:

```text
artifacts/motion_cache/<cache_key>/
```

Current cache key:

```text
a5a9c6cf90afef46c3078f685be0f4d9
```

The key depends on:

- pipeline schema/preprocessing version;
- manifest hash;
- mapping hash/content;
- feature config hash/layout;
- XML hash;
- clip content hashes;
- preprocessing config.

Cache outputs include metadata, processed arrays, validation report, feature
layout, and sampling distribution. Pickle is not used.

## 11. Validation Status

Generated report:

```text
artifacts/motion/cmu_walk_phase1_v1/validation_report.json
artifacts/motion/cmu_walk_phase1_v1/validation_report.md
```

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

All ten clips are accepted with warnings. No clip is silently accepted just
because parsing succeeded.

## 12. Joint Limits And Loopability

Joint-limit analysis records, for each actuator joint:

- min;
- max;
- model lower/upper limit;
- frames outside;
- percent outside;
- max exceedance.

Default policy is `warn`; values are not silently clamped by the new pipeline.

Loopability is classified as:

- `likely_loopable`;
- `possibly_loopable`;
- `not_loopable`;
- `unknown`.

No end/start stitching is performed.

## 13. Legacy Compatibility

`tests/test_motion_legacy_compatibility.py` compares the new pipeline against
legacy `bvh_reference.load_bvh_reference` for the same clip, same target model,
same default control pose, and the six legacy mapped joints. At source-rate
retargeting, the new output matches legacy within `1e-4`.

The old direct-BVH reference path remains untouched.

## 14. Smoke Results

Build:

```powershell
python tools\build_motion_dataset.py --manifest configs\motion\cmu_walk_phase1_v1.yaml --force-rebuild
```

Result:

```text
dataset=cmu_walk_phase1_v1 accepted=10 rejected=0
cache_key=a5a9c6cf90afef46c3078f685be0f4d9
features_shape=(10, 250, 19)
```

Inspect:

```powershell
python tools\inspect_motion_dataset.py --dataset artifacts\motion\cmu_walk_phase1_v1\processed_dataset.npz
```

Result: 10 clips, 1650 valid frames, 33.000 seconds, feature dim 19.
