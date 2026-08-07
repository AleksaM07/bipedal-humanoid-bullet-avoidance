# Phase 1 Minibatch 0 Repository Audit

Date: 2026-08-06

Scope: forensic audit only. No runtime training logic, rewards, environment
behavior, XML assets, checkpoint loading, ERFI/RAO, or domain-randomization code
was changed.

## 1. Audit Summary

- Existing active training path is `train.py` -> `BiomechanicsJoystickEnv` ->
  Brax PPO.
- Existing policy task is joystick velocity tracking, not goal-conditioned
  locomotion.
- Existing direct BVH path is a reference-target gait term and optional actor
  observation, not an AMP dataset/policy prior.
- The requested successful checkpoint exists locally under `runs/successful/...`
  and expects actor obs `116`, critic obs `543`, and action size `18`.
- `generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml` and
  `...v19.xml` have identical `nq`, `nv`, `nu`, body order, and joint count.
  v19 changes contacts/geoms/joints/actuators but remains shape-compatible with
  the named checkpoint by dimensions only.
- The ten clips in `BVH_walking_animation/tier1_debug_10.txt` all parse and pass
  the current six-joint retargeting path.
- Timeout and true terminal semantics are partially separated by Brax
  `EpisodeWrapper`/PPO GAE, but the project environment/evaluator does not
  expose explicit `terminated`, `truncated`, and `termination_reason` fields.
- Throughput was measured for 128, 256, and 512 envs on CPU, and for 128, 256,
  512, 1024, and 2048 envs on GPU. These were short environment-only rollout
  benchmarks. PPO update throughput was not measured in Minibatch 0.

## 2. Repository Architecture Map

| Subsystem | File/function | Responsibility | Shapes | JIT path | Change risk | Existing/missing tests |
| --- | --- | --- | --- | --- | --- | --- |
| Env class | `biomechanics_env.py:57` `BiomechanicsJoystickEnv` | MJX humanoid joystick locomotion env | action `nu`; obs dict or flat | yes, via Brax/JAX wrappers | high | smoke only; no unit tests found |
| Reset | `biomechanics_env.py:520` `reset` | initial pose, command, ERFI/RAO episode state, gait/BVH clip id | single env state | yes when wrapped/vectorized | high | no explicit reset reason tests |
| Step | `biomechanics_env.py:601` `step` | action smoothing, PD target, MJX substeps, reward, done, metrics | action `(18,)` for v16/v19 | yes | high | no NaN/shape unit tests |
| Actor/critic obs | `biomechanics_env.py:832` `_get_obs` | actor `state`; critic `privileged_state` | checkpoint v16 BVH: state `116`, privileged `543`; no-BVH v17 smoke: state `98`, privileged `525` | yes | very high; checkpoint-sensitive | observation compatibility checks exist in eval |
| Action preprocessing | `biomechanics_env.py:601` and `:805` | nan clamp, clip to `[-1,1]`, exponential smoothing, action scale to position target, optional torque injection | policy action `(18,)`, ctrl `(18,)` | yes | high | no isolated tests |
| PD/control interface | `biomechanics_model.py:346` `add_actuators`; `config.py:355` `ACTUATOR_SPECS` | position actuators with `kp`, `ctrlrange`, `forcerange` | v16/v19 `nu=18` | XML loaded before JIT | high | XML load validation only |
| Reward | `biomechanics_env.py:918` `_get_reward` | joystick tracking, progress, posture, gait/ref, contact, regularization, fall override | scalar | yes | high | no decomposition tests |
| Termination | `biomechanics_env.py:1056` `_get_done`; `:1061` `_get_done_reasons` | low height, torso tip, NaN qpos/qvel | scalar bool | yes | high | missing terminated/truncated target tests |
| ERFI/RAO | `biomechanics_env.py:775` `sample_erfi_torque`; `train.py:787` `_with_erfi50_split` | random force injection or random action offset split | `(18,)` torque per env | yes | medium/high | no deterministic split test |
| Domain randomization | `biomechanics_env.py:1471` `domain_randomize`; `train.py:611` wrapper | reset-time MJX model bank selection | banked model leaves over env batch | yes through vmap | high | no wrapper restore/shape tests |
| Training entry | `train.py:406` `run_training`; `train.py:957` CLI | config, run dir, envs, PPO call, checkpoint/resume | vectorized PPO batches | yes inside Brax | high | debug smoke available |
| PPO config | `config.py:573` `default_biomechanics_ppo_config` | Brax PPO hyperparameters/network keys | actor key `state`, value key `privileged_state` | train-time | medium | no config hash tests |
| Config system | `config.py:627` `EnvConfig`; `:674` `TrainConfig` | dataclass bridge from CLI/saved run configs | JSON serializable dicts | outside JIT | medium | no schema tests |
| BVH list expansion | `config.py:494` `expand_reference_gait_files` | txt list plus direct files -> file list | list of paths | outside JIT | low/medium | no list parser tests |
| BVH parser/retarget | `bvh_reference.py:171` `_parse_bvh`; `:95` `load_bvh_reference` | parse CMU BVH and retarget six leg channels | per clip `(frames, action_size)` | outside JIT; loaded into static JAX arrays | high for AMP reuse | no motion unit tests |
| BVH padded batch | `bvh_reference.py:46` `load_bvh_references` | pad clips for static JAX shapes | `(clips, max_frames, action_size)` | used in JIT step after loading | medium/high | no cache/window tests |
| Evaluation | `evaluate.py:502` CLI; `:426` `simulation_step` | viewer/eval rollout with checkpoint policy and joystick commands | single env state/action | yes | medium | manual/inspect only |
| Eval compatibility | `evaluate.py:244`, `:327` | action and observation mismatch checks | scalar sizes | outside JIT | medium | no automated tests |
| Done reporting | `evaluate.py:413` `print_done_reason` | prints local low/tip/invalid metrics | no timeout reason | outside JIT | medium | missing reason taxonomy |
| Checkpoint metadata | `train.py:376` `save_run_config`; checkpoint `ppo_network_config.json` | run config plus Brax network metadata | named checkpoint: action `18`, state `116`, privileged `543` | outside JIT | high | compatibility checks exist, no version field |

## 3. Confirmed Current Training Configuration

Shared defaults from code:

- Control frequency: `ctrl_dt=0.02` -> 50 Hz (`config.py:548`).
- Physics frequency: `sim_dt=0.005` -> 200 Hz (`config.py:549`).
- Environment base episode length: `1000` (`config.py:550`), while Brax PPO
  training uses `episode_length=500` by default (`config.py:589`).
- PPO: discount `0.97`, GAE lambda `0.95`, unroll length `20`, batch size
  `512`, minibatches `8`, updates per batch `4`, learning rate `3e-4`
  (`config.py:593-602`).
- Network: actor `(512, 256, 128)`, critic `(512, 256, 128)`, activation `silu`,
  actor obs key `state`, critic obs key `privileged_state`
  (`config.py:605-609`).
- Runtime default XML in code is currently `trainfast_v17` through
  `SCENE_XML_VERSION`, but the successful legacy BVH runs below pin v16 through
  `xml_path`.

Reconstructed presets from saved configs:

| Preset | Evidence | Command/profile | ERFI | DR | XML | num_envs | batch | actor/critic/action | Checkpoint compatibility |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- | --- |
| `legacy_forward_bvh` | `runs/successful/biomechanics_noerfi_nodr_forward_ref_bvh_v10_18350_resume_forward.../config.json` | `forward`, `reference_gait=bvh` | off | off | v16 | 1024 | 512 | checkpoint metadata: state `116`, privileged `543`, action `18` | compatible with v16 by saved metadata |
| `legacy_standard_bvh` | requested successful run config and checkpoint metadata | `standard`, `reference_gait=bvh` | off | off | v16 | 512 | 256 | state `116`, privileged `543`, action `18` | confirmed for `000087040000` |
| `legacy_standard_bvh_erfi_dr` | `runs/successful/biomechanics_ref_bvh_v10_best87040_erfi_dr_180m.../config.json` | `standard`, `reference_gait=bvh` | on | on | v16 | 512 | 256 | expected same schema as resumed checkpoint | config confirms resume from `legacy_standard_bvh` |

Values not confirmed from code or saved configs are marked `UNCONFIRMED`:

- Exact CLI command strings for historical runs: `UNCONFIRMED`; configs store
  effective env/train/Brax values, not original shell commands.
- GPU PPO throughput for the three legacy presets: `UNCONFIRMED`; Minibatch 0
  GPU benchmark measured environment rollout only, not PPO updates.

## 4. XML v16/v19 Comparison

Generated artifacts:

- `artifacts/audits/xml_v16_vs_v19.json`
- `artifacts/audits/xml_v16_vs_v19.md`

Summary:

| Field | v16 | v19 |
| --- | ---: | ---: |
| `nq` | 40 | 40 |
| `nv` | 39 | 39 |
| `nu` | 18 | 18 |
| `nbody` | 17 | 17 |
| `njnt` | 34 | 34 |
| `ngeom` | 17 | 19 |
| `nsite` | 80 | 80 |
| `nkey` | 2 | 2 |

Findings:

- Body order is identical and no bodies are added/removed.
- Changed joints: 12.
- Changed geoms: 8.
- Changed position actuators: 10.
- Contact excludes are unchanged.
- Keyframe dimensions are unchanged.
- v19 adds/changes collision masks: floor `contype=1 conaffinity=0`, foot soles
  `contype=2 conaffinity=1`, and illegal body contacts `contype=4
  conaffinity=1`.
- v19 has head and arm joints without position actuators:
  `head_x`, `head_y`, `head_z`, both shoulders, elbows, and wrists.
- Existing ground/contact masks are not enough for future projectile hitboxes;
  they are training contact masks, not a projectile collision layer.
- Checkpoint metadata for `000087040000` matches actor obs `116` and action
  size `18` for both v16 and v19 by dimensions. This is not proof that v19 is
  physics-compatible or should become canonical.

## 5. Motion Dataset Status

Generated artifacts:

- `artifacts/audits/motion_dataset_report.json`
- `artifacts/audits/motion_dataset_report.md`

Input: `BVH_walking_animation/tier1_debug_10.txt`.

All ten clips exist, parse, have 120 Hz frame time metadata, and pass the
current preprocessing path. Current retargeting only maps:

| BVH source | Target actuator |
| --- | --- |
| `LeftHip` | `left_hip_x` |
| `RightHip` | `right_hip_x` |
| `LeftKnee` | `left_knee_z` |
| `RightKnee` | `right_knee_z` |
| `LeftAnkle` | `left_ankle_y` |
| `RightAnkle` | `right_ankle_y` |

The other actuated joints are not motion-mapped by the current BVH reference
path: trunk joints, hip lateral/twist joints, and ankle roll joints remain at
default/reference values.

| Clip | Frames | Duration s | Status | Max retarget jump rad |
| --- | ---: | ---: | --- | ---: |
| `02_01.bvh` | 343 | 2.86 | accepted | 0.0460 |
| `02_02.bvh` | 298 | 2.48 | accepted | 0.0536 |
| `05_01.bvh` | 598 | 4.98 | accepted | 0.0792 |
| `06_01.bvh` | 494 | 4.12 | accepted | 0.0471 |
| `07_01.bvh` | 316 | 2.63 | accepted | 0.1514 |
| `07_02.bvh` | 329 | 2.74 | accepted | 0.1381 |
| `07_03.bvh` | 415 | 3.46 | accepted | 0.1007 |
| `07_06.bvh` | 417 | 3.47 | accepted | 0.1114 |
| `07_07.bvh` | 379 | 3.16 | accepted | 0.1147 |
| `07_08.bvh` | 362 | 3.02 | accepted | 0.1409 |

Not yet implemented in current repo: cached preprocessing, structured motion
manifest, random temporal window sampler, heading/translation invariant AMP
features, and explicit skeleton mapping config.

## 6. PPO Reset Semantics

Confirmed:

- Local env true failures are encoded only as `state.done` from low height,
  torso tip, or NaN qpos/qvel (`biomechanics_env.py:1056-1067`).
- `_get_reward` applies `FALL_REWARD=-25` whenever local `_get_done(data)` is
  true (`biomechanics_env.py:1047-1054`); timeout is not part of local `_get_done`.
- Brax `EpisodeWrapper` adds `state.info["truncation"]` for timeouts and
  preserves local termination in `state.done`.
- Installed Brax PPO GAE accepts separate `truncation` and `termination`; it
  masks truncation while using termination to zero bootstrap.
- `train.py` passes `extra_fields = ['truncation', 'episode_metrics',
  'episode_done']` through the Brax PPO training path.

Gaps:

- The project env does not expose explicit `terminated`, `truncated`, or
  `termination_reason`.
- The evaluator reports low height, tipped, and invalid, but not timeout as a
  separate reset reason (`evaluate.py:413`).
- There is no unit test proving fall and timeout value targets differ in this
  project.
- Aggregated reset reason logging is incomplete.

## 7. Throughput Benchmark

Added opt-in benchmark. CPU run:

```powershell
python tools\benchmark_training.py --device cpu --allow-cpu --num-envs 128,256,512 --warmup-steps 1 --rollout-steps 5
```

Outputs:

- `artifacts/benchmarks/baseline_training_benchmark.csv`
- `artifacts/benchmarks/baseline_training_benchmark.json`

Measured on Windows CPU backend with JAX `0.10.0`; `nvidia-smi` saw RTX 2060
6 GB, but this specific run was explicitly on CPU.

| num_envs | status | compile s | warmup s | rollout s | env steps/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | ok | 73.44 | 51.52 | 1.92 | 333.83 |
| 256 | ok | 79.75 | 51.38 | 4.54 | 282.06 |
| 512 | ok | 83.73 | 54.79 | 6.92 | 369.98 |

GPU environment-rollout run:

```bash
python tools/benchmark_training.py --device gpu --num-envs 128,256,512,1024,2048 --warmup-steps 1 --rollout-steps 5
```

| num_envs | status | compile s | warmup s | rollout s | env steps/s | nvidia-smi before/after MiB |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 128 | ok | 90.46 | 56.28 | 0.46 | 1383.78 | 4088 / 4184 |
| 256 | ok | 98.85 | 61.76 | 0.43 | 2969.34 | 4184 / 4224 |
| 512 | ok | 99.76 | 60.41 | 0.48 | 5322.46 | 4224 / 4196 |
| 1024 | ok | 103.24 | 63.41 | 0.69 | 7378.69 | 4194 / 4165 |
| 2048 | ok | 80.46 | 52.43 | 1.43 | 7185.33 | 4163 / 4165 |

PPO updates/s: not measured in Minibatch 0. The values above are short
environment-only rollout measurements. The `nvidia-smi` memory readings are
device total usage snapshots and may be affected by JAX allocator/preallocation
behavior; they are not reliable peak process allocation values.

1024 envova je najbolji trenutno izmeren broj za kratki environment-only rollout
benchmark bez AMP-a i PPO update merenja.

Five measured rollout steps are too few for a final capacity or long-running
stability decision. Minibatch 1 must add a longer steady-state env benchmark and
a small PPO training-block benchmark.

## 8. Confirmed Bugs / Risks

- No project-level `terminated`/`truncated`/`termination_reason` API.
- Evaluation cannot distinguish timeout from non-timeout reset reasons.
- Reward decomposition is not logged by grouped categories; only individual
  metrics are exposed.
- Checkpoint compatibility is shape-based; no explicit checkpoint version hash
  or XML hash gate exists.
- Current BVH reference path is not a full motion dataset pipeline and does not
  randomize motion phase for state initialization.
- Current direct BVH mapping controls only six leg-related target channels.
- Runtime code default XML version is v17, while the requested successful
  checkpoint pins v16. Resume logic can infer XML from saved configs, but this
  remains a compatibility risk if configs are absent.

## 9. Uncertain Or Unverified Points

- Original shell commands for historical presets are not stored.
- PPO update throughput for 128/256/512/1024/2048 envs was not measured.
- GPU environment-rollout benchmark was run, but it was short and should not be
  used as a final capacity conclusion.
- v19 physics compatibility is not proven by dimension compatibility.
- Root speed estimates in the motion report are in BVH position units per
  second; the current audit does not certify metric scaling.
- Loopability is heuristic only in Minibatch 0.
- No paper equations or section numbers were entered into the reference
  registry because no formula verification was performed in this minibatch.

## 10. Proposed Exact Changes For Minibatch 1

1. Add explicit termination reason constants:
   `NONE`, `FALL`, `ILLEGAL_GROUND_CONTACT`, `OUT_OF_BOUNDS`,
   `NUMERICAL_FAILURE`, `TIMEOUT`.
2. Extend env state info/metrics with `terminated`, `truncated`, and
   `termination_reason` while preserving legacy `done`.
3. Keep timeout as truncation from Brax/EpisodeWrapper and ensure it does not
   receive fall penalty.
4. Add a unit test around Brax PPO `compute_gae` or a small local wrapper that
   numerically proves timeout bootstraps while fall termination does not.
5. Add run metadata recording: git commit, config hash, CLI command, XML hash,
   motion-list hash, transitions, updates, throughput, hardware, and termination
   counts.
6. Add backward-compatible reward decomposition metrics grouped into task,
   style/reference, stability, contact, regularization, termination, and total.
7. Add phase1 preset names as config/CLI schema only; `phase1_amp_bootstrap`
   should reject running until AMP exists.
8. Add a small PPO sweep/benchmark interface for `unroll_length`, `discount`,
   `gae_lambda`, `num_envs`, and `batch_size`.

## 11. Changed Files

New files:

- `REFERENCES.md`
- `references/registry.yaml`
- `tools/audit_xml_models.py`
- `tools/audit_motion_dataset.py`
- `tools/benchmark_training.py`
- `docs/phase1/00_repository_audit.md`

Generated artifacts:

- `artifacts/audits/xml_v16_vs_v19.json`
- `artifacts/audits/xml_v16_vs_v19.md`
- `artifacts/audits/motion_dataset_report.json`
- `artifacts/audits/motion_dataset_report.md`
- `artifacts/benchmarks/baseline_training_benchmark.csv`
- `artifacts/benchmarks/baseline_training_benchmark.json`
- `artifacts/benchmarks/legacy_smoke_runs/...`

Pre-existing untracked files not touched:

- `glavna ideja.md`
- `~$rl-locomotion-comparison.xlsx`

## 12. Test Commands And Results

```powershell
python -m py_compile tools\audit_xml_models.py tools\audit_motion_dataset.py tools\benchmark_training.py
```

Result: passed.

```powershell
python tools\audit_xml_models.py
```

Result: passed; generated XML JSON/Markdown artifacts.

```powershell
python tools\audit_motion_dataset.py
```

Result: passed; generated motion dataset JSON/Markdown artifacts.

```powershell
python tools\benchmark_training.py --device cpu --allow-cpu --num-envs 128,256,512 --warmup-steps 1 --rollout-steps 5
```

Result: passed for all three env counts on CPU. PPO update throughput not
measured.

```powershell
python train.py --debug-run --device cpu --allow-cpu --bare --no-checkpoints --timesteps 20 --num-envs 4 --num-evals 0 --episode-length 20 --batch-size 4 --reference-gait none --out artifacts\benchmarks\legacy_smoke_runs
```

Result: passed with exit code 0. It ran no-checkpoint CPU legacy training smoke
and wrote `.../20260806_1627_bio_bare_20_s`. However, this smoke used the
runtime default v17 XML because no explicit `--xml-path` was passed. From
Minibatch 1 onward, all legacy-v16 and Phase 1 smoke tests must pass
`--xml-path generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml`.
Brax overshot requested timesteps to 200 callback steps in this debug
configuration.

Previous attempted smoke:

```powershell
python train.py --debug-run --device cpu --allow-cpu --bare --no-checkpoints --timesteps 1000 --num-envs 4 --num-evals 0 --episode-length 20 --batch-size 4 --reference-gait none --out artifacts\benchmarks\legacy_smoke_runs
```

Result: shell timeout at 300 s, but log reached `trening gotov`; not counted as
the clean smoke result.
