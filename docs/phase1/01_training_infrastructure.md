# Phase 1 Minibatch 1 Training Infrastructure

Production AMP profiling, the corrected technical smoke, and the MJX-JAX versus
MJX-Warp audit are documented in
[`05_production_performance_and_warp_audit.md`](05_production_performance_and_warp_audit.md).

Date: 2026-08-06

Scope: stable training infrastructure only. This minibatch did not implement
AMP, a new motion dataset pipeline, goal-conditioned locomotion, projectiles, or
XML physics changes. Canonical Phase 1 and legacy smoke tests explicitly use:

```text
generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml
```

v19 remains an audited alternative model, not the canonical Phase 1 model.

## 1. Termination Semantics

The environment now exposes JIT-safe integer termination reasons through
`State.info` and metrics:

| Code | Name | Active in Minibatch 1 |
| ---: | --- | --- |
| 0 | `none` | yes |
| 1 | `fall_low_root` | yes |
| 2 | `fall_torso_tip` | yes |
| 3 | `illegal_ground_contact` | defined, inactive |
| 4 | `out_of_bounds` | defined, inactive |
| 5 | `numerical_failure` | yes |
| 6 | `timeout` | yes, from Brax time-limit truncation |

Rules:

- Physical or numerical failure: `terminated=True`, `truncated=False`.
- Time limit: `terminated=False`, `truncated=True`.
- Brax-compatible `done` remains `terminated OR truncated`.
- Timeout is not part of local `_get_done(data)`, so it does not receive the
  fall reward override.
- String names are mapped outside the JIT path by `phase1_termination.py`.

`train.py` patches the auto-reset wrapper output with `terminated`,
`truncated`, `termination_reason`, and `termination/<reason>` metrics. It also
updates `episode_metrics["termination/timeout"]`, because Brax
`EpisodeWrapper` aggregates episode metrics before the outer auto-reset wrapper
sees the time-limit truncation.

`evaluate.py` prints the integer reason as a stable text name plus
`terminated`/`truncated` flags when the fields are available.

## 2. PPO Bootstrap Reference

Installed framework verified locally:

- Brax version: `0.14.2`
- Source: `brax.training.agents.ppo.losses`
- Functions: `compute_ppo_loss`, `compute_gae`

In Brax `compute_ppo_loss`, termination is derived as:

```python
termination = (1 - data.discount) * (1 - truncation)
```

Then `compute_gae` receives separate `truncation` and `termination` arrays.
`compute_gae` masks samples marked as truncation, while non-terminal samples
before the timeout can still bootstrap from the value of the final observed
state. The deterministic test in `tests/test_timeout_bootstrap.py` pins this
behavior numerically:

- true terminal target at the pre-terminal state: `1.9`;
- timeout target at the pre-timeout state: `5.5`;
- the timeout boundary sample itself is masked and keeps value target `5.0`.

This is an implementation detail of the installed Brax version, not a paper
claim.

## 3. Run Manifest

Every new `train.py` run writes `run_manifest.json` before PPO training starts
and updates it after success or failure. The manifest schema version is `1`.

Required recorded fields include:

- git state: `git_commit`, `git_dirty`;
- command/config: `full_cli_command`, `resolved_config`,
  `resolved_config_sha256`, `seed`;
- software/hardware: `platform`, `python_version`, `jax_version`,
  `jax_backend`, `jax_devices`, `gpu_name`, `gpu_total_memory`;
- assets: `xml_path`, `xml_sha256`, `motion_input_paths`,
  `motion_input_sha256`;
- model/env shape: `action_size`, `actor_observation_size`,
  `critic_observation_size`, `nq`, `nv`, `nu`;
- rates and PPO shape: `control_hz`, `physics_hz`, `num_envs`,
  `num_eval_envs`, `batch_size`, `unroll_length`, `discount`, `gae_lambda`;
- resume/status: `checkpoint_parent`, `status`, final status timestamps and
  rewards when available.

Motion hashing is content based. If a BVH text list points to multiple clips,
the manifest stores the list hash and per-clip hashes. If there is no motion
input, motion hash fields are `null`.

## 4. Resume Compatibility

New checkpoints with `run_manifest.json` are checked for:

- `action_size`;
- `actor_observation_size`;
- `critic_observation_size`;
- `nq`;
- `nv`;
- `nu`;
- `xml_sha256`.

Shape mismatches fail resume. XML hash mismatch also fails by default even when
dimensions match. Continuing with a different XML hash requires:

```text
--allow-xml-hash-mismatch
```

Legacy checkpoints without a manifest keep the existing shape fallback through
`ppo_network_config.json` or `config.json`; the run emits a warning that full
compatibility is not verifiable, but valid legacy workflows are not blocked.

## 5. Presets

Added presets:

| Preset | Status | Notes |
| --- | --- | --- |
| `legacy_forward_bvh_v16` | runnable | v16, forward command, BVH debug list, ERFI off, DR off |
| `legacy_standard_bvh_v16` | runnable | v16, standard command, BVH debug list, ERFI off, DR off |
| `legacy_standard_bvh_erfi_dr_v16` | runnable | v16, standard command, BVH debug list, ERFI on, DR on |
| `phase1_infrastructure_v16` | runnable | v16, standard command, reference gait none, ERFI off, DR off |
| `phase1_amp_bootstrap_v16` | placeholder | rejects immediately |
| `phase1_goal_locomotion_v16` | placeholder | rejects immediately |

Placeholder message:

```text
Preset exists, but AMP/goal functionality is not implemented until later minibatches.
```

CLI explicit flags override preset defaults.

## 6. Reward Decomposition

The scalar reward formula is unchanged. The existing terms are now calculated
through `_get_reward_breakdown`, and `_get_reward` returns the same
`final_total`.

Groups:

- `task`: alive, velocity tracking, command progress, stuck penalty;
- `style_reference`: gait, BVH reference gait, BVH reference velocity;
- `stability`: upright, head-up, base height, posture, variable posture,
  height cost;
- `contact`: contact force, foot slip, swing drag, swing clearance deficit;
- `regularization`: action, action rate, trunk posture, variable posture cost,
  overspeed, idle motion, vertical velocity, angular velocity;
- `termination`: terminal override only;
- `total`: exposed as `reward/pre_override_total` and `reward/final_total`.

For each component and group the metrics include the weighted value, raw value,
weighted mean placeholder, standard deviation placeholder, min, max, absolute
weighted contribution, and diagnostic absolute share:

```text
abs(weighted_component) / (sum(abs(all_weighted_components)) + epsilon)
```

The share is only a diagnostic magnitude metric. It is not a signed reward
decomposition. Terminal override is logged separately to avoid double counting.

## 7. Benchmark Interface

`tools/benchmark_training.py` now has two modes:

```text
--mode env_rollout
--mode ppo_train_step
```

`env_rollout` records compile/warmup timing, measured rollout steps, steady
rollout wall time, transitions/s, and GPU memory snapshots before env creation,
after env creation, after compile, after warmup, and after steady-state rollout.
The default measured rollout length is now `100` steps instead of `5`.

`ppo_train_step` launches a small real PPO debug block and records wall time,
transitions/s, PPO updates/s, run directory, and GPU memory before/after the
training block. Sweep arguments include `num_envs`, `unroll_length`,
`batch_size`, `num_minibatches`, and `num_updates_per_batch`.

The benchmark also records relevant JAX allocator environment variables:

- `XLA_PYTHON_CLIENT_PREALLOCATE`;
- `XLA_PYTHON_CLIENT_MEM_FRACTION`;
- `XLA_PYTHON_CLIENT_ALLOCATOR`.

Memory values are `nvidia-smi` device total usage snapshots, not exact process
peak allocation measurements.

## 8. Benchmark Results And Blocker

Minibatch 0 GPU environment-rollout results were added to
`docs/phase1/00_repository_audit.md`. The best short environment-only result was
1024 envs:

```text
1024 envova je najbolji trenutno izmeren broj za kratki environment-only rollout benchmark bez AMP-a i PPO update merenja.
```

Post-change CPU verification passed, including a tiny `ppo_train_step`
benchmark. Post-change GPU acceptance benchmarks could not be executed in the
available Python environments:

- Windows Python: JAX did not see a GPU.
- WSL system Python: `python` command not present.
- WSL `.venv-wsl/bin/python`: hardware warning appeared, but installed `jaxlib`
  was not CUDA-enabled, so JAX fell back to CPU and the benchmark correctly
  refused `--device gpu`.

Therefore Minibatch 1 does not contain a valid post-change GPU regression
measurement. The benchmark code is ready for GPU mode, but acceptance criteria
9 and 10 remain blocked by the active JAX/CUDA installation, not by the project
code.

## 9. Verification Summary

Passed locally:

- `python -m unittest discover -s tests -p 'test_*.py'`
- `python -m py_compile` for changed Python modules and tests
- legacy v16 no-BVH CPU smoke with explicit v16 XML
- legacy forward BVH v16 CPU smoke with explicit v16 XML
- legacy checkpoint metadata compatibility fallback
- `phase1_infrastructure_v16` CPU smoke
- AMP and goal placeholder rejection
- CPU `ppo_train_step` benchmark mode

`pytest` was not available in the active environment, so the tests are stdlib
`unittest` tests.

## 10. Open Risks

- No post-change GPU throughput regression value is available until a
  CUDA-enabled JAX environment is active.
- Brax truncation behavior is pinned to installed version `0.14.2`; upgrading
  Brax should rerun `tests/test_timeout_bootstrap.py`.
- `illegal_ground_contact` and `out_of_bounds` are stable reason codes but are
  intentionally inactive in this minibatch.
- Reward decomposition exposes per-step scalar diagnostics; true distributional
  standard deviation/min/max over an episode depends on aggregation behavior in
  the training logger.
- Legacy checkpoints without manifests cannot verify XML hashes.
