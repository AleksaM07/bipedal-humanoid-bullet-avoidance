# Phase 1 Training Guide

Run from the repository root inside WSL with the CUDA-enabled project environment. Every command is resumable with `--resume-from CHECKPOINT_DIR`.

## Technical Smokes

```bash
python train.py --preset phase1_amp_bootstrap_v16 --device gpu --physics-backend mjx_jax --technical-smoke --profile-training --out artifacts/phase1_results/smoke_amp
python train.py --preset phase1_locomotion_curriculum_v16 --device gpu --physics-backend mjx_jax --technical-smoke --profile-training --out artifacts/phase1_results/smoke_curriculum
python train.py --preset phase1_goal_locomotion_v16 --device gpu --physics-backend mjx_jax --technical-smoke --profile-training --out artifacts/phase1_results/smoke_goal
python train.py --preset phase1_goal_locomotion_v16 --device gpu --num-envs 4 --batch-size 4 --timesteps 40 --num-evals 0 --episode-length 20 --resume-from artifacts/phase1_results/smoke_goal/RUN/checkpoints/CHECKPOINT --out artifacts/phase1_results/smoke_resume
python tools/evaluate_phase1.py --checkpoint artifacts/phase1_results/smoke_goal/RUN/checkpoints/CHECKPOINT --scenario-manifest evaluation/scenarios/phase1_goal_v1.json --seed 7 --metrics-output artifacts/phase1_results/smoke_eval
```

These validate mechanics only and are not gait-quality experiments.

## Using MJX-Warp in WSL

Install the matching official integrated backend in the active WSL environment:

```bash
python -m pip install "mujoco==3.10.0" "mujoco-mjx[warp]==3.10.0"
python tools/audit_mjx_backends.py
```

The audit reports MuJoCo, `mujoco-mjx`, Warp, JAX/jaxlib, CUDA devices and the
official API signatures without creating the simulator. The full inline version
verification command is in
`docs/phase1/05_production_performance_and_warp_audit.md`.

Run correctness checks in this order:

```bash
# 1. Physics-only reset/step; no PPO or AMP training.
python tools/smoke_mjx_warp.py --num-envs 4

# 2. Same seeds/actions through both physics implementations; no training.
python tools/compare_mjx_backends.py --execute --num-envs 4 --steps 5

# 3. One authoritative AMP/discriminator/PPO production update.
python train.py --preset phase1_amp_bootstrap_v16 --device gpu --physics-backend mjx_warp --technical-smoke --profile-training --out artifacts/phase1_results/smoke_amp_warp

# 4. The same technical workload with curriculum state.
python train.py --preset phase1_locomotion_curriculum_v16 --device gpu --physics-backend mjx_warp --technical-smoke --profile-training --out artifacts/phase1_results/smoke_curriculum_warp

# 5. The same technical workload with goal state.
python train.py --preset phase1_goal_locomotion_v16 --device gpu --physics-backend mjx_warp --technical-smoke --profile-training --out artifacts/phase1_results/smoke_goal_warp
```

Expected startup lines name requested and actual physics backends separately
from JAX's CUDA device. Warp runs also log graph mode, total `naconmax`,
per-world `njmax`, their engineering-default/user-override source, package
versions and memory snapshots. `naconmax` defaults to `8 * num_envs`; `njmax`
defaults to 64 per world. Missing packages, mismatched backend, non-finite state,
OOM and capacity pressure remain visible failures; no fallback or automatic
batch-size reduction occurs. `warp_staged` and `warp_staged_ex` graph modes are
available only as explicit follow-up experiments after standard `warp` passes.

## Staged GPU Sequence

1. AMP bootstrap: natural standing/slow forward, 10M transition proposal.
2. Locomotion curriculum: standing through turning/stop, 20M proposal.
3. Goal front: short/long front targets, 30M proposal.
4. Full goal: lateral, behind, independent yaw, connected targets, 50M proposal.

Generate exact commands without launching:

```bash
python tools/run_phase1_experiments.py --config configs/phase1/staged_training_v1.json --stage amp_bootstrap --seed 7 --dry-run
python tools/run_phase1_experiments.py --config configs/phase1/staged_training_v1.json --stage locomotion_curriculum --seed 7 --resume-from CHECKPOINT --dry-run
python tools/run_phase1_experiments.py --config configs/phase1/staged_training_v1.json --stage goal_front --seed 7 --resume-from CHECKPOINT --dry-run
python tools/run_phase1_experiments.py --config configs/phase1/staged_training_v1.json --stage goal_full --seed 7 --resume-from CHECKPOINT --dry-run
```

Review evaluation before each transition. Do not unlock aggressive speed extrapolation when style, slip, fall rate, or tracking degrades.

## Three Seeds And Baselines

Use seeds 7, 17, and 27 for direct BVH, AMP without curriculum, and AMP curriculum/goal. The three main config files under `configs/phase1/` use an equal 50M transition budget. A one-seed result must remain `PRELIMINARY_SINGLE_SEED`.

## RTX 2060 Benchmark

```bash
python tools/benchmark_phase1_training.py --mode goal
python tools/benchmark_phase1_training.py --mode goal --physics-backend mjx_warp
python tools/benchmark_phase1_training.py --mode goal --physics-backend mjx_warp --execute
python tools/benchmark_phase1_training.py --mode goal --physics-backend mjx_jax --execute
```

The default dry run prints 128/256/512/1024 commands. OOM stops the sweep gracefully. Optional allocator experiments may set `XLA_PYTHON_CLIENT_PREALLOCATE=false` or a documented memory fraction for benchmark runs only; normal defaults are not changed.
