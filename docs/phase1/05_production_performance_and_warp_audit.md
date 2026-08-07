# Phase 1 production performance and MJX backend audit

## Decision status

MJX-JAX and the official integrated MJX-Warp implementation are first-class,
explicit Phase 1 backends. Neither silently falls back to the other. Existing
presets remain explicit `mjx_jax` baselines until the user's CUDA/WSL correctness
smokes and full-trainer benchmarks provide evidence for a final production
choice. This is a benchmark decision, not a support limitation.

## Using MJX-Warp in WSL

The repository pins matching MuJoCo/MJX 3.10.0 packages. Install the official
Warp extra inside the existing WSL virtual environment; do not install a custom
physics port:

```bash
python -m pip install "mujoco==3.10.0" "mujoco-mjx[warp]==3.10.0"
```

Verify package and API versions without constructing a simulator:

```bash
python - <<'PY'
from importlib import import_module, metadata
import inspect
import jax
import mujoco
from mujoco import mjx

for name in ("mujoco", "mujoco-mjx", "warp-lang", "jax", "jaxlib"):
    try:
        print(f"{name}: {metadata.version(name)}")
    except metadata.PackageNotFoundError:
        print(f"{name}: NOT INSTALLED")
print("JAX backend:", jax.default_backend())
print("JAX devices:", jax.devices())
print("mjx.put_model:", inspect.signature(mjx.put_model))
print("mjx.make_data:", inspect.signature(mjx.make_data))
graph_mode = None
graph_mode_source = None
for module_name in ("mujoco.mjx.warp", "warp._src.jax_experimental.ffi"):
    try:
        module = import_module(module_name)
    except ImportError:
        continue
    graph_mode = getattr(module, "GraphMode", None)
    if graph_mode is not None:
        graph_mode_source = module_name
        break
if graph_mode is None:
    raise RuntimeError("MJX-Warp GraphMode was not found")
print("MJX-Warp GraphMode source:", graph_mode_source)
print("MJX-Warp GraphMode:", list(graph_mode.__members__))
PY
```

Use this order. Commands are opt-in and must be run in CUDA-enabled WSL:

1. Warp physics-only smoke, no training:

```bash
python tools/smoke_mjx_warp.py --num-envs 4
```

2. Short MJX-JAX versus Warp state comparison, no training:

```bash
python tools/compare_mjx_backends.py --execute --num-envs 4 --steps 5
```

3. Authoritative production AMP technical smoke:

```bash
python train.py --preset phase1_amp_bootstrap_v16 --device gpu --physics-backend mjx_warp --technical-smoke --profile-training --out artifacts/phase1_results/smoke_amp_warp
```

4. Curriculum technical smoke:

```bash
python train.py --preset phase1_locomotion_curriculum_v16 --device gpu --physics-backend mjx_warp --technical-smoke --profile-training --out artifacts/phase1_results/smoke_curriculum_warp
```

5. Goal technical smoke:

```bash
python train.py --preset phase1_goal_locomotion_v16 --device gpu --physics-backend mjx_warp --technical-smoke --profile-training --out artifacts/phase1_results/smoke_goal_warp
```

6. Generate the 128/256/512/1024 full-trainer benchmark commands:

```bash
python tools/benchmark_phase1_training.py --mode goal --physics-backend mjx_warp
```

7. Execute that sweep only after all correctness smokes pass:

```bash
python tools/benchmark_phase1_training.py --mode goal --physics-backend mjx_warp --execute
```

Startup must show `physics_backend_requested=mjx_warp`,
`physics_backend_actual=mjx_warp`, `mjx_impl=warp`, package versions, CUDA
device, world count, total `naconmax`, per-world `njmax`, graph mode and memory
snapshots. Missing Warp, version mismatch, backend mismatch and OOM are hard
failures; the code never lowers `num_envs` or switches backend automatically.
Use `--warp-naconmax`, `--warp-njmax`, or opt-in `--warp-graph-mode` only for a
documented follow-up experiment. Standard `warp` graph mode comes first.

## Original stall

The old log can locate the silence only inside the first call to
`production_amp_update`; it cannot distinguish rollout tracing, discriminator
AD, PPO AD, asynchronous execution, or allocator pressure. The implementation
audit found all of these operations behind one log line:

- rollout was a Python loop that dispatched `wrapped_env.step` once per step;
- rollout, AMP update, style reward, and PPO update had no persistent compiled
  production kernels;
- `jax.value_and_grad` for PPO was rebuilt at host level for every epoch;
- the only explicit synchronization was after the entire PPO update;
- no heartbeat existed while compilation or execution was in progress.

This is sufficient to identify a structural performance defect, but the exact
share of the old one-hour run cannot be reconstructed after the process was
stopped. The new profiler is required for that measurement.

## Production fix

`amp/production.py` now uses stable, separately lowered and compiled kernels:

1. MJX rollout using `jax.lax.scan`;
2. policy-window selection;
3. expert sampling with the motion arrays passed as dynamic device arguments;
4. replay insertion and normalization;
5. fixed-shape replay sampling;
6. discriminator update;
7. style reward and frozen PPO reward;
8. observation-normalizer update;
9. one reusable PPO update kernel.

The motion dataset is not captured as an XLA constant. Replay fill level,
curriculum level, goal values, motion sample, and update index are runtime array
values and do not change kernel shapes. The converted environment/model is a
closure of the rollout kernel, as required by the current environment API, but
the rollout loop is represented by `lax.scan` rather than static Python
unrolling.

Every kernel is cached by a shape/dtype signature. A second signature for the
same kernel increments `unexpected_recompile_count`. `--log-jax-compiles` adds
JAX's verbose compiler log only when explicitly requested.

## Timing and artifacts

All production runs log hardware/software/backend metadata, start/end times,
durations, update index, transition count, and a heartbeat every 30 seconds.
`--profile-training` adds synchronization at major stage boundaries. Normal
training does not synchronize every small operation.

Profiles are written to:

```text
artifacts/profiling/phase1_amp_<timestamp>.json
artifacts/profiling/phase1_amp_<timestamp>.md
```

The JSON includes compile counts and times, first/steady update times, GPU
memory snapshots, allocator variables, parameter deltas, style statistics,
replay growth, and non-finite counts.

## True technical smoke

The corrected smoke performs exactly one real production update:

```bash
python train.py \
  --preset phase1_amp_bootstrap_v16 \
  --device gpu \
  --physics-backend mjx_jax \
  --technical-smoke \
  --profile-training \
  --out artifacts/phase1_results/smoke_amp_profile
```

The flag fixes workload values to 4 environments, rollout length 2, one
minibatch/update, batch size 4, 8 requested transitions, no evaluation, no
periodic/final checkpoint, one discriminator update, and a 64-window replay.
Reward definitions, observations, XML, AMP features, goal logic, and curriculum
logic are unchanged.

## Working live smoke comparison

Both paths use the same Brax PPO networks/loss, AMP discriminator/loss,
normalizer, replay implementation, feature extraction, and frozen style reward
ordering. Production additionally has vectorized auto-reset state, 98/525
actor/critic observations, 512/256/128 networks, observation statistics, full
checkpoint state, and multiple PPO epochs.

The old live smoke used one environment, rollout length 4, 64/64 networks, and
one PPO update. It also used host loops, but its graph and workload were much
smaller. Its success proved functional AMP integration, not production-scale
compile behavior. The refactored production path reuses JIT-compatible helpers
from `amp/trainer.py` instead of maintaining a separate discriminator update.

## Current physics backend

The authoritative conversion path is:

```text
train.py:make_environment
  -> BiomechanicsJoystickEnv.__init__
  -> mjx.put_model(mj_model, impl=config.impl)
```

Data creation is:

```text
BiomechanicsJoystickEnv.reset
  -> mjx.make_data(host_mj_model, impl=config.impl, capacities...)
```

Warp data creation intentionally receives the host `mujoco.MjModel`, as required
by the official API. Startup checks
the converted `mjx.Model.impl` and `_impl` type. JAX reporting a CUDA device is
not used as backend evidence.

`--physics-backend mjx_jax` maps to `impl="jax"` and remains the default.
`--physics-backend mjx_warp` maps to `impl="warp"`. Conversion/API errors or an
actual-backend mismatch terminate the run without fallback. Run manifests and
checkpoint metadata record requested and actual backends.

## Dependency and API audit

`pyproject.toml` and `uv.lock` now select matching `mujoco==3.10.0` and
`mujoco-mjx[warp]==3.10.0`; the lock resolves `warp-lang==1.14.0`. A separate
`mujoco-warp` distribution is not required by this architecture: the supported
entry point is `mujoco.mjx.warp` through `mujoco-mjx[warp]`. Actual WSL package
availability remains `NOT_MEASURED` until this lightweight command is run:

```bash
python tools/audit_mjx_backends.py
```

The opt-in conversion check is:

```bash
python tools/audit_mjx_backends.py --execute-conversion
```

## Warp compatibility and autodiff

The v16 shape is `nq=40`, `nv=39`, `nu=18`, 17 bodies, 17 geoms, and 80 sites.
The code path is compatible at the API level with official integrated
MJX-Warp, including Brax `State`, `vmap`, `jit`, qpos/qvel AMP features,
checkpoint serialization, goal state, and curriculum state. Runtime conversion,
reset, step, contacts, and numerical behavior are still `NOT_MEASURED` in WSL.

`PHYSICS_AUTODIFF_USED=false`. The rollout produces a `Transition`; PPO
`value_and_grad` receives that frozen transition and differentiates only
`PPONetworkParams`. The discriminator gradient differentiates only discriminator
parameters. No gradient is taken through `wrapped_env.step`.

Official semantics are explicit: `naconmax` is total contact capacity across
all batched worlds, while `njmax` is constraint capacity per world. The v16
default is `naconmax = 8 * num_envs` and `njmax = 64`. Both are
`ENGINEERING_DEFAULT`, based on a flat two-foot humanoid and the official
Playground humanoid allocation pattern; they are not paper-derived or
`MODEL_CALIBRATED`. Every run logs the resolved values and source. Standard
`GraphMode.WARP` is used by default; `WARP_STAGED` and `WARP_STAGED_EX` are
opt-in. Some 3.10.0 installs expose the enum through Warp's JAX FFI module
rather than `mujoco.mjx.warp`, and the backend resolver accepts both locations.
Capture/recapture counts not exposed by the public API remain reported as
unavailable.

Warp's unified `Data.where` handles batched reset selection. Contact reward
logic remains unchanged and reads Warp's implementation contact arrays with
`contact__worldid`, because the total contact buffer spans all worlds. All other
reward, termination, AMP feature, curriculum, goal, XML and action-space logic
is shared.

## Physics autodiff data flow

`PHYSICS_AUTODIFF_USED=false` remains true after the backend integration:

```text
policy params -> action -> non-differentiated MJX rollout -> transitions/rewards
              -> PPO objective -> gradient with respect to policy/value params

discriminator params -> AMP logits -> discriminator loss
                     -> gradient with respect to discriminator params
```

The rollout is complete before the transition is passed to the PPO gradient
kernel. Discriminator gradients are likewise limited to discriminator
parameters. No `value_and_grad` encloses `mjx.step`.

## Existing physics-only result

The existing WSL RTX 2060 MJX-JAX benchmark is valid only for physics rollout:

| Environments | Steady physics steps/s |
|---:|---:|
| 128 | 1,383.8 |
| 256 | 2,969.3 |
| 512 | 5,322.5 |
| 1024 | 7,378.7 |
| 2048 | 7,185.3 |

The measured physics-only optimum is 1024. This does not establish the best
full AMP/PPO environment count and says nothing about MJX-Warp speed.

## Opt-in benchmarks

Physics-only, one backend at a time:

```bash
python tools/benchmark_training.py \
  --device gpu \
  --physics-backend mjx_jax \
  --num-envs 128,256,512,1024 \
  --warmup-steps 1 \
  --rollout-steps 5
```

Full Phase 1 trainer dry run, then explicit execution after correctness smokes:

```bash
python tools/benchmark_phase1_training.py \
  --mode amp \
  --physics-backend mjx_warp

python tools/benchmark_phase1_training.py \
  --mode amp \
  --physics-backend mjx_warp \
  --execute
```

The full benchmark runs two updates, reports first versus steady state, and
stops a backend sweep gracefully after OOM. Numerical comparison is separately
opted in:

```bash
python tools/compare_mjx_backends.py --execute --steps 5
```

It checks qpos, qvel, reward, done, termination reason, contacts where exposed,
goal/curriculum state, finite values, and AMP feature validity. It does not
require bitwise identity.

## Recommendation

Both backends are supported. Keep existing experiments on their explicitly
recorded backend, run Warp correctness smokes first, and select the backend for
new long runs only from the user's WSL full-trainer measurements. For the old
MJX-JAX physics-only result, 1024 environments was the measured optimum; that
does not predict Warp or full AMP/PPO throughput. Do not use four environments
to choose a production backend.

The repeated 4.50/4.05 GiB allocation messages are consistent with allocator
pressure/preallocation, but the old process continued afterward, so they do not
by themselves prove the one-hour stall. Profiles record allocator variables and
`nvidia-smi` snapshots; defaults are intentionally unchanged.
