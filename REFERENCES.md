# Phase 1 References

This file is the human-readable index for references used during Phase 1.
Formula-level or value-level use must be recorded in `references/registry.yaml`
with one of these types:

- `PAPER_DERIVED`
- `REFERENCE_CODE_DERIVED`
- `MODEL_CALIBRATED`
- `EXPERIMENTALLY_SELECTED`
- `ENGINEERING_DEFAULT`

Do not add paper section or equation numbers until they have been verified in
the original source.

## Verified Starting Sources

- AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control,
  Peng et al., 2021. Project page: https://xbpeng.github.io/projects/AMP/
- DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based
  Character Skills, Peng et al., 2018. Project page:
  https://xbpeng.github.io/projects/DeepMimic/index.html
- ASE: Large-Scale Reusable Adversarial Skill Embeddings for Physically
  Simulated Characters, Peng et al., 2022. Project page:
  https://research.nvidia.com/labs/toronto-ai/ASE/
- Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement
  Learning, Rudin et al., 2022. PMLR page:
  https://proceedings.mlr.press/v164/rudin22a.html

## Local Project Sources

- `rl-locomotion-comparison(1).csv` was requested as an initial index. The local
  checkout contains `rl-locomotion-comparison.csv` and
  `rl-locomotion-comparison.xlsx`; these are not a substitute for original
  source verification.
- Local PDFs exist under `master_rad/` for AMP, ASE, DeepMimic, and massively
  parallel DRL, but Minibatch 0 did not use them to derive new formulas.

## Framework Implementation Sources

- Brax PPO termination/truncation behavior was verified from the installed
  package, Brax `0.14.2`, module `brax.training.agents.ppo.losses`, functions
  `compute_ppo_loss` and `compute_gae`. This is used only for Minibatch 1
  bootstrap and timeout semantics tests; it is an implementation reference, not
  a paper-derived formula.

## Engineering Decisions Added In Minibatch 1

- Stable integer termination taxonomy is defined in `phase1_termination.py`.
- Run manifests and resume compatibility gates are implemented in
  `phase1_manifest.py`.
- Phase 1 and legacy-v16 presets are implemented in `phase1_presets.py`.
- Reward decomposition metrics in `biomechanics_env.py` preserve the existing
  scalar reward formula and add diagnostics only.

## Engineering Decisions Added In Minibatch 2

- Motion dataset build/inspect pipeline is implemented under `motion/` and
  `tools/build_motion_dataset.py`.
- The initial dataset manifest is `configs/motion/cmu_walk_phase1_v1.yaml`.
- The explicit CMU-to-v16 skeleton mapping is
  `configs/motion/cmu_to_biomechanics_v1.yaml`.
- The Phase 1 feature config is `configs/motion/amp_features_phase1_v1.yaml`.
- Axis signs/scales/offsets for the six enabled legacy-compatible mappings are
  treated as `MODEL_CALIBRATED`.
- `uniform_by_clip` sampling is treated as `EXPERIMENTALLY_SELECTED` for the
  first AMP dataset so longer clips do not dominate by accident.
- 120 Hz to 50 Hz resampling uses linear interpolation with angle unwrapping for
  scalar angles; this is an engineering implementation choice, not a paper
  equation.

## Engineering Decisions Added In Minibatch 2.5 + 3

- BVH root translation scale is calibrated to inches with `fixed_scale: 0.0254`
  after comparing raw meters, centimeters, inches, and skeleton-ratio options.
- `configs/motion/amp_features_phase1_v2.yaml` is the selected minimal AMP
  feature layout.
- `configs/motion/cmu_walk_amp_initial_v1.yaml` selects the first four AMP
  clips.
- `tools/render_motion_dataset.py` generates kinematic previews; previews are
  not dynamic feasibility proof.
- Minimal AMP components live under `amp/`. The discriminator/loss/reward
  implementation is a technical bootstrap with registered engineering defaults,
  not a claimed exact paper-equation reproduction.

## Engineering Decisions Added In Minibatch 4 + 5

- `amp/live_ppo.py` integrates live policy AMP windows from real env rollout
  states into a project-owned technical Brax PPO loss/update loop.
- `curriculum.py` defines JAX-array per-env curriculum state and configurable
  promotion/demotion thresholds.
- `goal_locomotion.py` defines the local-frame goal observation, goal state
  machine, connected-target behavior, reward groups, and joystick adapter.
- `evaluation/scenarios/phase1_goal_v1.json` is the first technical evaluation
  scenario manifest.
- Curriculum thresholds, speed ranges, and goal success thresholds are
  `EXPERIMENTALLY_SELECTED`.

## Final Production Integration And Minibatch 6

- `amp/production.py` is the authoritative AMP/PPO path for all AMP-labelled
  presets; stored PPO rewards are frozen after the discriminator update.
- `BiomechanicsJoystickEnv` owns per-environment curriculum and goal state,
  actor/critic observation extensions, goal reward, and connected resampling.
- Goal thresholds and curriculum promotion weights remain
  `EXPERIMENTALLY_SELECTED`; dwell time is a fixed project requirement.
- Initial speed bands are `MODEL_CALIBRATED` against the current CMU subset.
  Bands above 1.0 m/s are experimental extrapolation and are not evidence of
  natural motion until measured.
- Evaluation, aggregation, and environment-count benchmark tools report missing
  measurements rather than fabricating Phase 1 research results.
