# Phase 1 Evaluation Protocol

Use the versioned scenario manifest and deterministic policy inference. The same checkpoint, scenario, and seed must reproduce the same JSON rows.

```bash
python tools/evaluate_phase1.py --checkpoint CHECKPOINT --scenario-manifest evaluation/scenarios/phase1_goal_v1.json --seed 7 --video-output artifacts/phase1_results/videos_seed7 --metrics-output artifacts/phase1_results/eval_seed7 --speed-sweep 0.0,0.4,0.6,0.8,1.0,1.2
```

Repeat with seeds 17 and 27, then aggregate:

```bash
python tools/aggregate_phase1_results.py artifacts/phase1_results/eval_seed7 artifacts/phase1_results/eval_seed17 artifacts/phase1_results/eval_seed27 --output artifacts/phase1_results/aggregate.json
```

Task metrics are goal/category success, connected goals, time, path length/efficiency, final position/yaw error, dwell, falls, and termination reasons. Naturalness evidence combines AMP score with foot slip, action rate, mechanical power, upright, root-height stability, velocity smoothness, and fall rate. AMP score alone is insufficient.

The speed frontier is the highest tested speed that still satisfies declared task, fall, slip, and style criteria. Do not modify actuator limits. Stop extending the sweep when commands are no longer meaningful for the policy or the calibrated expert dataset.

Reports must use `PASS`, `FAIL`, `PENDING`, or `PRELIMINARY`. Missing measurements are unavailable or `PENDING_GPU_EXPERIMENT`, never estimated.
