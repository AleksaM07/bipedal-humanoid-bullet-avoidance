# Recording Gait Videos

Use `scripts/record_gait_dataset.py` to export MuJoCo policy rollouts as MP4
clips plus a CSV manifest for computer-vision training.

## Recommended Dataset

This command records:

- 7 best policies from `analysis_outputs/policy_metrics.csv`
- 4 walking scenarios: `forward_slow`, `forward`, `turn`, `diagonal`
- 2 seeds: `7`, `19`
- 2 cameras: `side`, `front_oblique`

That gives `7 * 4 * 2 * 2 = 112` videos.

```powershell
.\.venv\Scripts\python.exe scripts\record_gait_dataset.py --device gpu
```

If JAX cannot see the GPU, use CPU. The first checkpoint compile is slow on CPU.

```powershell
.\.venv\Scripts\python.exe scripts\record_gait_dataset.py --device cpu
```

Outputs are written to:

```text
videos/gait_dataset/
+-- planned_manifest.csv
+-- manifest.csv
+-- <policy_id>/<scenario>/*.mp4
```

## WSL

In WSL, use a Linux Python environment. Do not use the Windows
`.venv\Scripts\python.exe`.

```bash
cd "/mnt/c/Users/aleks/Desktop/Aleksie kerefeke/master/RS projekat - RL politika ucenja joystick/mujoco-bipedal-joystick-walker"
```

Install `ffmpeg` if it is missing:

```bash
sudo apt update
sudo apt install -y ffmpeg
```

If `uv` is available in WSL:

```bash
export UV_PROJECT_ENVIRONMENT=.venv-wsl
uv sync
uv run python scripts/record_gait_dataset.py --dry-run
uv run python scripts/record_gait_dataset.py --device gpu
```

If `uv` is not available, create a WSL venv and install the dependencies from
`pyproject.toml`:

```bash
python3 -m venv .venv-wsl
source .venv-wsl/bin/activate
python -m pip install --upgrade pip
python -m pip install brax jax loguru ipykernel matplotlib ml-collections mujoco nbconvert numpy pandas playground
python scripts/record_gait_dataset.py --dry-run
python scripts/record_gait_dataset.py --device gpu
```

The script automatically maps saved Windows checkpoint paths from
`analysis_outputs/selected_checkpoints.csv` to the current WSL checkout path.

## Dry Run

Check the planned clips without loading policies or rendering videos:

```powershell
.\.venv\Scripts\python.exe scripts\record_gait_dataset.py --dry-run
```

## Smaller Test

Record one short clip:

```powershell
.\.venv\Scripts\python.exe scripts\record_gait_dataset.py `
  --policy-ids P08_v16_standard_bvh `
  --scenarios forward `
  --seeds 7 `
  --cameras side `
  --duration-seconds 2 `
  --width 320 `
  --height 240 `
  --device cpu `
  --overwrite `
  --output-dir videos\gait_dataset_test
```

## Useful Variants

Only side-view clips:

```powershell
.\.venv\Scripts\python.exe scripts\record_gait_dataset.py --cameras side --device gpu
```

Record exactly selected policies:

```powershell
.\.venv\Scripts\python.exe scripts\record_gait_dataset.py `
  --policy-ids P08_v16_standard_bvh,P09_berkeley_flat,P05_v16_standard_bvh `
  --device gpu
```

Make longer clips:

```powershell
.\.venv\Scripts\python.exe scripts\record_gait_dataset.py `
  --duration-seconds 8 `
  --warmup-seconds 1 `
  --fps 30 `
  --device gpu
```

## Manifest Labels

`manifest.csv` includes a practical `gait_quality_label` column:

- `good`
- `moderate`
- `poor`
- `unknown`

The label is derived from existing rollout metrics such as survival, tracking
RMSE, torso uprightness, and composite score. Use it as a starting point for
filtering or weak supervision, then manually inspect important clips before
treating labels as training ground truth.
