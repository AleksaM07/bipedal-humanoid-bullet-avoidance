"""Record policy gait videos for computer-vision gait grading datasets.

The script builds a small, repeatable grid:

    policies x scenarios x seeds x cameras

It reuses the checkpoint selection and environment-loading logic from
``walking_analysis.py`` and writes both MP4 files and a manifest CSV.
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jax
import mujoco
import numpy as np
import pandas as pd
from mujoco import mjx

import walking_analysis
from walking_analysis import LoadedPolicy, Scenario


DEFAULT_SELECTED_CHECKPOINTS = PROJECT_ROOT / "analysis_outputs" / "selected_checkpoints.csv"
DEFAULT_POLICY_METRICS = PROJECT_ROOT / "analysis_outputs" / "policy_metrics.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "videos" / "gait_dataset"
SAFE_NAME_PATTERN = re.compile(r"[^a-zA-Z0-9_.-]+")
PROJECT_ROOT_NAME = PROJECT_ROOT.name


@dataclass(frozen=True)
class CameraSpec:
    """A repeatable free camera setup for rendered dataset clips."""

    name: str
    azimuth: float
    elevation: float
    distance: float
    lookat_z_offset: float = 0.15


@dataclass(frozen=True)
class ClipStats:
    """Basic rollout facts saved next to every generated video."""

    frames: int
    simulated_seconds: float
    resets: int
    ended_done: bool
    mean_reward: float


class FfmpegVideoWriter:
    """Stream RGB frames into ffmpeg without keeping the whole clip in memory."""

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: int,
        crf: float,
        overwrite: bool,
    ) -> None:
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.crf = crf
        self.overwrite = overwrite
        self.process: subprocess.Popen | None = None

    def __enter__(self) -> "FfmpegVideoWriter":
        ffmpeg_path = shutil.which("ffmpeg")
        if ffmpeg_path is None:
            raise FileNotFoundError(
                "ffmpeg nije nadjen u PATH-u. Instaliraj ffmpeg ili dodaj "
                "C:\\tools\\ffmpeg\\bin u PATH."
            )

        command = [
            ffmpeg_path,
            "-loglevel",
            "error",
            "-y" if self.overwrite else "-n",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{self.width}x{self.height}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            str(self.path),
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return self

    def add_image(self, image: np.ndarray) -> None:
        """Write one RGB frame."""
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("Video writer nije otvoren.")
        if image.shape != (self.height, self.width, 3):
            raise ValueError(
                f"Neocekivan frame shape: {image.shape}; "
                f"ocekivano {(self.height, self.width, 3)}"
            )
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        self.process.stdin.write(np.ascontiguousarray(image).tobytes())

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self.process is None:
            return
        if self.process.stdin is not None:
            self.process.stdin.close()
        stderr = self.process.stderr.read() if self.process.stderr is not None else b""
        return_code = self.process.wait()
        if return_code != 0 and exc_type is None:
            error_text = stderr.decode("utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"ffmpeg nije uspeo za {self.path}:\n{error_text}")


CAMERAS: dict[str, CameraSpec] = {
    "side": CameraSpec(
        name="side",
        azimuth=90.0,
        elevation=-12.0,
        distance=5.0,
    ),
    "front_oblique": CameraSpec(
        name="front_oblique",
        azimuth=160.0,
        elevation=-18.0,
        distance=5.5,
    ),
    "rear_oblique": CameraSpec(
        name="rear_oblique",
        azimuth=25.0,
        elevation=-18.0,
        distance=5.5,
    ),
}


DEFAULT_SCENARIO_NAMES = ("forward_slow", "forward", "turn", "diagonal")
DEFAULT_SEEDS = (7, 19)
DEFAULT_CAMERA_NAMES = ("side", "front_oblique")


def parse_csv_values(raw_value: str | None) -> tuple[str, ...] | None:
    """Parse comma-separated CLI values while preserving user order."""
    if raw_value is None:
        return None
    values = tuple(value.strip() for value in raw_value.split(",") if value.strip())
    return values or None


def parse_seed_values(raw_value: str) -> tuple[int, ...]:
    """Parse comma-separated seeds."""
    return tuple(int(value) for value in parse_csv_values(raw_value) or ())


def safe_name(value: str) -> str:
    """Return a filesystem-friendly identifier."""
    return SAFE_NAME_PATTERN.sub("_", value.strip()).strip("._") or "unnamed"


def resolve_workspace_path(raw_path: str | Path) -> str:
    """Map saved Windows checkout paths to this checkout on WSL/Linux."""
    raw_text = str(raw_path)

    windows_parts = PureWindowsPath(raw_text).parts
    lowered_parts = [part.lower() for part in windows_parts]
    root_name = PROJECT_ROOT_NAME.lower()
    if root_name in lowered_parts:
        root_index = lowered_parts.index(root_name)
        relative_parts = windows_parts[root_index + 1 :]
        return str(PROJECT_ROOT.joinpath(*relative_parts))

    normalized = raw_text.replace("\\", "/")
    marker = f"/{PROJECT_ROOT_NAME}/"
    marker_index = normalized.lower().rfind(marker.lower())
    if marker_index >= 0:
        relative_path = normalized[marker_index + len(marker) :]
        return str(PROJECT_ROOT / relative_path)

    direct_path = Path(raw_text).expanduser()
    try:
        if direct_path.exists():
            return str(direct_path)
    except OSError:
        pass

    return raw_text


def choose_device(name: str, allow_cpu: bool):
    """Select a JAX device and fail loudly on accidental GPU fallback."""
    if name == "cpu":
        return jax.devices("cpu")[0]

    try:
        gpus = jax.devices("gpu")
    except RuntimeError:
        gpus = []
    if gpus:
        return gpus[0]
    if allow_cpu:
        return jax.devices("cpu")[0]
    raise RuntimeError("JAX ne vidi GPU. Dodaj --device cpu ili --allow-cpu.")


def load_selected_checkpoints(path: Path) -> pd.DataFrame:
    """Read selected checkpoint metadata."""
    if not path.exists():
        raise FileNotFoundError(f"Nema selected checkpoint CSV-a: {path}")
    selected = pd.read_csv(path)
    required_columns = {
        "policy_id",
        "run_name",
        "policy_type",
        "checkpoint_step",
        "checkpoint_path",
    }
    missing_columns = required_columns - set(selected.columns)
    if missing_columns:
        raise ValueError(
            f"Checkpoint CSV nema potrebne kolone: {sorted(missing_columns)}"
        )
    selected = selected.copy()
    selected["checkpoint_path"] = selected["checkpoint_path"].map(
        resolve_workspace_path
    )
    return selected


def policy_rank_order(policy_metrics_path: Path) -> list[str]:
    """Return policy ids ranked by in-distribution composite score."""
    if not policy_metrics_path.exists():
        return []

    metrics = pd.read_csv(policy_metrics_path)
    if not {"policy_id", "scenario", "composite_score"}.issubset(metrics.columns):
        return []

    in_distribution = metrics.loc[metrics["scenario"] == "IN_DISTRIBUTION"].copy()
    if in_distribution.empty:
        return []

    in_distribution = in_distribution.sort_values(
        "composite_score",
        ascending=False,
    )
    return list(in_distribution["policy_id"])


def select_policy_rows(
    selected: pd.DataFrame,
    policy_ids: tuple[str, ...] | None,
    max_policies: int | None,
    policy_metrics_path: Path,
) -> pd.DataFrame:
    """Select policies by explicit ids or by available ranking metadata."""
    if policy_ids is not None:
        requested = list(policy_ids)
        missing = set(requested) - set(selected["policy_id"])
        if missing:
            raise ValueError(f"Nepoznati policy_id: {sorted(missing)}")
        order = {policy_id: index for index, policy_id in enumerate(requested)}
        rows = selected.loc[selected["policy_id"].isin(requested)].copy()
        rows["_order"] = rows["policy_id"].map(order)
        return rows.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    ranked_ids = policy_rank_order(policy_metrics_path)
    if ranked_ids:
        order = {policy_id: index for index, policy_id in enumerate(ranked_ids)}
        rows = selected.loc[selected["policy_id"].isin(order)].copy()
        rows["_order"] = rows["policy_id"].map(order)
        rows = rows.sort_values("_order").drop(columns="_order")
    else:
        rows = selected.sort_values("policy_id")

    if max_policies is not None:
        rows = rows.head(max_policies)
    return rows.reset_index(drop=True)


def select_scenarios(scenario_names: tuple[str, ...]) -> tuple[Scenario, ...]:
    """Select scenarios from walking_analysis by name."""
    scenarios_by_name = {
        scenario.name: scenario for scenario in walking_analysis.DEFAULT_SCENARIOS
    }
    missing = set(scenario_names) - set(scenarios_by_name)
    if missing:
        available = sorted(scenarios_by_name)
        raise ValueError(
            f"Nepoznati scenario: {sorted(missing)}. Dostupno: {available}"
        )
    return tuple(scenarios_by_name[name] for name in scenario_names)


def select_cameras(camera_names: tuple[str, ...]) -> tuple[CameraSpec, ...]:
    """Select camera specs by name."""
    missing = set(camera_names) - set(CAMERAS)
    if missing:
        raise ValueError(
            f"Nepoznata kamera: {sorted(missing)}. Dostupno: {sorted(CAMERAS)}"
        )
    return tuple(CAMERAS[name] for name in camera_names)


def load_metric_lookup(policy_metrics_path: Path) -> dict[tuple[str, str], dict]:
    """Load per-policy/per-scenario metrics for labels and manifest columns."""
    if not policy_metrics_path.exists():
        return {}

    metrics = pd.read_csv(policy_metrics_path)
    required_columns = {"policy_id", "scenario"}
    if not required_columns.issubset(metrics.columns):
        return {}

    lookup: dict[tuple[str, str], dict] = {}
    for row in metrics.to_dict("records"):
        key = (str(row["policy_id"]), str(row["scenario"]))
        lookup[key] = row
    return lookup


def metrics_for_clip(
    metric_lookup: dict[tuple[str, str], dict],
    policy_id: str,
    scenario_name: str,
) -> dict:
    """Return scenario metrics with an in-distribution fallback."""
    return (
        metric_lookup.get((policy_id, scenario_name))
        or metric_lookup.get((policy_id, "IN_DISTRIBUTION"))
        or {}
    )


def gait_quality_label(metrics: dict) -> str:
    """Create a practical coarse label from objective rollout metrics."""
    survival = float(metrics.get("mean_first_fall_survival_fraction", math.nan))
    tracking_rmse = float(metrics.get("tracking_rmse", math.nan))
    torso_up = float(metrics.get("mean_torso_up", math.nan))

    if (
        not math.isnan(survival)
        and not math.isnan(tracking_rmse)
        and not math.isnan(torso_up)
    ):
        if survival >= 0.95 and tracking_rmse <= 0.25 and torso_up >= 0.90:
            return "good"
        if survival < 0.80 or tracking_rmse > 0.45 or torso_up < 0.75:
            return "poor"
        return "moderate"

    composite = float(metrics.get("composite_score", math.nan))
    if math.isnan(composite):
        return "unknown"
    if composite >= 0.60:
        return "good"
    if composite >= 0.35:
        return "moderate"
    return "poor"


def copy_mjx_state_to_mujoco_data(model: mujoco.MjModel, data: mujoco.MjData, state) -> None:
    """Copy the latest MJX state into MuJoCo data for rendering."""
    latest_data = mjx.get_data(model, state.data)
    data.qpos[:] = latest_data.qpos
    data.qvel[:] = latest_data.qvel
    mujoco.mj_forward(model, data)


def make_camera(data: mujoco.MjData, spec: CameraSpec) -> mujoco.MjvCamera:
    """Build a tracking free camera for the current root position."""
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.azimuth = spec.azimuth
    camera.elevation = spec.elevation
    camera.distance = spec.distance
    camera.lookat[:] = data.qpos[:3]
    camera.lookat[2] += spec.lookat_z_offset
    return camera


def render_frame(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    camera: CameraSpec,
) -> np.ndarray:
    """Render one RGB frame."""
    renderer.update_scene(data, camera=make_camera(data, camera))
    return renderer.render()


def step_policy(
    loaded: LoadedPolicy,
    state,
    rng,
    command: np.ndarray,
):
    """Advance one policy/environment step."""
    rng, action_key = jax.random.split(rng)
    state, action = loaded.step_fn(
        loaded.env,
        loaded.policy,
        state,
        action_key,
        command,
    )
    jax.block_until_ready(action)
    return state, rng


def record_clip(
    loaded: LoadedPolicy,
    scenario: Scenario,
    seed: int,
    camera: CameraSpec,
    output_path: Path,
    renderer: mujoco.Renderer,
    width: int,
    height: int,
    duration_seconds: float,
    warmup_seconds: float,
    fps: int,
    crf: float,
    reset_on_done: bool,
) -> ClipStats:
    """Record one policy/scenario/seed/camera clip."""
    model = loaded.env.mj_model
    data = mujoco.MjData(model)
    command = scenario.command.copy()

    if loaded.policy_type == "biomechanics":
        import evaluate as policy_eval
    else:
        import barkley_legacy_walking as policy_eval

    policy_eval.clip_command(command)
    rng = jax.random.PRNGKey(seed)
    state = loaded.reset_fn(loaded.env, rng, command)

    dt = float(loaded.env.dt)
    end_time = warmup_seconds + duration_seconds
    frame_interval = 1.0 / fps
    next_frame_time = warmup_seconds + frame_interval
    resets = 0
    rewards: list[float] = []
    ended_done = False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with FfmpegVideoWriter(
        output_path,
        width=width,
        height=height,
        fps=fps,
        crf=crf,
        overwrite=True,
    ) as writer:
        step = 0
        frames = 0
        while step * dt < end_time:
            rng, reset_key = jax.random.split(rng)
            state, rng = step_policy(loaded, state, rng, command)

            reward = float(np.asarray(state.reward))
            done = bool(np.asarray(state.done))
            rewards.append(reward)
            ended_done = done

            current_time = (step + 1) * dt
            if current_time + 1e-9 >= next_frame_time:
                copy_mjx_state_to_mujoco_data(model, data, state)
                writer.add_image(render_frame(renderer, data, camera))
                frames += 1
                next_frame_time += frame_interval

            if done and reset_on_done:
                state = loaded.reset_fn(loaded.env, reset_key, command)
                resets += 1

            step += 1

    return ClipStats(
        frames=frames,
        simulated_seconds=duration_seconds,
        resets=resets,
        ended_done=ended_done,
        mean_reward=float(np.mean(rewards)) if rewards else math.nan,
    )


def planned_clip_rows(
    policies: pd.DataFrame,
    scenarios: Iterable[Scenario],
    seeds: Iterable[int],
    cameras: Iterable[CameraSpec],
    output_dir: Path,
    metric_lookup: dict[tuple[str, str], dict],
) -> list[dict]:
    """Build manifest rows before or during recording."""
    rows: list[dict] = []
    for policy in policies.to_dict("records"):
        for scenario in scenarios:
            metrics = metrics_for_clip(
                metric_lookup,
                str(policy["policy_id"]),
                scenario.name,
            )
            for seed in seeds:
                for camera in cameras:
                    filename = (
                        f"{safe_name(str(policy['policy_id']))}"
                        f"__{safe_name(scenario.name)}"
                        f"__seed{seed}"
                        f"__{safe_name(camera.name)}.mp4"
                    )
                    video_path = (
                        output_dir
                        / safe_name(str(policy["policy_id"]))
                        / safe_name(scenario.name)
                        / filename
                    )
                    rows.append(
                        {
                            "video_path": str(video_path),
                            "policy_id": policy["policy_id"],
                            "run_name": policy["run_name"],
                            "policy_type": policy["policy_type"],
                            "checkpoint_step": int(policy["checkpoint_step"]),
                            "checkpoint_path": policy["checkpoint_path"],
                            "scenario": scenario.name,
                            "command_x": scenario.command_x,
                            "command_y": scenario.command_y,
                            "command_yaw": scenario.command_yaw,
                            "seed": seed,
                            "camera": camera.name,
                            "gait_quality_label": gait_quality_label(metrics),
                            "composite_score": metrics.get("composite_score"),
                            "tracking_rmse": metrics.get("tracking_rmse"),
                            "mean_torso_up": metrics.get("mean_torso_up"),
                            "mean_foot_slip_speed": metrics.get(
                                "mean_foot_slip_speed"
                            ),
                            "mean_first_fall_survival_fraction": metrics.get(
                                "mean_first_fall_survival_fraction"
                            ),
                        }
                    )
    return rows


def write_manifest(rows: list[dict], output_dir: Path, name: str = "manifest.csv") -> Path:
    """Write the dataset manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / name
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return manifest_path


def positive_float(value: str) -> float:
    """Argparse validator for positive float values."""
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Vrednost mora biti pozitivna.")
    return parsed


def positive_int(value: str) -> int:
    """Argparse validator for positive integer values."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Vrednost mora biti pozitivna.")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(
        description="Batch record gait videos from selected RL policy checkpoints."
    )
    parser.add_argument(
        "--selected-checkpoints",
        type=Path,
        default=DEFAULT_SELECTED_CHECKPOINTS,
    )
    parser.add_argument(
        "--policy-metrics",
        type=Path,
        default=DEFAULT_POLICY_METRICS,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--policy-ids",
        type=parse_csv_values,
        default=None,
        help="Comma-separated policy ids. Overrides --max-policies.",
    )
    parser.add_argument(
        "--max-policies",
        type=positive_int,
        default=7,
        help="Default 7 gives 112 clips with 4 scenarios, 2 seeds, 2 cameras.",
    )
    parser.add_argument(
        "--scenarios",
        type=parse_csv_values,
        default=",".join(DEFAULT_SCENARIO_NAMES),
    )
    parser.add_argument("--seeds", type=parse_seed_values, default="7,19")
    parser.add_argument(
        "--cameras",
        type=parse_csv_values,
        default=",".join(DEFAULT_CAMERA_NAMES),
    )
    parser.add_argument("--duration-seconds", type=positive_float, default=5.0)
    parser.add_argument("--warmup-seconds", type=float, default=1.0)
    parser.add_argument("--fps", type=positive_int, default=30)
    parser.add_argument("--width", type=positive_int, default=640)
    parser.add_argument("--height", type=positive_int, default=480)
    parser.add_argument(
        "--crf",
        type=float,
        default=20.0,
        help="H.264 quality. Lower is larger/better; 18-23 is a good range.",
    )
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU fallback if no GPU is visible.",
    )
    parser.add_argument(
        "--reset-on-done",
        action="store_true",
        help="Reset inside a clip after a fall. Off by default to avoid jumps.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-record existing MP4 files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only write planned_manifest.csv and print the planned count.",
    )
    return parser


def validate_render_size(width: int, height: int) -> None:
    """Ensure dimensions are compatible with yuv420p MP4 encoding."""
    if width % 2 != 0 or height % 2 != 0:
        raise ValueError("--width and --height moraju biti parni brojevi za MP4.")


def main() -> None:
    """Run the batch recorder."""
    args = build_parser().parse_args()
    validate_render_size(args.width, args.height)
    if args.warmup_seconds < 0:
        raise ValueError("--warmup-seconds ne sme biti negativan.")

    selected = load_selected_checkpoints(args.selected_checkpoints)
    policies = select_policy_rows(
        selected=selected,
        policy_ids=args.policy_ids,
        max_policies=None if args.policy_ids is not None else args.max_policies,
        policy_metrics_path=args.policy_metrics,
    )
    scenarios = select_scenarios(args.scenarios)
    cameras = select_cameras(args.cameras)
    metric_lookup = load_metric_lookup(args.policy_metrics)
    manifest_rows = planned_clip_rows(
        policies=policies,
        scenarios=scenarios,
        seeds=args.seeds,
        cameras=cameras,
        output_dir=args.output_dir,
        metric_lookup=metric_lookup,
    )

    planned_manifest_path = write_manifest(
        manifest_rows,
        args.output_dir,
        name="planned_manifest.csv",
    )
    print(
        "plan | "
        f"policies={len(policies)} "
        f"scenarios={len(scenarios)} "
        f"seeds={len(args.seeds)} "
        f"cameras={len(cameras)} "
        f"clips={len(manifest_rows)} "
        f"planned_manifest={planned_manifest_path}",
        flush=True,
    )

    if args.dry_run:
        return

    device = choose_device(args.device, args.allow_cpu)
    jax.config.update("jax_default_device", device)

    completed_rows: list[dict] = []
    row_lookup = {
        (
            row["policy_id"],
            row["scenario"],
            int(row["seed"]),
            row["camera"],
        ): row
        for row in manifest_rows
    }

    for policy_index, (_, policy_row) in enumerate(policies.iterrows(), start=1):
        print(
            f"[{policy_index}/{len(policies)}] loading {policy_row['policy_id']} "
            f"checkpoint={int(policy_row['checkpoint_step'])}",
            flush=True,
        )
        loaded = walking_analysis.load_policy(policy_row)
        renderer = mujoco.Renderer(
            loaded.env.mj_model,
            height=args.height,
            width=args.width,
        )
        try:
            for scenario in scenarios:
                for seed in args.seeds:
                    for camera in cameras:
                        key = (
                            policy_row["policy_id"],
                            scenario.name,
                            seed,
                            camera.name,
                        )
                        row = dict(row_lookup[key])
                        output_path = Path(row["video_path"])
                        if output_path.exists() and not args.overwrite:
                            print(f"skip existing | {output_path}", flush=True)
                            row["status"] = "skipped_existing"
                            completed_rows.append(row)
                            continue

                        print(f"record | {output_path}", flush=True)
                        stats = record_clip(
                            loaded=loaded,
                            scenario=scenario,
                            seed=seed,
                            camera=camera,
                            output_path=output_path,
                            renderer=renderer,
                            width=args.width,
                            height=args.height,
                            duration_seconds=args.duration_seconds,
                            warmup_seconds=args.warmup_seconds,
                            fps=args.fps,
                            crf=args.crf,
                            reset_on_done=args.reset_on_done,
                        )
                        row.update(
                            {
                                "status": "recorded",
                                "frames": stats.frames,
                                "simulated_seconds": stats.simulated_seconds,
                                "resets": stats.resets,
                                "ended_done": int(stats.ended_done),
                                "recorded_mean_reward": stats.mean_reward,
                            }
                        )
                        completed_rows.append(row)
        finally:
            renderer.close()

        manifest_path = write_manifest(completed_rows, args.output_dir)
        print(f"manifest updated | {manifest_path}", flush=True)

    manifest_path = write_manifest(completed_rows, args.output_dir)
    print(f"done | clips={len(completed_rows)} manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
