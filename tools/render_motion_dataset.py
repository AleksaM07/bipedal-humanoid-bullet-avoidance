"""Render lightweight kinematic previews for a processed motion dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from motion.dataset import load_processed_dataset
from motion.manifest import resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="artifacts/motion/cmu_walk_phase1_v1/processed_dataset.npz",
    )
    parser.add_argument(
        "--xml",
        default="generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml",
    )
    parser.add_argument("--all-clips", action="store_true")
    parser.add_argument("--clip-index", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_processed_dataset(args.dataset)
    resolve_path(args.xml)
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else PROJECT_ROOT / "artifacts" / "motion_previews" / dataset.dataset_id
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_paths = dataset.metadata.get("clip_paths", [])
    indices = range(len(dataset.frame_counts)) if args.all_clips else [args.clip_index]
    rows = []
    for clip_index in indices:
        try:
            row = render_clip_preview(dataset, clip_index, clip_paths, out_dir)
        except Exception as exc:
            row = {
                "clip_index": clip_index,
                "status": "failed",
                "reason": str(exc),
                "preview_path": None,
            }
        rows.append(row)
    report = {
        "dataset": str(args.dataset),
        "xml": str(args.xml),
        "note": "Kinematic preview only; not proof of dynamic feasibility.",
        "clips": rows,
    }
    (out_dir / "preview_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    write_markdown_report(out_dir / "preview_report.md", report)
    print(f"preview_dir={out_dir}")
    print(f"rendered={sum(row['status'] == 'ok' for row in rows)} failed={sum(row['status'] != 'ok' for row in rows)}")


def render_clip_preview(dataset, clip_index: int, clip_paths: list[str], out_dir: Path) -> dict:
    frame_count = int(dataset.frame_counts[clip_index])
    root = dataset.root_position[clip_index, :frame_count]
    speed = np.linalg.norm(
        dataset.root_linear_velocity_local[clip_index, :frame_count, :2],
        axis=1,
    )
    joints = dataset.joint_positions[clip_index, :frame_count]
    selected = dataset.feature_layout.get("selected_joint_names", [])
    selected_count = len(selected)
    selected_joints = joints[:, :selected_count]
    frames = np.arange(frame_count)
    path = out_dir / f"clip_{clip_index:02d}_{Path(clip_paths[clip_index]).stem}.png"

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle(
        f"{Path(clip_paths[clip_index]).name} | kinematic preview | frames={frame_count}",
        fontsize=11,
    )
    axes[0, 0].plot(root[:, 0], root[:, 1])
    axes[0, 0].set_title("top/root path")
    axes[0, 0].set_xlabel("forward X (m)")
    axes[0, 0].set_ylabel("left Y (m)")
    axes[0, 0].axis("equal")

    axes[0, 1].plot(root[:, 0], root[:, 2])
    axes[0, 1].set_title("side/root height")
    axes[0, 1].set_xlabel("forward X (m)")
    axes[0, 1].set_ylabel("height Z (m)")

    axes[1, 0].plot(frames, speed)
    axes[1, 0].set_title("root speed")
    axes[1, 0].set_xlabel("frame @ 50 Hz")
    axes[1, 0].set_ylabel("m/s")

    for joint_index, joint_name in enumerate(selected):
        axes[1, 1].plot(frames, selected_joints[:, joint_index], label=joint_name)
    axes[1, 1].set_title("mapped joints")
    axes[1, 1].set_xlabel("frame @ 50 Hz")
    axes[1, 1].set_ylabel("rad")
    axes[1, 1].legend(fontsize=7, ncol=2)

    fig.text(
        0.01,
        0.01,
        "Kinematic preview only. Playback speed: 50 Hz dataset frames. Not dynamic feasibility proof.",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return {
        "clip_index": clip_index,
        "clip": clip_paths[clip_index],
        "status": "ok",
        "preview_path": str(path),
        "frames": frame_count,
        "playback_hz": 50,
        "average_root_speed": float(np.mean(speed)),
        "max_root_speed": float(np.max(speed)),
        "mapped_joints": selected,
        "note": "Kinematic preview only; not proof of dynamic feasibility.",
    }


def write_markdown_report(path: Path, report: dict) -> None:
    lines = [
        "# Motion Preview Report",
        "",
        report["note"],
        "",
        "| clip | status | average root speed | max root speed | preview |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in report["clips"]:
        lines.append(
            "| {clip} | {status} | {avg:.3f} | {mx:.3f} | {preview} |".format(
                clip=Path(row.get("clip", str(row.get("clip_index")))).name,
                status=row["status"],
                avg=float(row.get("average_root_speed", 0.0)),
                mx=float(row.get("max_root_speed", 0.0)),
                preview=row.get("preview_path") or row.get("reason", ""),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
