"""Audit the current BVH motion-list input without modifying motion files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np

from bvh_reference import _parse_bvh, load_bvh_reference


DEFAULT_MOTION_LIST = PROJECT_ROOT / "BVH_walking_animation" / "tier1_debug_10.txt"
DEFAULT_XML = (
    PROJECT_ROOT
    / "generated_models"
    / "human_male_180cm_75kg_standard_trainfast_v16.xml"
)
DEFAULT_JSON = PROJECT_ROOT / "artifacts" / "audits" / "motion_dataset_report.json"
DEFAULT_MD = PROJECT_ROOT / "artifacts" / "audits" / "motion_dataset_report.md"

CURRENTLY_MAPPED_BVH_JOINTS = {
    "LeftHip": "left_hip_x",
    "RightHip": "right_hip_x",
    "LeftKnee": "left_knee_z",
    "RightKnee": "right_knee_z",
    "LeftAnkle": "left_ankle_y",
    "RightAnkle": "right_ankle_y",
}
ROOT_POSITION_CHANNELS = ("Xposition", "Yposition", "Zposition")
LARGE_RETARGET_JUMP_RAD = 1.0


@dataclass(frozen=True)
class ModelActuatorInfo:
    joint_names: tuple[str, ...]
    default_ctrl: np.ndarray
    lower_limits: np.ndarray
    upper_limits: np.ndarray


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_project_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


def read_motion_list(path: Path) -> list[Path]:
    entries: list[Path] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        entries.append(resolve_project_path(stripped))
    return entries


def extract_hierarchy(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    stack: list[str] = []
    hierarchy: list[dict[str, Any]] = []
    pending_joint: str | None = None
    pending_kind: str | None = None

    for line in lines:
        stripped = line.strip()
        if stripped == "MOTION":
            break
        parts = stripped.split()
        if not parts:
            continue
        if parts[0] in {"ROOT", "JOINT"}:
            pending_joint = parts[1]
            pending_kind = parts[0]
        elif parts[0] == "End":
            pending_joint = f"EndSite_{stack[-1]}" if stack else "EndSite"
            pending_kind = "End"
        elif parts[0] == "{":
            if pending_joint is not None:
                parent = stack[-1] if stack else None
                stack.append(pending_joint)
                hierarchy.append(
                    {
                        "name": pending_joint,
                        "kind": pending_kind,
                        "parent": parent,
                        "depth": len(stack) - 1,
                    }
                )
                pending_joint = None
                pending_kind = None
        elif parts[0] == "}":
            if stack:
                stack.pop()
    return hierarchy


def load_model_actuator_info(xml_path: Path) -> ModelActuatorInfo:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    root = ET.parse(xml_path).getroot()
    keyframe = root.find("keyframe")
    init_q = np.array(model.keyframe("a-pose").qpos, copy=True)
    if keyframe is not None:
        first_key = keyframe.find("key")
        if first_key is not None and first_key.get("qpos"):
            values = [float(item) for item in first_key.get("qpos", "").split()]
            if len(values) == model.nq:
                init_q = np.asarray(values, dtype=np.float64)

    joint_ids = model.actuator_trnid[:, 0]
    joint_names = tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(joint_id))
        for joint_id in joint_ids
    )
    qpos_indices = np.asarray([model.jnt_qposadr[joint_id] for joint_id in joint_ids])
    lower_limits = np.asarray(
        [
            model.jnt_range[joint_id, 0]
            if model.jnt_limited[joint_id]
            else -np.inf
            for joint_id in joint_ids
        ],
        dtype=np.float32,
    )
    upper_limits = np.asarray(
        [
            model.jnt_range[joint_id, 1]
            if model.jnt_limited[joint_id]
            else np.inf
            for joint_id in joint_ids
        ],
        dtype=np.float32,
    )
    return ModelActuatorInfo(
        joint_names=joint_names,
        default_ctrl=init_q[qpos_indices].astype(np.float32),
        lower_limits=lower_limits,
        upper_limits=upper_limits,
    )


def root_channel_format(channels: tuple[tuple[str, str], ...]) -> list[str]:
    if not channels:
        return []
    root_name = channels[0][0]
    return [channel for joint, channel in channels if joint == root_name]


def root_average_speed(bvh) -> float | None:
    channels = root_channel_format(bvh.channels)
    if not all(channel in channels for channel in ROOT_POSITION_CHANNELS):
        return None
    root_name = bvh.channels[0][0]
    indices = [
        bvh.channels.index((root_name, channel))
        for channel in ROOT_POSITION_CHANNELS
    ]
    positions = bvh.motion[:, indices].astype(np.float64)
    if len(positions) < 2:
        return 0.0
    displacement = np.diff(positions, axis=0)
    speed = np.linalg.norm(displacement, axis=1) / bvh.frame_time
    return float(np.mean(speed))


def loopability_status(bvh) -> dict[str, Any]:
    if bvh.frames < 2:
        return {"loopable": False, "reason": "less than two frames"}
    first = bvh.motion[0]
    last = bvh.motion[-1]
    root_channels = root_channel_format(bvh.channels)
    root_channel_count = len(root_channels)
    non_root_delta = np.abs(first[root_channel_count:] - last[root_channel_count:])
    max_non_root_delta = float(np.max(non_root_delta)) if non_root_delta.size else 0.0
    return {
        "loopable": max_non_root_delta < 10.0,
        "heuristic": "max non-root channel endpoint delta < 10 degrees",
        "max_non_root_endpoint_delta": max_non_root_delta,
    }


def channel_joint_names(channels: tuple[tuple[str, str], ...]) -> set[str]:
    return {joint for joint, _ in channels}


def audit_clip(path: Path, model_info: ModelActuatorInfo) -> dict[str, Any]:
    item: dict[str, Any] = {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "exists": path.exists(),
    }
    if not path.exists():
        item["status"] = "rejected"
        item["errors"] = ["file does not exist"]
        return item

    item["sha256"] = sha256_file(path)
    errors: list[str] = []
    warnings: list[str] = []

    try:
        bvh = _parse_bvh(path)
    except Exception as exc:
        item["status"] = "rejected"
        item["errors"] = [f"BVH parse failed: {exc}"]
        return item

    item.update(
        {
            "frame_rate_hz": 1.0 / bvh.frame_time if bvh.frame_time > 0 else None,
            "frame_time": bvh.frame_time,
            "frames": bvh.frames,
            "duration_s": bvh.frames * bvh.frame_time,
            "channel_count": len(bvh.channels),
            "joint_hierarchy": extract_hierarchy(path),
            "root_channel_format": root_channel_format(bvh.channels),
            "estimated_average_root_speed_bvh_units_per_s": root_average_speed(bvh),
            "loopability": loopability_status(bvh),
            "nan_or_inf": not bool(np.isfinite(bvh.motion).all()),
        }
    )
    if item["nan_or_inf"]:
        errors.append("raw motion contains NaN or Inf")

    mapped_source = set(CURRENTLY_MAPPED_BVH_JOINTS)
    available_source = channel_joint_names(bvh.channels)
    missing_source = sorted(mapped_source - available_source)
    if missing_source:
        errors.append(f"missing mapped BVH joints: {missing_source}")

    mapped_targets = sorted(CURRENTLY_MAPPED_BVH_JOINTS.values())
    unmapped_targets = sorted(set(model_info.joint_names) - set(mapped_targets))
    item["current_preprocessing_mapping"] = {
        "source_to_target": CURRENTLY_MAPPED_BVH_JOINTS,
        "target_joints_receiving_data": mapped_targets,
        "target_joints_without_mapping": unmapped_targets,
    }

    try:
        reference = load_bvh_reference(
            path,
            model_info.joint_names,
            model_info.default_ctrl,
            model_info.lower_limits,
            model_info.upper_limits,
        )
        targets = reference.qpos_targets
        velocities = reference.qvel_targets
        item["current_preprocessing_succeeds"] = True
        item["retargeted_shape"] = list(targets.shape)
        item["retargeted_velocity_shape"] = list(velocities.shape)
        item["retargeted_nan_or_inf"] = not bool(
            np.isfinite(targets).all() and np.isfinite(velocities).all()
        )
        if item["retargeted_nan_or_inf"]:
            errors.append("retargeted targets contain NaN or Inf")
        lower_exceeded = targets < (model_info.lower_limits - 1e-5)
        upper_exceeded = targets > (model_info.upper_limits + 1e-5)
        item["joint_limit_exceeded_after_retargeting"] = bool(
            np.any(lower_exceeded | upper_exceeded)
        )
        if item["joint_limit_exceeded_after_retargeting"]:
            errors.append("retargeted targets exceed actuator joint limits")
        if targets.shape[0] > 1:
            max_jump = float(np.max(np.abs(np.diff(targets, axis=0))))
        else:
            max_jump = 0.0
        item["max_retargeted_frame_jump_rad"] = max_jump
        item["large_frame_to_frame_jump"] = max_jump > LARGE_RETARGET_JUMP_RAD
        if item["large_frame_to_frame_jump"]:
            warnings.append(
                f"retargeted frame jump exceeds {LARGE_RETARGET_JUMP_RAD} rad"
            )
    except Exception as exc:
        item["current_preprocessing_succeeds"] = False
        errors.append(f"current preprocessing failed: {exc}")

    if errors:
        status = "rejected"
    elif warnings:
        status = "accepted_with_warnings"
    else:
        status = "accepted"
    item["status"] = status
    item["errors"] = errors
    item["warnings"] = warnings
    return item


def make_report(motion_list: Path, xml_path: Path) -> dict[str, Any]:
    model_info = load_model_actuator_info(xml_path)
    clips = [audit_clip(path, model_info) for path in read_motion_list(motion_list)]
    status_counts: dict[str, int] = {}
    for clip in clips:
        status = clip["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
    return {
        "motion_list": str(motion_list.relative_to(PROJECT_ROOT)),
        "motion_list_sha256": sha256_file(motion_list),
        "xml_path": str(xml_path.relative_to(PROJECT_ROOT)),
        "xml_sha256": sha256_file(xml_path),
        "model_actuator_joints": model_info.joint_names,
        "clip_count": len(clips),
        "status_counts": status_counts,
        "clips": clips,
    }


def write_markdown(report: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Motion Dataset Audit",
        "",
        "Generated by `python tools/audit_motion_dataset.py`.",
        "",
        f"- Motion list: `{report['motion_list']}`",
        f"- XML: `{report['xml_path']}`",
        f"- Clip count: `{report['clip_count']}`",
        f"- Status counts: `{report['status_counts']}`",
        "",
        "## Current Retargeting Scope",
        "",
        "The existing `bvh_reference.py` path maps six BVH X-rotation channels into leg actuator targets.",
        "",
        "| Source BVH joint | Target actuator joint |",
        "| --- | --- |",
    ]
    for source, target in CURRENTLY_MAPPED_BVH_JOINTS.items():
        lines.append(f"| `{source}` | `{target}` |")

    lines.extend(
        [
            "",
            "## Clips",
            "",
            "| Clip | Status | Frames | Frame rate | Duration | Preprocess | Max jump rad | Notes |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: | --- |",
        ]
    )
    for clip in report["clips"]:
        notes = "; ".join(clip.get("errors", []) + clip.get("warnings", []))
        lines.append(
            "| `{}` | `{}` | {} | {} | {} | `{}` | {} | {} |".format(
                clip["path"],
                clip["status"],
                clip.get("frames", "NA"),
                (
                    "NA"
                    if clip.get("frame_rate_hz") is None
                    else f"{clip['frame_rate_hz']:.2f}"
                ),
                (
                    "NA"
                    if clip.get("duration_s") is None
                    else f"{clip['duration_s']:.2f}"
                ),
                clip.get("current_preprocessing_succeeds", "NA"),
                (
                    "NA"
                    if clip.get("max_retargeted_frame_jump_rad") is None
                    else f"{clip['max_retargeted_frame_jump_rad']:.4f}"
                ),
                notes,
            )
        )

    lines.extend(
        [
            "",
            "## Files With Full Detail",
            "",
            "- `artifacts/audits/motion_dataset_report.json`",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-list", type=Path, default=DEFAULT_MOTION_LIST)
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = make_report(args.motion_list.resolve(), args.xml.resolve())
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, args.md_out)
    print(f"wrote {args.json_out}")
    print(f"wrote {args.md_out}")


if __name__ == "__main__":
    main()
