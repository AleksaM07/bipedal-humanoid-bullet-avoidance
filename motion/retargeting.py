"""Retarget BVH clips to the Phase 1 target representation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from motion.bvh_loader import load_bvh_clip
from motion.manifest import file_sha256, resolve_path
from motion.preprocessing import finite_difference, preprocess_root_motion, resample_array
from motion.skeleton_mapping import apply_axis_mapping, enabled_target_mappings
from motion.types import ParsedBvhClip, ProcessedMotionClip, TargetModelInfo, PREPROCESSING_VERSION

NEUTRAL_JOINT_POSE = {
    "left_hip_x": 0.18,
    "left_hip_y": 0.0,
    "left_hip_z": 0.03,
    "left_knee_z": -0.15,
    "left_ankle_y": 0.05,
    "left_ankle_z": 0.05,
    "right_hip_x": -0.18,
    "right_hip_y": 0.0,
    "right_hip_z": 0.03,
    "right_knee_z": -0.15,
    "right_ankle_y": -0.05,
    "right_ankle_z": 0.05,
}


def load_target_model_info(xml_path: str | Path) -> TargetModelInfo:
    """Load target MuJoCo model metadata without constructing the env."""
    resolved = resolve_path(xml_path)
    model = mujoco.MjModel.from_xml_path(str(resolved))
    init_q = np.array(model.keyframe("a-pose").qpos, copy=True)
    for joint_name, joint_value in NEUTRAL_JOINT_POSE.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id >= 0:
            init_q[model.jnt_qposadr[joint_id]] = joint_value
    actuator_joint_names = tuple(
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(joint_id))
        for joint_id in model.actuator_trnid[:, 0]
    )
    qpos_indices = np.array(
        [model.jnt_qposadr[joint_id] for joint_id in model.actuator_trnid[:, 0]],
        dtype=np.int32,
    )
    lower_limits = np.array(
        [
            model.jnt_range[joint_id, 0] if model.jnt_limited[joint_id] else -np.inf
            for joint_id in model.actuator_trnid[:, 0]
        ],
        dtype=np.float32,
    )
    upper_limits = np.array(
        [
            model.jnt_range[joint_id, 1] if model.jnt_limited[joint_id] else np.inf
            for joint_id in model.actuator_trnid[:, 0]
        ],
        dtype=np.float32,
    )
    return TargetModelInfo(
        xml_path=resolved,
        xml_sha256=file_sha256(resolved),
        actuator_joint_names=actuator_joint_names,
        default_ctrl=init_q[qpos_indices].astype(np.float32),
        lower_limits=lower_limits,
        upper_limits=upper_limits,
        nq=int(model.nq),
        nv=int(model.nv),
        nu=int(model.nu),
    )


def estimate_source_height(clip: ParsedBvhClip) -> float:
    """Estimate BVH skeleton height from available vertical offsets."""
    ys = [float(offset[1]) for offset in clip.joint_offsets.values()]
    if not ys:
        return 0.0
    return float(abs(min(ys)) + abs(max(ys)))


def preprocessing_scale(clip: ParsedBvhClip, config: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Resolve configured scaling. Phase 1 default is legacy-compatible none."""
    scaling = config.get("preprocessing", {}).get("scaling", {})
    method = scaling.get("method", "none")
    source_height = estimate_source_height(clip)
    target_height = 180.0
    if method == "fixed_scale":
        scale = float(scaling.get("fixed_scale", 1.0))
    elif method == "skeleton_height_ratio" and source_height > 0:
        scale = target_height / source_height
    elif method == "leg_length_ratio" and source_height > 0:
        scale = target_height / source_height
    else:
        scale = 1.0
        method = "none"
    reasonable_min = float(scaling.get("reasonable_min", 0.01))
    reasonable_max = float(scaling.get("reasonable_max", 10.0))
    warnings = []
    if not (reasonable_min <= scale <= reasonable_max):
        warnings.append(f"scale {scale:.6g} outside reasonable range")
    return scale, {
        "method": method,
        "source_estimated_height": source_height,
        "target_estimated_height": target_height,
        "applied_scale": scale,
        "warnings": warnings,
    }


def retarget_clip(
    clip_path: str | Path,
    *,
    manifest: dict[str, Any],
    mapping: dict[str, Any],
    target: TargetModelInfo,
    feature_layout: dict[str, Any],
) -> ProcessedMotionClip:
    """Load, retarget, resample, and feature-pack one BVH clip."""
    clip = load_bvh_clip(clip_path)
    target_hz = float(manifest["target"]["control_hz"])
    scale, scale_report = preprocessing_scale(clip, manifest)
    root = preprocess_root_motion(
        clip,
        target_hz=target_hz,
        scale=scale,
        normalize_heading=bool(manifest.get("preprocessing", {}).get("normalize_heading", True)),
    )
    frame_count = root["root_position"].shape[0]
    joint_positions = np.tile(target.default_ctrl, (clip.frames, 1)).astype(np.float32)
    enabled = enabled_target_mappings(mapping)
    mapped_names = []
    for row in enabled:
        if row["name"] not in target.actuator_joint_names:
            continue
        index = target.actuator_joint_names.index(row["name"])
        joint_positions[:, index] = target.default_ctrl[index] + apply_axis_mapping(clip, row)
        mapped_names.append(row["name"])
    joint_positions = resample_array(
        joint_positions,
        clip.frame_time,
        target_hz,
        unwrap=True,
    )
    joint_velocities = finite_difference(joint_positions, 1.0 / target_hz)
    qpos = np.zeros((frame_count, target.nq), dtype=np.float32)
    qvel = np.zeros((frame_count, target.nv), dtype=np.float32)
    qpos[:, :3] = root["root_position"]
    qpos[:, 3:7] = root["root_orientation"]
    qpos[:, 7 : 7 + joint_positions.shape[1]] = joint_positions
    qvel[:, :3] = root["root_linear_velocity_local"]
    qvel[:, 3:6] = root["root_angular_velocity_local"]
    qvel[:, 6 : 6 + joint_velocities.shape[1]] = joint_velocities
    selected_indices = [
        target.actuator_joint_names.index(name)
        for name in feature_layout["selected_joint_names"]
    ]
    selected_positions = joint_positions[:, selected_indices]
    selected_velocities = joint_velocities[:, selected_indices]
    features = np.concatenate(
        [
            root["root_height"][:, None],
            root["root_linear_velocity_local"],
            root["root_angular_velocity_local"],
            selected_positions,
            selected_velocities,
        ],
        axis=1,
    ).astype(np.float32)
    valid_mask = np.ones(frame_count, dtype=bool)
    metadata = {
        "source_frames": int(clip.frames),
        "source_frame_time": float(clip.frame_time),
        "duration_seconds": float((clip.frames - 1) * clip.frame_time),
        "resampled_frame_dt": float(1.0 / target_hz),
        "source_sha256": file_sha256(clip.path),
        "mapped_joint_names": mapped_names,
        "scale": scale_report,
        "preprocessing_version": PREPROCESSING_VERSION,
    }
    return ProcessedMotionClip(
        clip_id=clip.path.stem,
        source_path=clip.path,
        frame_dt=1.0 / target_hz,
        frame_count=frame_count,
        qpos=qpos,
        qvel=qvel,
        root_position=root["root_position"],
        root_orientation=root["root_orientation"],
        root_height=root["root_height"],
        root_linear_velocity_local=root["root_linear_velocity_local"],
        root_angular_velocity_local=root["root_angular_velocity_local"],
        joint_positions=joint_positions,
        joint_velocities=joint_velocities,
        selected_joint_names=tuple(feature_layout["selected_joint_names"]),
        contact_features=np.zeros((frame_count, 0), dtype=np.float32),
        valid_frame_mask=valid_mask,
        features=features,
        metadata=metadata,
    )
