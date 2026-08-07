"""Validation reports for processed motion clips."""

from __future__ import annotations

from typing import Any

import numpy as np

from motion.types import ProcessedMotionClip, TargetModelInfo


def joint_limit_analysis(clip: ProcessedMotionClip, target: TargetModelInfo) -> list[dict[str, Any]]:
    """Compute joint limit exceedance statistics without clamping."""
    rows = []
    for index, name in enumerate(target.actuator_joint_names):
        values = clip.joint_positions[:, index]
        lower = float(target.lower_limits[index])
        upper = float(target.upper_limits[index])
        below = values < lower
        above = values > upper
        outside = below | above
        exceedance = np.maximum(lower - values, values - upper)
        exceedance = np.where(outside, exceedance, 0.0)
        rows.append(
            {
                "joint": name,
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "limit_lower": lower,
                "limit_upper": upper,
                "frames_outside": int(np.sum(outside)),
                "percent_outside": float(np.mean(outside) * 100.0),
                "max_exceedance": float(np.max(exceedance)),
            }
        )
    return rows


def loopability(clip: ProcessedMotionClip) -> dict[str, Any]:
    """Classify start/end discontinuity."""
    joint_delta = float(np.linalg.norm(clip.joint_positions[0] - clip.joint_positions[-1]))
    vel_delta = float(
        np.linalg.norm(
            clip.root_linear_velocity_local[0] - clip.root_linear_velocity_local[-1]
        )
    )
    quat_delta = float(np.linalg.norm(clip.root_orientation[0] - clip.root_orientation[-1]))
    score = joint_delta + 0.1 * vel_delta + quat_delta
    if score < 0.5:
        label = "likely_loopable"
    elif score < 1.5:
        label = "possibly_loopable"
    else:
        label = "not_loopable"
    return {
        "classification": label,
        "joint_position_delta_l2": joint_delta,
        "root_local_velocity_delta_l2": vel_delta,
        "root_orientation_delta_l2": quat_delta,
    }


def classify_clip(
    clip: ProcessedMotionClip,
    *,
    average_root_speed: float,
    loop: dict[str, Any],
    joint_limit_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Classify locomotion quality for the initial AMP subset report."""
    if average_root_speed < 0.35:
        speed_class = "slow"
    elif average_root_speed <= 0.85:
        speed_class = "normal"
    else:
        speed_class = "fast"
    displacement = clip.root_position[-1, :2] - clip.root_position[0, :2]
    heading_change = float(
        np.arctan2(displacement[1], displacement[0] + 1e-8)
    )
    turning = "straight" if abs(heading_change) < 0.35 else "turning"
    joints_outside = [row for row in joint_limit_rows if row["frames_outside"] > 0]
    usable = (
        speed_class in {"slow", "normal"}
        and len(joints_outside) <= 1
        and loop["classification"] != "unknown"
    )
    if joints_outside:
        decision = "keep_with_warning"
        reason = "minor joint-limit exceedance remains visible in report"
    elif speed_class == "fast":
        decision = "keep_with_warning"
        reason = "speed is high for initial AMP subset"
    else:
        decision = "candidate"
        reason = "clean six-DoF retargeting with calibrated root scale"
    return {
        "locomotion_type": "walk",
        "speed_class": speed_class,
        "path_class": turning,
        "loopability": loop["classification"],
        "usable_for_amp": bool(usable),
        "amp_decision": decision,
        "reason": reason,
    }


def validate_processed_clip(
    clip: ProcessedMotionClip,
    *,
    target: TargetModelInfo,
    manifest: dict[str, Any],
    window_length: int,
    frame_stride: int,
) -> dict[str, Any]:
    """Validate one processed clip and return report row."""
    warnings: list[str] = []
    errors: list[str] = []
    arrays = [
        clip.qpos,
        clip.qvel,
        clip.root_position,
        clip.root_orientation,
        clip.joint_positions,
        clip.joint_velocities,
        clip.features,
    ]
    if clip.frame_count <= 1:
        errors.append("invalid frame count")
    if not np.isfinite(clip.frame_dt) or clip.frame_dt <= 0:
        errors.append("invalid frame time")
    if any(not np.all(np.isfinite(array)) for array in arrays):
        errors.append("NaN/Inf in processed arrays")
    if not np.allclose(np.linalg.norm(clip.root_orientation, axis=1), 1.0, atol=1e-4):
        errors.append("invalid quaternion")
    if clip.qpos.shape != (clip.frame_count, target.nq):
        errors.append(f"qpos shape mismatch: {clip.qpos.shape}")
    if clip.qvel.shape != (clip.frame_count, target.nv):
        errors.append(f"qvel shape mismatch: {clip.qvel.shape}")
    max_root_speed = float(
        manifest.get("validation", {}).get("max_root_speed_warning", 20.0)
    )
    root_speed = np.linalg.norm(clip.root_linear_velocity_local[:, :2], axis=1)
    if float(np.max(root_speed)) > max_root_speed:
        warnings.append("large root speed")
    angular_jump = float(np.max(np.abs(np.diff(clip.root_angular_velocity_local[:, 2])))) if clip.frame_count > 2 else 0.0
    if angular_jump > float(manifest.get("validation", {}).get("max_angular_jump_warning_rad", 1.0)):
        warnings.append("large angular jump")
    joint_limits = joint_limit_analysis(clip, target)
    outside = [row for row in joint_limits if row["frames_outside"] > 0]
    if outside:
        warnings.append(f"joint-limit exceedance in {len(outside)} joints")
    valid_windows = max(0, clip.frame_count - (window_length - 1) * frame_stride)
    if valid_windows < int(manifest.get("validation", {}).get("min_valid_windows", 1)):
        warnings.append("too few valid windows")
    loop = loopability(clip)
    if loop["classification"] == "not_loopable":
        warnings.append("clip not obviously loopable")
    classification = classify_clip(
        clip,
        average_root_speed=float(np.mean(root_speed)),
        loop=loop,
        joint_limit_rows=joint_limits,
    )
    status = "rejected" if errors else ("accepted_with_warnings" if warnings else "accepted")
    return {
        "clip": clip.source_path.as_posix(),
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "frames_before": int(clip.metadata["source_frames"]),
        "frames_after": int(clip.frame_count),
        "duration": float(clip.metadata["duration_seconds"]),
        "average_root_speed": float(np.mean(root_speed)),
        "mapped_dofs": len(clip.metadata["mapped_joint_names"]),
        "mapped_joint_names": clip.metadata["mapped_joint_names"],
        "valid_amp_windows": int(valid_windows),
        "joint_limits": joint_limits,
        "loopability": loop,
        "classification": classification,
        "scale": clip.metadata.get("scale", {}),
    }
