"""Root transforms, resampling, and low-level preprocessing utilities."""

from __future__ import annotations

import numpy as np

from motion.bvh_loader import root_translation_bvh, root_yaw_radians
from motion.types import ParsedBvhClip


def bvh_to_mujoco_root_position(position_bvh: np.ndarray, scale: float) -> np.ndarray:
    """Convert CMU BVH [X lateral, Y up, Z forward] to MuJoCo [X forward, Y left, Z up]."""
    return np.stack(
        [
            position_bvh[:, 2] * scale,
            position_bvh[:, 0] * scale,
            position_bvh[:, 1] * scale,
        ],
        axis=1,
    ).astype(np.float32)


def wrap_to_pi(angle: np.ndarray) -> np.ndarray:
    """Wrap radians to [-pi, pi]."""
    return ((angle + np.pi) % (2.0 * np.pi) - np.pi).astype(np.float32)


def yaw_to_quat_xyzw(yaw: np.ndarray) -> np.ndarray:
    """Create normalized Z-yaw quaternions in xyzw convention."""
    half = 0.5 * yaw
    quat = np.stack(
        [np.zeros_like(yaw), np.zeros_like(yaw), np.sin(half), np.cos(half)],
        axis=1,
    )
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    return (quat / np.maximum(norm, 1e-8)).astype(np.float32)


def rotate_xy(vectors: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Rotate XY components around Z by yaw, preserving Z."""
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    out = vectors.copy()
    x = vectors[:, 0]
    y = vectors[:, 1]
    out[:, 0] = cos_yaw * x - sin_yaw * y
    out[:, 1] = sin_yaw * x + cos_yaw * y
    return out.astype(np.float32)


def resample_array(values: np.ndarray, source_dt: float, target_hz: float, *, unwrap: bool) -> np.ndarray:
    """Resample scalar/vector arrays to a target control frequency."""
    if values.shape[0] < 2:
        return values.astype(np.float32)
    duration = (values.shape[0] - 1) * source_dt
    target_dt = 1.0 / target_hz
    target_frames = int(round(duration * target_hz)) + 1
    old_t = np.arange(values.shape[0], dtype=np.float64) * source_dt
    new_t = np.arange(target_frames, dtype=np.float64) * target_dt
    new_t = np.minimum(new_t, old_t[-1])
    source = np.unwrap(values, axis=0) if unwrap else values
    if source.ndim == 1:
        return np.interp(new_t, old_t, source).astype(np.float32)
    columns = [np.interp(new_t, old_t, source[:, i]) for i in range(source.shape[1])]
    return np.stack(columns, axis=1).astype(np.float32)


def finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    """Return gradient with stable behavior for short clips."""
    if values.shape[0] < 2:
        return np.zeros_like(values, dtype=np.float32)
    return np.gradient(values, dt, axis=0).astype(np.float32)


def preprocess_root_motion(
    clip: ParsedBvhClip,
    *,
    target_hz: float,
    scale: float,
    normalize_heading: bool,
) -> dict[str, np.ndarray]:
    """Convert and resample root position/orientation/velocity."""
    position = bvh_to_mujoco_root_position(root_translation_bvh(clip), scale)
    yaw = np.unwrap(root_yaw_radians(clip)).astype(np.float32)

    position = resample_array(position, clip.frame_time, target_hz, unwrap=False)
    yaw = resample_array(yaw, clip.frame_time, target_hz, unwrap=True)
    if normalize_heading:
        initial_yaw = float(yaw[0])
        position[:, :2] -= position[0, :2]
        position = rotate_xy(position, -np.full(position.shape[0], initial_yaw, dtype=np.float32))
        yaw = wrap_to_pi(yaw - initial_yaw)

    dt = 1.0 / target_hz
    world_velocity = finite_difference(position, dt)
    local_velocity = rotate_xy(world_velocity, -yaw)
    yaw_velocity = finite_difference(yaw[:, None], dt)[:, 0]
    angular_velocity = np.zeros_like(local_velocity)
    angular_velocity[:, 2] = yaw_velocity
    return {
        "root_position": position.astype(np.float32),
        "root_orientation": yaw_to_quat_xyzw(yaw),
        "root_height": position[:, 2].astype(np.float32),
        "root_linear_velocity_local": local_velocity.astype(np.float32),
        "root_angular_velocity_local": angular_velocity.astype(np.float32),
        "heading": yaw.astype(np.float32),
    }
