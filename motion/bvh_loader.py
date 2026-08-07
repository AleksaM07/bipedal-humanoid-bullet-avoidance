"""BVH parser wrapper with extra hierarchy metadata."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bvh_reference import _parse_bvh
from motion.manifest import resolve_path
from motion.types import ParsedBvhClip


def load_bvh_clip(path: str | Path) -> ParsedBvhClip:
    """Load BVH motion plus joint offset/parent metadata."""
    resolved = resolve_path(path)
    parsed = _parse_bvh(resolved)
    offsets, parents = parse_hierarchy_metadata(resolved)
    return ParsedBvhClip(
        path=resolved,
        channels=parsed.channels,
        motion=parsed.motion,
        frames=parsed.frames,
        frame_time=parsed.frame_time,
        joint_offsets=offsets,
        joint_parents=parents,
    )


def parse_hierarchy_metadata(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str | None]]:
    """Parse enough hierarchy metadata for reports and rough scaling."""
    offsets: dict[str, np.ndarray] = {}
    parents: dict[str, str | None] = {}
    stack: list[str] = []
    pending_joint: str | None = None

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if stripped == "MOTION":
            break
        parts = stripped.split()
        if not parts:
            continue
        if parts[0] in {"ROOT", "JOINT"}:
            pending_joint = parts[1]
            parents[pending_joint] = stack[-1] if stack else None
        elif parts[0] == "{":
            if pending_joint is not None:
                stack.append(pending_joint)
                pending_joint = None
        elif parts[0] == "}":
            if stack:
                stack.pop()
        elif parts[0] == "OFFSET" and stack:
            offsets[stack[-1]] = np.asarray([float(v) for v in parts[1:4]], dtype=np.float32)
    return offsets, parents


def channel_values(clip: ParsedBvhClip, joint_name: str, channel_name: str) -> np.ndarray:
    """Return one BVH channel as float32 degrees/positions."""
    try:
        index = clip.channels.index((joint_name, channel_name))
    except ValueError as exc:
        raise ValueError(f"BVH clip {clip.path} has no channel {joint_name}.{channel_name}") from exc
    return clip.motion[:, index].astype(np.float32)


def root_translation_bvh(clip: ParsedBvhClip) -> np.ndarray:
    """Return root translation in BVH coordinates [X, Y, Z]."""
    return np.stack(
        [
            channel_values(clip, "Hips", "Xposition"),
            channel_values(clip, "Hips", "Yposition"),
            channel_values(clip, "Hips", "Zposition"),
        ],
        axis=1,
    )


def root_yaw_radians(clip: ParsedBvhClip) -> np.ndarray:
    """Return approximate root yaw from the CMU Hips Yrotation channel."""
    return np.deg2rad(channel_values(clip, "Hips", "Yrotation"))
