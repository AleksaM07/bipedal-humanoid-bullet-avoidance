"""JAX temporal window sampling utilities."""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp


Distribution = Literal["uniform_by_clip", "uniform_by_frame", "weighted_by_clip"]


def clip_probabilities(
    frame_counts: jnp.ndarray,
    *,
    distribution: Distribution,
    weights: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Return normalized clip sampling probabilities."""
    if distribution == "uniform_by_frame":
        probs = frame_counts.astype(jnp.float32)
    elif distribution == "weighted_by_clip":
        if weights is None:
            raise ValueError("weights are required for weighted_by_clip")
        probs = weights.astype(jnp.float32)
    else:
        probs = jnp.ones_like(frame_counts, dtype=jnp.float32)
    return probs / jnp.maximum(jnp.sum(probs), 1e-8)


def sample_motion_windows(
    rng: jax.Array,
    features: jnp.ndarray,
    valid_frame_mask: jnp.ndarray,
    frame_counts: jnp.ndarray,
    *,
    batch_size: int,
    window_length: int,
    frame_stride: int = 1,
    distribution: Distribution = "uniform_by_clip",
    weights: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Sample fixed-shape temporal windows from padded motion features."""
    probs = clip_probabilities(frame_counts, distribution=distribution, weights=weights)
    clip_key, start_key = jax.random.split(rng)
    clip_indices = jax.random.choice(
        clip_key,
        features.shape[0],
        shape=(batch_size,),
        p=probs,
    )
    max_start = jnp.maximum(frame_counts[clip_indices] - (window_length - 1) * frame_stride, 1)
    starts = jax.random.uniform(start_key, (batch_size,), minval=0.0, maxval=1.0)
    starts = jnp.floor(starts * max_start).astype(jnp.int32)
    offsets = jnp.arange(window_length, dtype=jnp.int32) * frame_stride
    frame_indices = starts[:, None] + offsets[None, :]
    windows = features[clip_indices[:, None], frame_indices]
    masks = valid_frame_mask[clip_indices[:, None], frame_indices]
    return windows, clip_indices, masks
