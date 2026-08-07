"""Simple AMP checkpoint save/load helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from amp.normalizer import RunningNormalizer
from amp.replay_buffer import ReplayBufferState
from amp.types import AMP_SCHEMA_VERSION, AMPTrainState


def save_amp_checkpoint(path: str | Path, state: AMPTrainState, metadata: dict[str, Any]) -> None:
    """Save AMP train state and metadata."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    (target / "discriminator.msgpack").write_bytes(serialization.to_bytes(state.params))
    (target / "optimizer.msgpack").write_bytes(serialization.to_bytes(state.optimizer_state))
    np.savez(
        target / "state_arrays.npz",
        normalizer_mean=np.asarray(state.normalizer.mean),
        normalizer_var=np.asarray(state.normalizer.var),
        normalizer_count=np.asarray(state.normalizer.count),
        replay_data=np.asarray(state.replay_buffer.data),
        replay_index=np.asarray(state.replay_buffer.index),
        replay_size=np.asarray(state.replay_buffer.size),
        step=np.asarray(state.step, dtype=np.int32),
    )
    payload = {"schema_version": AMP_SCHEMA_VERSION, **metadata}
    (target / "metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_amp_checkpoint(
    path: str | Path,
    *,
    params_template: Any,
    optimizer_template: Any,
) -> tuple[AMPTrainState, dict[str, Any]]:
    """Load AMP train state from a checkpoint directory."""
    source = Path(path)
    params = serialization.from_bytes(
        params_template,
        (source / "discriminator.msgpack").read_bytes(),
    )
    optimizer_state = serialization.from_bytes(
        optimizer_template,
        (source / "optimizer.msgpack").read_bytes(),
    )
    arrays = np.load(source / "state_arrays.npz")
    normalizer = RunningNormalizer(
        mean=jnp.asarray(arrays["normalizer_mean"]),
        var=jnp.asarray(arrays["normalizer_var"]),
        count=jnp.asarray(arrays["normalizer_count"]),
    )
    replay_buffer = ReplayBufferState(
        data=jnp.asarray(arrays["replay_data"]),
        index=jnp.asarray(arrays["replay_index"]),
        size=jnp.asarray(arrays["replay_size"]),
    )
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    return (
        AMPTrainState(
            params=params,
            optimizer_state=optimizer_state,
            normalizer=normalizer,
            replay_buffer=replay_buffer,
            step=int(arrays["step"]),
        ),
        metadata,
    )
