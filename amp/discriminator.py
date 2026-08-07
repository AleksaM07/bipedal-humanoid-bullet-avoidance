"""AMP discriminator network."""

from __future__ import annotations

from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class AMPDiscriminatorConfig:
    """MLP discriminator configuration."""

    hidden_layer_sizes: tuple[int, ...] = (256, 128)
    activation: str = "tanh"


class AMPDiscriminator(nn.Module):
    """Small MLP returning logits for expert-vs-policy classification."""

    config: AMPDiscriminatorConfig

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        activation = nn.tanh if self.config.activation == "tanh" else nn.relu
        y = x
        for width in self.config.hidden_layer_sizes:
            y = nn.Dense(width)(y)
            y = activation(y)
        return nn.Dense(1)(y).squeeze(-1)


def init_discriminator(
    rng: jax.Array,
    input_dim: int,
    config: AMPDiscriminatorConfig,
) -> tuple[AMPDiscriminator, dict]:
    """Initialize discriminator module and parameters."""
    model = AMPDiscriminator(config)
    dummy = jnp.zeros((1, input_dim), dtype=jnp.float32)
    params = model.init(rng, dummy)
    return model, params
