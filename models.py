"""Model implementations."""

from typing import Callable

import equinox as eqx
import jax
from jax.nn.initializers import he_normal
from jaxtyping import PRNGKeyArray
import klax


class Model(eqx.Module):
    """A custom trainable `equinox.Module`."""

    layers: tuple[Callable, ...]
    activations: tuple[Callable, ...]

    def __init__(self, *, key: PRNGKeyArray):
        self.layers = (
            klax.nn.Linear("scalar", 16, weight_init=he_normal(), key=key),
            klax.nn.Linear(16, 16, weight_init=he_normal(), key=key),
            klax.nn.Linear(16, 16, weight_init=he_normal(), key=key),
            klax.nn.Linear(16, "scalar", weight_init=he_normal(), key=key),
        )

        self.activations = (
            jax.nn.softplus,
            jax.nn.softplus,
            jax.nn.softplus,
            lambda x: x,
        )

    def __call__(self, x):
        for layer, activation in zip(self.layers, self.activations):
            x = activation(layer(x))
        return x


def build(*, key: PRNGKeyArray):
    """Build and return a model instance."""
    return Model(key=key)

# 1D FFNN
import equinox as eqx
import jax
import jax.numpy as jnp
from typing import Sequence

class FFNN1D(eqx.Module):
    layers: list

    def __init__(self, key: jax.Array, widths: Sequence[int] = (64, 64)):
        keys = jax.random.split(key, len(widths) + 1)
        self.layers = []
        in_dim = 1
        for i, w in enumerate(widths):
            self.layers.append(eqx.nn.Linear(in_dim, w, key=keys[i]))
            in_dim = w
        self.layers.append(eqx.nn.Linear(in_dim, 1, key=keys[-1]))

    def __call__(self, x: jax.Array) -> jax.Array:
        # x expected shape (1,) or (1,1); make it (1,)
        x = jnp.squeeze(x, axis=-1) if x.ndim == 2 else x
        if x.ndim == 0:
            x = x[None]  # (1,)
        h = x  # (1,)
        for layer in self.layers[:-1]:
            h = jax.nn.tanh(layer(h))
        y = self.layers[-1](h)  # (1,)
        return jnp.squeeze(y)   # scalar ψ(λ)

