from typing import Callable

import equinox as eqx
import jax
from jax.nn.initializers import he_normal
from jaxtyping import PRNGKeyArray
import klax
import jax.random as jrandom
# models_2d.py
from ICNN_model import NonNegLinear


# FFNN for 2D input
class Model2D(eqx.Module):

    layers: tuple
    activations: tuple

    def __init__(self, *, key: PRNGKeyArray):
        keys = jrandom.split(key, 4)

        self.layers = (
            klax.nn.Linear(2, 16, weight_init=he_normal(), key=keys[0]),
            klax.nn.Linear(16, 16, weight_init=he_normal(), key=keys[1]),
            klax.nn.Linear(16, 16, weight_init=he_normal(), key=keys[2]),
            klax.nn.Linear(16, 1, weight_init=he_normal(), key=keys[3]),
        )

        self.activations = (
            jax.nn.softplus,
            jax.nn.softplus,
            jax.nn.softplus,
            lambda x: x,
        )

    def __call__(self, x):
        for layer, act in zip(self.layers, self.activations):
            x = act(layer(x))
        return x

def build_2d(*, key: PRNGKeyArray):
    """Return a 2D FFNN model instance."""
    return Model2D(key=key)

# 2D ICNN
class ICNN2D(eqx.Module):
    """ICNN mapping R² → R with non-negative weights in hidden/output layers."""

    layers: tuple
    activations: tuple

    def __init__(self, *, key: PRNGKeyArray):
        keys = jrandom.split(key, 4)

        first = klax.nn.Linear(2, 8, weight_init=he_normal(), key=keys[0])
        second = NonNegLinear(8, 8, key=keys[1])
        third  = NonNegLinear(8, 8, key=keys[2])
        out = NonNegLinear(8, 1, key=keys[3])

        self.layers = (first, second, third, out)
        self.activations = (
            jax.nn.softplus,
            jax.nn.softplus,
            jax.nn.softplus,
            lambda x: x,  # linear output
        )

    def __call__(self, x):
        for layer, act in zip(self.layers, self.activations):
            x = act(layer(x))
        return x

