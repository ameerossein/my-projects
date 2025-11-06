"""Model implementations."""

from typing import Callable
from jaxtyping import PRNGKeyArray
import klax
import jax
import jax.numpy as jnp
from jax.nn.initializers import he_normal
import equinox as eqx
import jax.random as jrandom
class NonNegLinear(eqx.Module):
    #Linear layer with non negative weights
    weight_raw: jax.Array
    bias: jax.Array

    def __init__(self, in_dim, out_dim, *, key):
        # initialize like usual (weights may be ±)
        w_init = he_normal()(key, (out_dim, in_dim))
        b_init = jnp.zeros((out_dim,))
        self.weight_raw = w_init
        self.bias = b_init

    def __call__(self, x):
        # make weights non-negative during forward pass
        W = jnp.abs(self.weight_raw)
        return jnp.dot(W, x) + self.bias

class Model(eqx.Module):
    # custom train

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
    #Build and return a model instance.
    return Model(key=key)

class ICNN(eqx.Module):
    #ICNN with non negative weights except of first layer
    layers: tuple
    activations: tuple

    def __init__(self, *, key: PRNGKeyArray):
        # Split keys for each layer
        keys = jax.random.split(key, 4)

        # hidden layers – standard linear and softplus sigma

        first = klax.nn.Linear("scalar", 16, weight_init=he_normal(), key=keys[0])
        second = NonNegLinear(16, 16, key=keys[1])
        third  = NonNegLinear(16, 16, key=keys[2])
        out = klax.nn.Linear(16, "scalar", weight_init=he_normal(), key=keys[3])

        self.layers = (first, second, third, out)

        self.activations = (
            jax.nn.softplus,
            jax.nn.softplus,
            jax.nn.softplus,
            lambda x: x,
        )

    def __call__(self, x):
        for layer, act in zip(self.layers, self.activations):
            x = act(layer(x))
        return x.squeeze()

def build_icnn(*, key: PRNGKeyArray):
    # get the ICNN model
    return ICNN(key=key)

