"""Data generation for task 1."""

import numpy as np


def bathtub():
    """Generate data for a bathtub function."""
    x = np.linspace(1, 10, 450)
    y = np.concatenate(
        [
            np.square(x[0:150] - 4) + 1,
            1 + 0.1 * np.sin(np.linspace(0, 3.14, 90)),
            np.ones(60),
            np.square(x[300:450] - 7) + 1,
        ]
    )

    x = x / 10.0
    y = y / 10.0

    x_cal = np.concatenate([x[0:240], x[330:420]])
    y_cal = np.concatenate([y[0:240], y[330:420]])

    return x, y, x_cal, y_cal

import jax.numpy as jnp

def generate_2D_grid(num: int = 20, start: float = -4.0, end: float = 4.0):

    # 2D grid data

    x = jnp.linspace(start, end, num)
    y = jnp.linspace(start, end, num)
    X, Y = jnp.meshgrid(x, y)
    xy = jnp.stack([X.flatten(), Y.flatten()], axis=1)
    return xy

    # introducing f1 and f2

def f1(xy):
    x, y = xy[:, 0], xy[:, 1]
    return (x**2 - y**2).reshape(-1, 1)


def f2(xy):
    x, y = xy[:, 0], xy[:, 1]
    return (x**2 + 0.5 * y**2).reshape(-1, 1)


def grad_f2(xy):
    x, y = xy[:, 0], xy[:, 1]
    return jnp.stack([2 * x, y], axis=1)