# -------------------------------------------------------------------------
# Task 2.1 – Data generation for 2D functions
# -------------------------------------------------------------------------
import jax.numpy as jnp

def generate_2D_grid(num: int = 20, start: float = -4.0, end: float = 4.0):
    """
    A 2D grid.
    """
    x = jnp.linspace(start, end, num)
    y = jnp.linspace(start, end, num)
    X, Y = jnp.meshgrid(x, y)
    xy = jnp.stack([X.flatten(), Y.flatten()], axis=1)
    return xy


def f1(xy):
    x, y = xy[:, 0], xy[:, 1]
    return (x**2 - y**2).reshape(-1, 1)


def f2(xy):
    x, y = xy[:, 0], xy[:, 1]
    return (x**2 + 0.5 * y**2).reshape(-1, 1)


def grad_f2(xy):
    x, y = xy[:, 0], xy[:, 1]
    return jnp.stack([2 * x, y], axis=1)
