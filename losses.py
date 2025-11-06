"""Implementations of objective functions."""

import jax
import jax.numpy as jnp
import klax


class MSE(klax.Loss):
    """Reimplementation of `klax.MSE` loss function."""

    def __call__(self, model, batch, batch_axis):
        x, y = batch
        y_pred = jax.vmap(model)(x)
        return jnp.mean(jnp.square(y - y_pred))

#  Sobolev losses for

import jax
import jax.numpy as jnp
import klax

def _scalar_forward(model, xi):
    #Ensure scalar output for grad; squeezes any trailing dims.
    yi = model(xi)
    return jnp.squeeze(yi)  # shape () for grad

class MSEValue(klax.Loss):
    #MSE on function values: E[ ||f(x) - y||^2 ].
    def __call__(self, model, batch, batch_axis):
        x, y_true = batch
        y_pred = jax.vmap(model)(x)
        return jnp.mean((y_true - y_pred) ** 2)

class MSEGrad(klax.Loss):
    # MSE on input-gradients: E[ ||∇f(x) - g||^2 ]
    def __call__(self, model, batch, batch_axis):
        x, g_true = batch
        grad_fn = jax.vmap(jax.grad(lambda z: _scalar_forward(model, z)))
        g_pred = grad_fn(x)  # shape (N, 2)
        return jnp.mean((g_true - g_pred) ** 2)

class MSEValuePlusGrad(klax.Loss):
    # weighted MSE on values + gradients
    def __init__(self, w_val: float = 1.0, w_grad: float = 1.0):
        self.w_val = w_val
        self.w_grad = w_grad

    def __call__(self, model, batch, batch_axis):
        x, targets = batch
        y_true, g_true = targets

        # values
        y_pred = jax.vmap(model)(x)
        val_loss = jnp.mean((y_true - y_pred) ** 2)

        # gradients wrt inputs
        grad_fn = jax.vmap(jax.grad(lambda z: _scalar_forward(model, z)))
        g_pred = grad_fn(x)
        grad_loss = jnp.mean((g_true - g_pred) ** 2)

        return self.w_val * val_loss + self.w_grad * grad_loss
