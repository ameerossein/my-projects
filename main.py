"""Main example script."""

import datetime

import jax
import jax.random as jrandom
import klax
from matplotlib import pyplot as plt
import time

import losses as tl
import data as td
import ICNN_model as tm
#import models as tm

now = datetime.datetime.now


def main():
    # Create random key for reproducible weight initialization, and
    # batch splits. The call to `time.time_ns()` may be replaced with
    # a constant seed if exactly reproductible results ought to be
    # produced.
    key = jrandom.PRNGKey(time.time_ns())
    keys = jrandom.split(key, 2)

    # Build model instance
    model = tm.build(key=keys[0])
    print(model)

    # Load data
    x, y, x_cal, y_cal = td.bathtub()

    # Calibrate model
    t1 = now()
    print(t1)

    model, history = klax.fit(
        model,
        (x_cal, y_cal),
        batch_size=32,
        steps=2000,
        #steps=10000,
        loss_fn=tl.MSE(),
        history=klax.HistoryCallback(log_every=1),
        key=keys[1],
    )

    t2 = now()
    print("it took", t2 - t1, "(sec) to calibrate the model")

    history.plot()

    # Evaluation
    # First the model need to be finalized to unwrap and apply all
    # wrappers and constraints (if present).
    model_ = klax.finalize(model)

    plt.figure(2)
    plt.scatter(x_cal[::10], y_cal[::10], c="green", label="calibration data")
    plt.plot(x, y, c="black", linestyle="--", label="bathtub function")
    plt.plot(x, jax.vmap(model_)(x), label="model", color="red")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()

import jax.numpy as jnp
from model_2D import Model2D, ICNN2D


def train_model(model, x, y, key, steps=2000):
    model, history = klax.fit(
        model,
        (x, y),
        batch_size=64,
        steps=steps,
        loss_fn=tl.MSE(),
        history=klax.HistoryCallback(log_every=500),
        key=key,
    )
    model = klax.finalize(model)
    y_pred = jax.vmap(model)(x)
    mse = float(jnp.mean((y - y_pred) ** 2))
    return model, y_pred, mse


def main():
    key = jrandom.PRNGKey(0)
    xy = td.generate_2D_grid()
    f1_vals = td.f1(xy)
    f2_vals = td.f2(xy)

    # FFNN vs ICNN
    key_ffnn, key_icnn, k1, k2, k3, k4 = jrandom.split(key, 6)
    ffnn = Model2D(key=key_ffnn)
    icnn = ICNN2D(key=key_icnn)

    # f1 training
    ffnn_f1, y_pred_f1, mse_f1 = train_model(ffnn, xy, f1_vals, k1)
    icnn_f1, y_pred_icnn_f1, mse_icnn_f1 = train_model(icnn, xy, f1_vals, k2)
    print(f"f1: FFNN MSE={mse_f1:.5f}, ICNN MSE={mse_icnn_f1:.5f}")

    # f2 training
    ffnn_f2, y_pred_f2, mse_f2 = train_model(ffnn, xy, f2_vals, k3)
    icnn_f2, y_pred_icnn_f2, mse_icnn_f2 = train_model(icnn, xy, f2_vals, k4)
    print(f"f2: FFNN MSE={mse_f2:.5f}, ICNN MSE={mse_icnn_f2:.5f}")

    # pöot f1 and f2
    plt.figure()
    plt.title("f2(x, y): FFNN vs ICNN")
    plt.scatter(xy[:, 0], xy[:, 1], c=y_pred_f2.squeeze(), cmap="coolwarm", label="FFNN")
    plt.colorbar(label="Prediction (FFNN)")
    plt.show()

    plt.figure()
    plt.scatter(xy[:, 0], xy[:, 1], c=y_pred_icnn_f2.squeeze(), cmap="coolwarm", label="ICNN")
    plt.colorbar(label="Prediction (ICNN)")
    plt.show()

    plt.figure()
    plt.title("f1(x, y): FFNN vs ICNN")
    plt.scatter(xy[:, 0], xy[:, 1], c=y_pred_f1.squeeze(), cmap="coolwarm", label="FFNN")
    plt.colorbar(label="Prediction (FFNN)")
    plt.show()

    plt.figure()
    plt.scatter(xy[:, 0], xy[:, 1], c=y_pred_icnn_f1.squeeze(), cmap="coolwarm", label="ICNN")
    plt.colorbar(label="Prediction (ICNN)")
    plt.show()


if __name__ == "__main__":
    main()

# section 2.3: Sobolev training for f2
import jax.numpy as jnp
from model_2D import ICNN2D, Model2D

def _report(name, model, xy, y_true, g_true=None):
    model_f = klax.finalize(model)
    y_pred = jax.vmap(model_f)(xy)
    val_mse = float(jnp.mean((y_true - y_pred) ** 2))

    msg = f"[{name}] value MSE = {val_mse:.6f}"
    if g_true is not None:
        grad_fn = jax.vmap(jax.grad(lambda z: jnp.squeeze(model_f(z))))
        g_pred = grad_fn(xy)
        grad_mse = float(jnp.mean((g_true - g_pred) ** 2))
        msg += f", grad MSE = {grad_mse:.6f}"
    print(msg)
    return y_pred

def main_sobolev():
    key = jrandom.PRNGKey(23)

    # grid + targets
    xy = td.generate_2D_grid()      # (N,2)
    y_f2 = td.f2(xy)                # (N,1)
    g_f2 = td.grad_f2(xy)           # (N,2)

    # new ICNN models to compare
    k_icnn_val, k_icnn_both, k_icnn_grad = jrandom.split(key, 3)
    icnn_val  = ICNN2D(key=k_icnn_val)
    icnn_both = ICNN2D(key=k_icnn_both)
    icnn_grad = ICNN2D(key=k_icnn_grad)

    # values only
    icnn_val, hist_val = klax.fit(
        icnn_val,
        (xy, y_f2),
        batch_size=128,
        steps=2000,
        loss_fn=tl.MSEValue(),                       # value-only loss
        history=klax.HistoryCallback(log_every=200),
        key=jrandom.PRNGKey(1),
    )
    y_pred_val = _report("ICNN value-only", icnn_val, xy, y_f2, g_f2)

    # values + gradients
    icnn_both, hist_both = klax.fit(
        icnn_both,
        (xy, (y_f2, g_f2)),
        batch_size=128,
        steps=2000,
        loss_fn=tl.MSEValuePlusGrad(w_val=1.0, w_grad=1.0),
        history=klax.HistoryCallback(log_every=200),
        key=jrandom.PRNGKey(2),
    )
    y_pred_both = _report("ICNN value+grad", icnn_both, xy, y_f2, g_f2)

    # gradients only
    icnn_grad, hist_grad = klax.fit(
        icnn_grad,
        (xy, g_f2),
        batch_size=128,
        steps=2000,
        loss_fn=tl.MSEGrad(),
        history=klax.HistoryCallback(log_every=200),
        key=jrandom.PRNGKey(3),
    )
    y_pred_grad = _report("ICNN grad-only", icnn_grad, xy, y_f2, g_f2)

    # plot 3 different strategies
    plt.figure()
    plt.title("f2 — ICNN value-only")
    plt.scatter(xy[:, 0], xy[:, 1], c=y_pred_val.squeeze(), cmap="coolwarm", s=20)
    plt.colorbar()
    plt.show()

    plt.figure()
    plt.title("f2 — ICNN value+grad")
    plt.scatter(xy[:, 0], xy[:, 1], c=y_pred_both.squeeze(), cmap="coolwarm", s=20)
    plt.colorbar()
    plt.show()

    plt.figure()
    plt.title("f2 — ICNN grad-only")
    plt.scatter(xy[:, 0], xy[:, 1], c=y_pred_grad.squeeze(), cmap="coolwarm", s=20)
    plt.colorbar()
    plt.show()

if __name__ == "__main__":
    main_sobolev()

