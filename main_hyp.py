# section 2.4 Hyperelasticity

import jax
import jax.random as jrandom
import klax
from matplotlib import pyplot as plt
import time
from models import FFNN1D
import losses as tl
import jax.numpy as jnp

import hyperelasticity as dh
from model_2D import ICNN2D


def main_hyperelastic():
    key = jax.random.PRNGKey(123)

    # Data
    eps_all, sig_all = dh.get_all()
    (eps_train, sig_train), (eps_test, sig_test) = dh.get_train_test()
    eps_group, sig_group = dh.get_group_points()

    # reshape for NN input
    X_train = eps_train.reshape(-1, 1)
    X_test = eps_test.reshape(-1, 1)
    X_all = eps_all.reshape(-1, 1)

    # Model :reuse ICNN2D but treat y-component as dummy zeros
    model = ICNN2D(key=key)

    # introducing Loss fct (stress)
    def loss_fn(model, batch, batch_axis):
        x, sigma_true = batch
        z = jnp.squeeze(x, axis=-1)  # (N,)

        # scalar potential psi using ICNN2D
        def psi_scalar(lmbda):
            vec = jnp.stack([lmbda, 0.0])  # shape (2,)
            return jnp.squeeze(model(vec))  # scalar

        # stress σ(λ) = d(psi)/d(lambda)
        dpsi_dlambda = jax.grad(psi_scalar)  # maps scalar -> scalar
        sigma_pred = jax.vmap(dpsi_dlambda)(z)  # (N,)

        return jnp.mean((sigma_true - sigma_pred) ** 2)

    # interpolate useing the data
    model_interp, hist_interp = klax.fit(
        model,
        (X_all, sig_all),
        batch_size=len(X_all),
        steps=5000,
        loss_fn=loss_fn,
        key=key,
        history=klax.HistoryCallback(log_every=200),
    )

    # 5 random training data in different range
    model_extra, hist_extra = klax.fit(
        model,
        (X_train, sig_train),
        batch_size=len(X_train),
        steps=5000,
        loss_fn=loss_fn,
        key=jax.random.PRNGKey(42),
        history=klax.HistoryCallback(log_every=200),
    )


    def psi_scalar_interp(lmbda):
        return jnp.squeeze(model_interp(jnp.stack([lmbda, 0.0])))

    def psi_scalar_extra(lmbda):
        return jnp.squeeze(model_extra(jnp.stack([lmbda, 0.0])))

    sigma_pred_interp = jax.vmap(jax.grad(psi_scalar_interp))(eps_all)  # (N,)
    sigma_pred_extra = jax.vmap(jax.grad(psi_scalar_extra))(eps_all)  # (N,)

    # FFNN potential (Sobolev training)
    key_ff = jax.random.PRNGKey(777)
    ffnn = FFNN1D(key=key_ff, widths=(64, 64))


    def loss_fn_ff(model, batch, batch_axis):
        x, sigma_true = batch
        z = jnp.squeeze(x, axis=-1)  # (N,)

        # psi provided by FFNN1D directly from a 1D input
        def psi_scalar(lmbda):
            # model expects shape (1,) or scalar; both work because __call__ handles it
            return jnp.squeeze(model(lmbda))

        dpsi = jax.grad(psi_scalar)
        sigma_pred = jax.vmap(dpsi)(z)
        return jnp.mean((sigma_true - sigma_pred) ** 2)


    # fit on all data (interpolation)
    ffnn_interp, hist_ff_interp = klax.fit(
        ffnn,
        (X_all, sig_all),
        batch_size=len(X_all),
        steps=5000,
        loss_fn=loss_fn_ff,
        key=key_ff,
        history=klax.HistoryCallback(log_every=200),
    )

    # Fit on λ ≤ 5 (extrapolation)
    ffnn_extra, hist_ff_extra = klax.fit(
        ffnn,
        (X_train, sig_train),
        batch_size=len(X_train),
        steps=5000,
        loss_fn=loss_fn_ff,
        key=jax.random.PRNGKey(778),
        history=klax.HistoryCallback(log_every=200),
    )

    # Predictions for plotting
    psi_ff_interp = lambda l: jnp.squeeze(ffnn_interp(l))
    psi_ff_extra = lambda l: jnp.squeeze(ffnn_extra(l))
    sigma_ff_interp = jax.vmap(jax.grad(psi_ff_interp))(eps_all)
    sigma_ff_extra = jax.vmap(jax.grad(psi_ff_extra))(eps_all)

    # plots

    # ICNN vs FFNN (interpolation)
    plt.figure(figsize=(6, 4))
    plt.title("Hyperelasticity — Interpolation (All Data)")
    plt.plot(eps_all, sig_all, "k.", label="exp data")
    plt.plot(eps_all, sigma_pred_interp, "r-", label="ICNN (all)")
    plt.plot(eps_all, sigma_ff_interp, "b--", label="FFNN (all)")
    plt.xlabel("stretch λ");
    plt.ylabel("stress σ")
    plt.legend();
    plt.tight_layout();
    plt.show()

    # ICNN vs FFNN (extrapolation)
    plt.figure(figsize=(6, 4))
    plt.title("Hyperelasticity — Extrapolation (Train λ≤5)")
    plt.plot(eps_train, sig_train, "bo", label="train (λ≤5)")
    plt.plot(eps_test, sig_test, "ko", label="test (λ>5)")
    plt.plot(eps_all, sigma_pred_extra, "r-", label="ICNN pred")
    plt.plot(eps_all, sigma_ff_extra, "b--", label="FFNN pred")
    plt.xlabel("stretch λ");
    plt.ylabel("stress σ")
    plt.legend();
    plt.tight_layout();
    plt.show()


if __name__ == "__main__":
    main_hyperelastic()