"""Annealed initialisation of field-level chains."""

import time

import numpy as np
from jax import grad, jit, lax, tree
from jax import numpy as jnp


def anneal_init(
    model,
    obs,
    cond,
    init,
    n_anneal=256,
    n_ramp=256,
    n_final=256,
    r_max=8.0,
    r_min=0.4,
    lr=0.05,
    lr_final=0.1,
    chi2_stop=1.0,
    return_hist=False,
):
    """
    Coarse-to-fine starting points for the sampler: Adam ascent of model.smoothed_logpdf, with the residual smoothed on a
    radius going from r_max to r_min [cells] (geometric, n_anneal steps), then to 0 (linear, n_ramp steps), then on the
    exact posterior with step size lr * lr_final (n_final steps). Large scales are fitted first, so that misfit small scales
    do not drag their amplitude down; the ramp makes chi^2 fall gradually, so that the stop lands close to its threshold.

    Each chain stops at the first step with exact chi^2 per cell <= chi2_stop: going on towards the MAP would shrink the
    small scales and inflate the large ones.

    Parameters
    ----------
    cond : dict
        Base parameters held fixed (cosmology, biases).
    init : dict
        Sample-space positions with a leading chain axis. Chains are optimised independently, in sequence.
    return_hist : bool
        Also return chi^2 per cell before each step, (chains, steps), constant once a chain has stopped.
    """
    cell = np.min(model.cell_shape)
    radii = np.concatenate(
        [
            np.geomspace(r_max * cell, r_min * cell, n_anneal),
            np.linspace(r_min * cell, 0.0, n_ramp + 1)[1:],
            np.zeros(n_final),
        ]
    )
    lrs = np.where(np.arange(len(radii)) < n_anneal + n_ramp, lr, lr * lr_final)
    schedule = jnp.asarray(radii), jnp.asarray(lrs), jnp.arange(1, len(radii) + 1)

    def update(carry, inp):
        x, m, v, *_ = carry
        r, lr_i, i = inp
        g, chi2 = grad(model.smoothed_logpdf, has_aux=True)(x, r)
        done = chi2 <= chi2_stop
        m = tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        v = tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, v, g)

        def ascend(x, m, v):
            dx = lr_i * m / (1 - 0.9**i) / ((v / (1 - 0.999**i)) ** 0.5 + 1e-8)
            return jnp.where(done, x, x + dx).astype(x.dtype)

        return tree.map(ascend, x, m, v), m, v, done, chi2

    def step(carry, inp):
        carry = lax.cond(carry[3], lambda carry, _: carry, update, carry, inp)  # no gradient once stopped
        return carry, carry[3:]

    @jit
    def run(x):
        zeros = tree.map(jnp.zeros_like, x)
        (x, *_), (done, chi2) = lax.scan(step, (x, zeros, zeros, False, jnp.inf), schedule)
        return x, done, chi2

    t0, model_fn = time.perf_counter(), model.model
    try:
        model.reset()
        model.condition({'obs': obs} | cond, frombase=True)
        out, done, hist = lax.map(run, init)
    finally:
        model.model = model_fn  # leave the caller's conditioning and blocking as they were
    done, hist = np.asarray(done), np.asarray(hist)
    stops = [f'stopped at step {d.argmax()}' if d.any() else f'NOT stopped after {len(d)} steps' for d in done]
    print(
        f'Annealed initialisation ({time.perf_counter() - t0:.0f} s): '
        + ', '.join(f'{s} (chi^2/cell {h[-1]:.4f})' for s, h in zip(stops, hist)),
        flush=True,
    )
    return (out, hist) if return_hist else out
