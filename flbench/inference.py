"""MCLMC sampling of the initial field with cosmology and biases fixed, with samples and sampler state kept on disk."""

import time
from pathlib import Path

import jax
import numpy as np
from blackjax.adaptation.mclmc_adaptation import MCLMCAdaptationState
from jax import grad, jit, tree, vmap
from jax import numpy as jnp
from jax import random as jr

from flbench.samplers import get_mclmc_run, get_mclmc_warmup
from flbench.utils import pdump, pload


def _run_files(out_dir):
    return sorted(Path(out_dir).glob('run_*.npz'), key=lambda path: int(path.stem.split('_')[1]))


def _timed(label, fn, *args):
    t0 = time.perf_counter()
    out = jax.block_until_ready(fn(*args))
    print(f'{label} ({time.perf_counter() - t0:.1f} s)', flush=True)
    return out


def sample_field(
    model,
    obs,
    cond,
    init,
    out_dir,
    n_warmup=256,
    desired_energy_var=1e-6,
    eval_per_ess=1e3,
    n_samples=128,
    thinning=64,
    chunk=16,
    n_runs=1,
    resume=False,
    seed=42,
):
    """
    Sample the initial field given obs. The warmup tunes the step size of each chain; all chains then use the median step
    size and L = 0.4 * eval_per_ess / 2 * step size (2 gradients per step). Burn-in is left to load_samples.

    Writes to out_dir:
    - warmup.npz: field and log density at the end of the warmup, tuned step size of each chain, and L
    - run_{i}.npz: init_field, real-space initial field at a=1, float32, (chains, samples, *mesh); logdensity, mse_per_dim
      (energy error) and n_evals, (chains, samples)
    - last_state.p: (sampler state, config, number of completed runs), after the warmup and after each run

    Parameters
    ----------
    cond : dict
        Base parameters held fixed (cosmology, biases).
    init : dict
        Sample-space positions with a leading chain axis, e.g. from anneal_init. Only used for timing when resuming.
    n_samples : int
        Samples per chain and run, thinning steps apart, computed in compiled calls of chunk samples.
    resume : bool
        Continue from last_state.p, without warmup, and append n_runs runs.

    Returns the total number of runs on disk.
    """
    if n_samples % chunk:
        raise ValueError(f'n_samples ({n_samples}) must be a multiple of chunk ({chunk})')
    out_dir = Path(out_dir)
    if not resume and _run_files(out_dir):
        raise FileExistsError(f'{out_dir} already holds runs: use resume=True or another directory')
    state, conf, n_done = pload(out_dir / 'last_state.p') if resume else (None, None, 0)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_chains = len(init['init_mesh_'])
    k_warm, k_run = jr.split(jr.fold_in(jr.key(seed), n_done))  # fresh keys for each continuation

    model_fn = model.model
    try:
        model.reset()
        cond_ = model.reparam(cond, inv=True)
        model.condition({'obs': obs} | cond, frombase=True)
        model.block()

        @jit
        @vmap
        def to_field(x):
            return jnp.fft.irfftn(model.reparam(cond_ | {'init_mesh_': x})['init_mesh'], s=tuple(model.mesh_shape))

        x0, grad_fn = tree.map(lambda x: x[0], init), jit(grad(model.logpdf))
        _timed('Gradient compiled', grad_fn, x0)
        t0 = time.perf_counter()
        for _ in range(3):
            jax.block_until_ready(grad_fn(x0))
        t_grad = (time.perf_counter() - t0) / 3
        n_grad = 2 * n_chains * ((not resume) * n_warmup + n_runs * n_samples * thinning)
        print(f'{n_grad} gradients at {t_grad:.2g} s: ~{n_grad * t_grad / 60:.1f} min, excluding compilation', flush=True)

        if not resume:
            warmup = vmap(get_mclmc_warmup(model.logpdf, n_steps=n_warmup, desired_energy_var=desired_energy_var))
            keys = jr.split(k_warm, n_chains)
            warmup = _timed('Warmup compiled', lambda: jit(warmup).lower(keys, init).compile())
            state, tuned = _timed('Warmup done', warmup, keys, init)
            step = jnp.median(tuned.step_size)
            if not (jnp.isfinite(step) and jnp.isfinite(state.logdensity).all()):
                raise FloatingPointError(f'warmup diverged: step sizes {tuned.step_size}, log densities {state.logdensity}')
            conf = MCLMCAdaptationState(0.4 * eval_per_ess / 2 * step, step, jnp.ones(x0['init_mesh_'].size, step.dtype))
            conf = tree.map(lambda x: jnp.broadcast_to(x, (n_chains, *x.shape)), conf)
            field = np.asarray(to_field(state.position['init_mesh_']), 'float32')
            info = {'logdensity': state.logdensity, 'step_size': tuned.step_size, 'L': conf.L[0]}
            np.savez(out_dir / 'warmup.npz', init_field=field, **info)
            pdump((*tree.map(np.asarray, (state, conf)), 0), out_dir / 'last_state.p')
        print(f'Step size {conf.step_size[0]:.3g}, L {conf.L[0]:.3g}', flush=True)

        run = vmap(get_mclmc_run(model.logpdf, chunk, thinning=thinning, progress_bar=False))
        run = _timed('Sampler compiled', lambda: jit(run).lower(jr.split(k_run, n_chains), state, conf).compile())
        for i_run in range(n_done + 1, n_done + n_runs + 1):
            chunks, t0 = [], time.perf_counter()
            for i in range(n_samples // chunk):
                k_run, key = jr.split(k_run)
                state, out = run(jr.split(key, n_chains), state, conf)
                logp = np.asarray(out['logdensity'])
                if not np.isfinite(logp).all():
                    raise FloatingPointError(f'chains diverged in run {i_run}; {out_dir} keeps the last completed run')
                pos = out.pop('init_mesh_')
                fields = np.stack([np.asarray(to_field(pos[:, j]), 'float32') for j in range(chunk)], 1)
                chunks.append({'init_field': fields} | {k: np.asarray(v) for k, v in out.items()})
                print(
                    f'run {i_run}: {(i + 1) * chunk}/{n_samples} samples ({(time.perf_counter() - t0) / 60:.1f} min), '
                    f'mean log density {logp[:, -1].mean():.6g}, energy MSE per dim {out["mse_per_dim"].mean():.1e}',
                    flush=True,
                )
            np.savez(out_dir / f'run_{i_run}.npz', **{k: np.concatenate([c[k] for c in chunks], 1) for k in chunks[0]})
            pdump((*tree.map(np.asarray, (state, conf)), i_run), out_dir / 'last_state.p')
    finally:
        model.model = model_fn  # leave the caller's conditioning and blocking as they were
    return len(_run_files(out_dir))


def load_samples(out_dir, n_burn=0):
    """Initial-field samples of all runs in out_dir, without the first n_burn of each chain: (chains, samples, *mesh)."""
    fields = []
    for path in _run_files(out_dir):
        with np.load(path) as run:
            fields.append(run['init_field'])
    if not fields:
        raise FileNotFoundError(f'no runs in {out_dir}')
    return np.concatenate(fields, 1)[:, n_burn:]
