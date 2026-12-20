"""T1: recover a known initial field from self-specified data (docs/plans/roadmap.md), with cosmology and biases fixed.

Annealed start from Kaiser draws, MCLMC sampling, then the field criteria. Writes to the output directory the runs (see
flbench.inference), truth.npz, config.json, metrics.json, and result.png, trace.png, ess.png, residual.png.

Usage: python scripts/paper_test.py [--smoke] [--resume] [--n-runs N] [--plots-only] [--data-seed S] [--out DIR]
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
# These XLA passes take minutes on the nested MCLMC loops (docs/KNOWLEDGE.md)
os.environ.setdefault('XLA_FLAGS', '--xla_disable_hlo_passes=constant_folding,simplify-while-loops')
import jax
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from jax import numpy as jnp
from jax import random as jr
from matplotlib.colors import LinearSegmentedColormap

from flbench.anneal import anneal_init
from flbench.diagnostics import bin_stats, check_criteria, mode_ess, residual_power
from flbench.inference import load_samples, sample_field
from flbench.model import FieldLevelModel, default_config

jax.config.update('jax_enable_x64', True)  # float32 rounding alone exceeds the energy-error target at 64^3

ROOT = Path(__file__).resolve().parents[1]
COND = {'Omega_m': 0.3111, 'sigma8': 0.8102, 'b1': 1.0, 'b2': 0.0, 'bs2': 0.0, 'bn2': 0.0}
SETUP = {'a_obs': 0.5, 'lpt_order': 1, 'gxy_density': 1e-3}  # RSD along z is the default
FULL = {'mesh': 64, 'box': 640.0, 'n_chains': 4, 'n_warmup': 256, 'n_samples': 128, 'thinning': 64, 'chunk': 16}
SMOKE = {'mesh': 16, 'box': 160.0, 'n_chains': 2, 'n_warmup': 16, 'n_samples': 32, 'thinning': 2, 'chunk': 16}
INIT_SEED, BURN = 1, 1 / 8
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e1e0d9'
COLORS = ['#257de0', '#f47230', '#1a9e77', '#8a5fd0']


def build_model(conf):
    mesh, box = 3 * (conf['mesh'],), 3 * (conf['box'],)
    return FieldLevelModel(**default_config | SETUP | {'mesh_shape': mesh, 'box_shape': box})


def real(meshk, conf):
    return np.fft.irfftn(np.asarray(meshk), s=3 * (conf['mesh'],), axes=(0, 1, 2))


def git_state():
    def git(*args):
        return subprocess.run(['git', *args], check=False, cwd=ROOT, capture_output=True, text=True).stdout.rstrip()

    return {'git_commit': git('rev-parse', 'HEAD'), 'git_modified': git('status', '--porcelain').splitlines()}


def sample(out, conf, n_runs, resume, data_seed):
    """Generate the data, anneal, sample, and record the settings in config.json."""
    path, t0 = out / 'config.json', time.perf_counter()
    if resume:
        saved = json.loads(path.read_text())
        if (saved['config'], saved['data_seed']) != (conf, data_seed):
            raise ValueError(f'{out} was made with data seed {saved["data_seed"]} and {saved["config"]}')
    elif list(out.glob('run_*.npz')):
        raise FileExistsError(f'{out} already holds runs: use --resume, --plots-only or another --out')
    model = build_model(conf)
    data = model.predict(data_seed, samples=COND, hide_base=False, hide_det=False, hide_samp=False, frombase=True)
    draws = jax.vmap(lambda key: model.kaiser_post(key, data['obs'] - 1))(jr.split(jr.key(INIT_SEED), conf['n_chains']))
    init = {'init_mesh_': draws['init_mesh_']}
    if not resume:
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / 'truth.npz', true=real(data['init_mesh'], conf), obs=np.asarray(data['obs']))
        init, hist = anneal_init(model, data['obs'], COND, init, return_hist=True)
        stops = [int((h <= 1).argmax()) if (h <= 1).any() else None for h in hist]
        saved = {'config': conf, 'setup': SETUP, 'cond': COND, 'data_seed': data_seed, 'init_seed': INIT_SEED}
        saved |= {'anneal_stop_step': stops, 'anneal_chi2': hist[:, -1].tolist(), 'sessions': []}
    session = git_state() | {'runs_on_disk': None, 'run_time_s': None}  # filled in on completion
    saved['sessions'].append(session)
    path.write_text(json.dumps(saved, indent=1))
    kwargs = {k: conf[k] for k in ('n_warmup', 'n_samples', 'thinning', 'chunk')}
    n_total = sample_field(model, data['obs'], COND, init, out, n_runs=n_runs, resume=resume, **kwargs)
    session |= {'runs_on_disk': n_total, 'run_time_s': round(time.perf_counter() - t0, 1)}
    path.write_text(json.dumps(saved, indent=1))


def evaluate(out, conf):
    """Criteria on the saved runs, and what the figures need."""
    model, samples = build_model(conf), load_samples(out)
    with np.load(out / 'truth.npz') as f:
        true, obs = f['true'], f['obs']

    @jax.jit
    def predict(field):
        return model.predict(0, samples=COND | {'init_mesh': jnp.fft.rfftn(field)}, hide_det=False, frombase=True)['gxy_mesh']

    n_burn, box, noise_var = round(samples.shape[1] * BURN), 3 * (conf['box'],), 1 / float(model.gxy_count)
    kept = samples[:, n_burn:]
    preds = np.stack([[np.asarray(predict(f.astype(float)), 'float32') for f in chain] for chain in kept])
    metrics = check_criteria(kept, true, box, conf['thinning'], obs=obs, preds=preds, noise_var=noise_var)
    with np.load(out / 'warmup.npz') as f:
        tuned = {'step_size': f['step_size'].tolist(), 'L': float(f['L'])}
    saved = json.loads((out / 'config.json').read_text())
    info = {'n_burn': n_burn, 'n_samples_kept': kept.shape[1], 'warmup': tuned}
    metrics = {'criteria': metrics, **info, **saved, 'run_time_s': sum(s['run_time_s'] or 0 for s in saved['sessions'])}
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=1, allow_nan=False))
    tau, ess = mode_ess(kept, box, conf['thinning'])
    return {
        'metrics': metrics['criteria'],
        'n_burn': n_burn,
        'true': true,
        'samples': kept,
        'stats': bin_stats(kept, true, box),
        'trace': bin_stats(samples, true, box)['T'],
        'residual': residual_power(obs, preds, noise_var, box),
        'tau': tau,
        'ess': ess,
    }


def new_figure(title, *shape, **kwargs):
    fig, axes = plt.subplots(*shape, layout='constrained', **kwargs)
    fig.suptitle(title, x=0.01, ha='left', fontsize=12)
    return fig, axes


def plot_result(d, conf, path):
    box, mesh, stats, k = conf['box'], conf['mesh'], d['stats'], d['stats']['k']
    fig, axes = new_figure('Initial field scaled to z = 0. Maps: one-cell slice, smoothed on one cell', 2, 3, figsize=(16, 9.5))
    kvec = np.meshgrid(*3 * [2 * np.pi * np.fft.fftfreq(mesh, box / mesh)], indexing='ij')
    smooth = np.exp(-((box / mesh) ** 2) / 2 * sum(ki**2 for ki in kvec))
    mean = d['samples'].mean((0, 1), dtype=float)
    cmap = LinearSegmentedColormap.from_list('div', ['#184f95', '#2a78d6', '#f0efec', '#e34948', '#8f2221'])
    fields = {'Truth': d['true'], 'Posterior mean': mean, 'One sample (chain 1, last)': d['samples'][0, -1]}
    slabs = [np.fft.ifftn(np.fft.fftn(f) * smooth).real[:, 0].T for f in fields.values()]
    vmax = 2.5 * slabs[0].std()
    for ax, title, slab in zip(axes[0], fields, slabs):
        im = ax.imshow(slab, origin='lower', extent=(0, box, 0, box), cmap=cmap, vmin=-vmax, vmax=vmax)
        ax.set(title=f'{title} (rms {slab.std():.2f})', xlabel='x [Mpc/h]')
    axes[0, 0].set_ylabel('z (line of sight) [Mpc/h]')
    fig.colorbar(im, ax=axes[0], label=r'$\delta_L$', extend='both', pad=0.01)

    pow_true = residual_power(d['true'], np.zeros_like(d['true']), 1.0, 3 * (box,))['q'] * (box / mesh) ** 3  # P(k) of the truth
    curves = {
        'P(k) [(Mpc/h)³]': (pow_true * stats['T'] ** 2, pow_true * stats['T_mean'] ** 2, pow_true, 'truth'),
        'Amplitude vs truth, T(k)': (stats['T'], stats['T_mean'], np.ones_like(k), None),
        'Correlation with truth, r(k)': (stats['r'], stats['r_mean'], stats['r_mean'] ** 2, 'r(mean)², expected for samples'),
    }
    for ax, (title, (samp, avg, ref, label)) in zip(axes[1], curves.items()):
        samp = samp.reshape(-1, len(k))
        ax.fill_between(k, *np.percentile(samp, [2.5, 97.5], 0), color=COLORS[0], alpha=0.25, lw=0, label='samples, 95%')
        ax.plot(k, samp.mean(0), color=COLORS[0], lw=2, label='samples, average')
        ax.plot(k, avg, color=COLORS[1], lw=2, label='posterior mean field')
        ax.plot(k, ref, color=INK, lw=1.5, ls='--', label=label)
        ax.axvline(np.pi * mesh / box / 2, color=GRID, lw=1, zorder=0)
        ax.set(title=title, xlabel='k [h/Mpc]')
        ax.legend(frameon=False, fontsize=9)
    axes[1, 0].set_yscale('log')
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_trace(d, conf, path):
    k, trace = d['stats']['k'], d['trace']
    fig, axes = new_figure('T of each sample in the four lowest k bins (grey: burn-in)', 1, 4, figsize=(19, 4.2))
    steps = np.arange(1, trace.shape[1] + 1) * conf['thinning']
    for i, ax in enumerate(axes):
        if i < len(k):
            for j, chain in enumerate(trace):
                ax.plot(steps, chain[:, i], color=COLORS[j], lw=1.5, label=f'chain {j + 1}')
            ax.set(title=f'k = {k[i]:.3f} h/Mpc', xlabel='sampler step after warmup')
            ax.axhline(1, color=INK, lw=1.2, ls='--')
            ax.axvspan(0, (d['n_burn'] + 0.5) * conf['thinning'], color=GRID, zorder=0)
    axes[0].set_ylabel('T')
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_ess(d, conf, path):
    k, crit = d['stats']['k'], d['metrics']['C-ESS']
    fig, axes = new_figure('Mixing, median over modes', 1, 2, figsize=(11, 4.2))
    for ax, y, ref, label, title in (
        (axes[0], d['tau'], conf['thinning'], 'thinning (floor)', 'Autocorrelation time [steps]'),
        (axes[1], d['ess'], crit['threshold'], 'required', 'Effective sample size, all chains'),
    ):
        ax.plot(k, y, 'o-', color=COLORS[0], lw=2, ms=5)
        ax.axhline(ref, color=INK, lw=1.2, ls='--', label=label)
        ax.axvline(np.pi * conf['mesh'] / conf['box'] / 2, color=GRID, lw=1, zorder=0)
        ax.set(title=title, xlabel='k [h/Mpc]', yscale='log')
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_residual(d, conf, path):
    crit, res = d['metrics']['C-chi'], d['residual']
    fig, axes = new_figure('Power of data - model over noise power (C-chi)', 1, 2, figsize=(11, 4.2))
    panels = (
        (axes[0], res['k'], res['q'], 'k [h/Mpc]', 'Per bin'),
        (axes[1], res['radii'], res['q_smooth'], 'Gaussian smoothing R [Mpc/h]', 'Smoothed, k < k_max'),
    )
    for ax, x, q, xlabel, title in panels:
        for j, chain in enumerate(q):
            ax.plot(x, chain.mean(0), color=COLORS[j], lw=1.2, alpha=0.7, label=f'chain {j + 1}')
        ax.plot(x, q.mean((0, 1)), 'o-', color=INK, lw=2, ms=4, label='all chains')
        ax.axhline(1, color=MUTED, lw=1, ls='--')
        ax.set(title=title, xlabel=xlabel)
    tol = np.array(crit['threshold'])
    axes[0].fill_between(d['metrics']['k'], 1 - tol, 1 + tol, color=GRID, zorder=0, label='tolerance')
    tol = np.array(crit['smooth_threshold'])
    axes[1].fill_between(res['radii'], 1 - tol, 1 + tol, color=GRID, zorder=0)
    axes[0].legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, help='output directory (default outputs/paper_test[_smoke][_seedS])')
    parser.add_argument('--smoke', action='store_true', help='16^3, 2 chains, 64 steps: checks the pipeline, not the criteria')
    parser.add_argument('--resume', action='store_true', help='continue from the saved state and append runs')
    parser.add_argument('--n-runs', type=int, default=1, help='runs of 128 samples per chain to add')
    parser.add_argument('--data-seed', type=int, default=0, help='seed of the true field and noise')
    parser.add_argument('--plots-only', action='store_true', help='metrics.json and figures from the saved runs')
    args = parser.parse_args()
    if args.n_runs < 1:
        parser.error('--n-runs must be at least 1')
    conf = SMOKE if args.smoke else FULL
    name = 'paper_test' + args.smoke * '_smoke' + (f'_seed{args.data_seed}' if args.data_seed else '')
    out = args.out or ROOT / 'outputs' / name
    if args.plots_only:
        conf = json.loads((out / 'config.json').read_text())['config']
    else:
        sample(out, conf, args.n_runs, args.resume, args.data_seed)
    d = evaluate(out, conf)
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left'})
    plt.rcParams.update({'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED})
    for name, plot in {'result': plot_result, 'trace': plot_trace, 'ess': plot_ess, 'residual': plot_residual}.items():
        plot(d, conf, out / f'{name}.png')
    for name, crit in d['metrics'].items():
        if name.startswith('C-'):
            print(f'{name:6s} {"pass" if crit["passed"] else "FAIL"}')
    print(f'{"All criteria pass" if d["metrics"]["passed"] else "Not all criteria pass"}: {out / "metrics.json"}')


if __name__ == '__main__':
    main()
