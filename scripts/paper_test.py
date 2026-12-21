"""T1: recover a known initial field from self-specified data (docs/plans/roadmap.md), with cosmology and biases fixed.

Annealed start from Kaiser draws (or, with --init kaiser, the Kaiser draws themselves), MCLMC sampling, then the field
criteria. --init-from DIR starts instead from the last state of the runs in DIR, with a new warmup (step size re-tuned).
Writes to the output directory the runs (see flbench.inference), truth.npz, config.json, metrics.json, and
result.png, trace.png, ess.png, residual.png. --compare DIR DIR writes comparison.json and comparison.png for two runs on the
same data (to --out, or the second directory): split-Rhat of T over the chains of both.

Usage: python scripts/paper_test.py [--smoke] [--resume] [--n-runs N] [--plots-only] [--data-seed S] [--init {anneal,kaiser}]
                                    [--init-from DIR] [--burn-runs N] [--out DIR] [--compare DIR DIR]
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
from flbench.diagnostics import bin_stats, check_criteria, mode_ess, residual_power, split_rhat
from flbench.inference import load_samples, sample_field
from flbench.model import FieldLevelModel, default_config
from flbench.utils import pload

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


def sample(out, conf, n_runs, resume, data_seed, init_kind, init_from=None):
    """
    Generate the data, anneal (if init_kind is 'anneal'), sample, and record the settings in config.json. With init_from,
    a directory of runs on the same data, start from its last state instead (init_kind then names that start).
    """
    path, t0 = out / 'config.json', time.perf_counter()
    if resume:
        saved = json.loads(path.read_text())
        made = saved['config'], saved['data_seed'], saved.get('init', 'anneal')
        if made != (conf, data_seed, init_kind):
            raise ValueError(f'{out} was made with config, data seed and start {made}')
    elif list(out.glob('run_*.npz')):
        raise FileExistsError(f'{out} already holds runs: use --resume, --plots-only or another --out')
    model = build_model(conf)
    data = model.predict(data_seed, samples=COND, hide_base=False, hide_det=False, hide_samp=False, frombase=True)
    draws = jax.vmap(lambda key: model.kaiser_post(key, data['obs'] - 1))(jr.split(jr.key(INIT_SEED), conf['n_chains']))
    init = {'init_mesh_': draws['init_mesh_']}
    if init_from is not None:
        src = json.loads((init_from / 'config.json').read_text())
        if (src['config'], src['data_seed']) != (conf, data_seed):
            raise ValueError(f'{init_from} was made with data seed {src["data_seed"]} and {src["config"]}')
        state, _, n_src = pload(init_from / 'last_state.p')
        init = {'init_mesh_': jnp.asarray(state.position['init_mesh_'])}
    if not resume:
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / 'truth.npz', true=real(data['init_mesh'], conf), obs=np.asarray(data['obs']))
        saved = {'config': conf, 'setup': SETUP, 'cond': COND, 'data_seed': data_seed, 'init_seed': INIT_SEED, 'init': init_kind}
        saved |= {'anneal_stop_step': None, 'anneal_chi2': None, 'sessions': []}
        if init_from is not None:
            saved |= {'init_from': str(init_from), 'init_from_runs': n_src}
        elif init_kind == 'anneal':
            init, hist = anneal_init(model, data['obs'], COND, init, return_hist=True)
            stops = [int((h <= 1).argmax()) if (h <= 1).any() else None for h in hist]
            saved |= {'anneal_stop_step': stops, 'anneal_chi2': hist[:, -1].tolist()}
    session = git_state() | {'runs_on_disk': None, 'run_time_s': None}  # filled in on completion
    saved['sessions'].append(session)
    path.write_text(json.dumps(saved, indent=1))
    kwargs = {k: conf[k] for k in ('n_warmup', 'n_samples', 'thinning', 'chunk')}
    n_total = sample_field(model, data['obs'], COND, init, out, n_runs=n_runs, resume=resume, **kwargs)
    session |= {'runs_on_disk': n_total, 'run_time_s': round(time.perf_counter() - t0, 1)}
    path.write_text(json.dumps(saved, indent=1))


def n_burn_of(n_samples, conf, burn_runs):
    return round(n_samples * BURN) if burn_runs is None else burn_runs * conf['n_samples']


def evaluate(out, conf, burn_runs=None):
    """Criteria on the saved runs after burn-in (1/8 of the samples, or burn_runs whole runs), and what the figures need."""
    model, samples = build_model(conf), load_samples(out)
    with np.load(out / 'truth.npz') as f:
        true, obs = f['true'], f['obs']

    @jax.jit
    def predict(field):
        return model.predict(0, samples=COND | {'init_mesh': jnp.fft.rfftn(field)}, hide_det=False, frombase=True)['gxy_mesh']

    n_burn, box, noise_var = n_burn_of(samples.shape[1], conf, burn_runs), 3 * (conf['box'],), 1 / float(model.gxy_count)
    if n_burn >= samples.shape[1]:
        raise ValueError(f'burn-in of {n_burn} samples leaves none of {samples.shape[1]}')
    kept = samples[:, n_burn:]
    preds = np.stack([[np.asarray(predict(f.astype(float)), 'float32') for f in chain] for chain in kept])
    metrics = check_criteria(kept, true, box, conf['thinning'], obs=obs, preds=preds, noise_var=noise_var)
    with np.load(out / 'warmup.npz') as f:
        tuned = {'step_size': f['step_size'].tolist(), 'L': float(f['L'])}
    saved = json.loads((out / 'config.json').read_text())
    info = ({} if burn_runs is None else {'burn_runs': burn_runs}) | {
        'n_burn': n_burn,
        'n_samples_kept': kept.shape[1],
        'warmup': tuned,
    }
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


def set_style():
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left'})
    plt.rcParams.update({'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED})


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


def compare(dirs, out):
    """Split-Rhat of the per-bin T over the chains of two runs on the same data, each after its own burn-in."""
    runs = []
    for path in dirs:
        metrics = json.loads((path / 'metrics.json').read_text())
        conf, n_burn = metrics['config'], metrics['n_burn']
        with np.load(path / 'truth.npz') as f:
            true = f['true']
        stats = bin_stats(load_samples(path), true, 3 * (conf['box'],))
        runs.append({'metrics': metrics, 'conf': conf, 'n_burn': n_burn, 'true': true, 'trace': stats['T'], 'r': stats['r']})
    first, second = runs
    if first['conf'] != second['conf'] or not np.array_equal(first['true'], second['true']):
        raise ValueError('the two runs differ in configuration or data')
    n = min(r['trace'].shape[1] - r['n_burn'] for r in runs)  # the last n samples of each chain
    k, sel = np.array(first['metrics']['criteria']['k']), slice(0, len(first['metrics']['criteria']['k']))
    rhat = split_rhat(np.concatenate([r['trace'][:, -n:, sel] for r in runs]))
    result = {
        'dirs': [str(d) for d in dirs],
        'init': [r['metrics'].get('init', 'anneal') for r in runs],
        'n_per_chain': n,
        'k': k.tolist(),
        'rhat': rhat.tolist(),
        'threshold': 1.05,
        'pass_bins': (rhat < 1.05).tolist(),
        'passed': bool((rhat < 1.05).all()),
        'step_size': [r['metrics']['warmup']['step_size'] for r in runs],
        'L': [r['metrics']['warmup']['L'] for r in runs],
        'criteria_passed': [r['metrics']['criteria']['passed'] for r in runs],
    }
    (out / 'comparison.json').write_text(json.dumps(result, indent=1, allow_nan=False))

    conf = first['conf']
    fig, axes = new_figure(
        'Two starts on the same data: T of each sample (dotted: end of burn-in), and split-Rhat over all chains',
        2,
        4,
        figsize=(19, 8.5),
    )
    for r, color in zip(runs, COLORS):
        label = r['metrics'].get('init', 'anneal')
        steps = np.arange(1, r['trace'].shape[1] + 1) * conf['thinning']
        for i, ax in enumerate(axes[0]):
            if i < len(k):
                for j, chain in enumerate(r['trace']):
                    ax.plot(steps, chain[:, i], color=color, lw=1.2, alpha=0.8, label=f'{label} start' if j == 0 else None)
                ax.axvline((r['n_burn'] + 0.5) * conf['thinning'], color=color, lw=1, ls=':')
        for ax, name in zip(axes[1], ('trace', 'r')):
            ax.plot(k, r[name][:, -n:, sel].reshape(-1, len(k)).mean(0), 'o-', color=color, lw=2, ms=4, label=f'{label} start')
    for i, ax in enumerate(axes[0]):
        if i < len(k):
            ax.axhline(1, color=INK, lw=1.2, ls='--')
            ax.set(title=f'k = {k[i]:.3f} h/Mpc', xlabel='sampler step after warmup')
        else:
            ax.axis('off')
    axes[0, 0].set_ylabel('T')
    axes[0, 0].legend(frameon=False, fontsize=9)
    axes[1, 0].axhline(1, color=INK, lw=1.2, ls='--')
    axes[1, 0].set(title=f'T(k), last {n} samples per chain', xlabel='k [h/Mpc]')
    axes[1, 0].legend(frameon=False, fontsize=9)
    axes[1, 1].set(title=f'r(k), last {n} samples per chain', xlabel='k [h/Mpc]')
    axes[1, 2].plot(k, rhat, 'o-', color=INK, lw=2, ms=4)
    axes[1, 2].axhline(1.05, color=COLORS[1], lw=1.2, ls='--', label='limit')
    axes[1, 2].set(title='Split-Rhat of T, all chains', xlabel='k [h/Mpc]')
    axes[1, 2].legend(frameon=False, fontsize=9)
    axes[1, 3].axis('off')
    fig.savefig(out / 'comparison.png', dpi=110)
    plt.close(fig)
    print(
        f'Split-Rhat over both starts: max {rhat.max():.3f}, {"pass" if result["passed"] else "FAIL"}: {out / "comparison.json"}'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, help='output directory (default outputs/paper_test[_smoke][_seedS][_kaiser])')
    parser.add_argument('--smoke', action='store_true', help='16^3, 2 chains, 64 steps: checks the pipeline, not the criteria')
    parser.add_argument('--resume', action='store_true', help='continue from the saved state and append runs')
    parser.add_argument('--n-runs', type=int, default=1, help='runs of 128 samples per chain to add')
    parser.add_argument('--data-seed', type=int, default=0, help='seed of the true field and noise')
    parser.add_argument('--plots-only', action='store_true', help='metrics.json and figures from the saved runs')
    parser.add_argument('--init', choices=('anneal', 'kaiser'), default='anneal', help='start: annealed, or the Kaiser draws')
    parser.add_argument('--init-from', type=Path, metavar='DIR', help='start from the last state of DIR, with a new warmup')
    parser.add_argument('--burn-runs', type=int, help='burn-in in whole runs (default: 1/8 of the samples)')
    parser.add_argument('--compare', type=Path, nargs=2, metavar='DIR', help='compare two runs on the same data')
    args = parser.parse_args()
    if args.n_runs < 1:
        parser.error('--n-runs must be at least 1')
    if args.burn_runs is not None and args.burn_runs < 0:
        parser.error('--burn-runs must be at least 0')
    if args.init_from and args.init != 'anneal':
        parser.error('--init-from replaces --init')
    set_style()
    if args.compare:
        return compare(args.compare, args.out or args.compare[1])
    conf = SMOKE if args.smoke else FULL
    name = (
        'paper_test'
        + args.smoke * '_smoke'
        + (f'_seed{args.data_seed}' if args.data_seed else '')
        + (args.init == 'kaiser') * '_kaiser'
    )
    out = args.out or ROOT / 'outputs' / name
    init_kind = args.init
    if args.init_from:
        out = args.out or args.init_from.with_name(args.init_from.name + '_retuned')
        init_kind = json.loads((args.init_from / 'config.json').read_text()).get('init', 'anneal') + ', re-tuned'
    if args.plots_only:
        conf = json.loads((out / 'config.json').read_text())['config']
    else:
        sample(out, conf, args.n_runs, args.resume, args.data_seed, init_kind, args.init_from)
    d = evaluate(out, conf, args.burn_runs)
    for name, plot in {'result': plot_result, 'trace': plot_trace, 'ess': plot_ess, 'residual': plot_residual}.items():
        plot(d, conf, out / f'{name}.png')
    for name, crit in d['metrics'].items():
        if name.startswith('C-'):
            print(f'{name:6s} {"pass" if crit["passed"] else "FAIL"}')
    print(f'{"All criteria pass" if d["metrics"]["passed"] else "Not all criteria pass"}: {out / "metrics.json"}')


if __name__ == '__main__':
    main()
