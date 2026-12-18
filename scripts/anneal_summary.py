"""Summary figure of the annealed initialisation (M1 Slice 3) at the T1 configuration: 640 Mpc/h, 64^3, 1LPT, seed 0.

Usage: python scripts/anneal_summary.py [--plots-only]  -> outputs/anneal_summary/{data.npz, summary.png}
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np

from flbench.diagnostics import bin_stats, kbins

OUT = Path(__file__).resolve().parents[1] / 'outputs/anneal_summary'
MESH, BOX = 3 * (64,), 3 * (640.0,)
K_MAX = np.pi * MESH[0] / BOX[0] / 2  # k_Nyq / 2, the limit of the criteria
SMOOTH = 1 / K_MAX  # Gaussian smoothing of the maps [Mpc/h]
COND = {'Omega_m': 0.3111, 'sigma8': 0.8102, 'b1': 1.0, 'b2': 0.0, 'bs2': 0.0, 'bn2': 0.0}
INK, MUTED, GRID, BLUE, ORANGE = '#0b0b0b', '#52514e', '#e1e0d9', '#257de0', '#f47230'


def compute(n_ramp, chains):
    """Anneal the given Kaiser draws. Return real-space initial fields, their predicted galaxy fields, data and history."""
    import jax

    from flbench.anneal import anneal_init
    from flbench.bricks import get_cosmology, kaiser_boost, lin_power_mesh
    from flbench.model import FieldLevelModel, default_config

    model = FieldLevelModel(**default_config | {'mesh_shape': MESH, 'box_shape': BOX, 'lpt_order': 1})
    data = model.predict(0, samples=COND, hide_base=False, hide_det=False, hide_samp=False, frombase=True)
    keys = jax.random.split(jax.random.key(1), 4)[np.array(chains)]
    init = {'init_mesh_': jax.vmap(lambda key: model.kaiser_post(key, data['obs'] - 1))(keys)['init_mesh_']}
    out, hist = anneal_init(model, data['obs'], COND, init, n_ramp=n_ramp, return_hist=True)

    def fields(x):
        tr = model.predict(0, samples=model.reparam(COND, inv=True) | {'init_mesh_': x}, hide_base=False, hide_det=False)
        return np.fft.irfftn(np.asarray(tr['init_mesh']), s=MESH, axes=(0, 1, 2)), np.asarray(tr['gxy_mesh'])

    res = {'hist': hist, 'obs': np.asarray(data['obs']), 'gxy_count': model.gxy_count}
    for name, pos in {'true': data['init_mesh_'][None], 'kaiser': init['init_mesh_'], 'annealed': out['init_mesh_']}.items():
        res[name], res[name + '_gxy'] = (np.stack(f) for f in zip(*map(fields, pos)))

    # Linear theory: signal fraction W of the data, averaged over the modes of each bin
    cosmo, ibin = get_cosmology(**COND), kbins(MESH, BOX)[1]
    pow = np.asarray(lin_power_mesh(cosmo, np.array(MESH), np.array(BOX)))
    snr = model.gxy_count * np.asarray(kaiser_boost(cosmo, model.a_obs, 1 + COND['b1'], MESH, model.los)) ** 2 * pow
    use = ibin >= 0
    res['w'] = np.bincount(ibin[use], (pow * snr / (1 + snr))[use]) / np.bincount(ibin[use], pow[use])
    return res


def plot(d, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'axes.titlelocation': 'left'})
    plt.rcParams.update({'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(3, 5, figsize=(23, 14), layout='constrained')
    hist, hist64, true = d['hist'], d['hist64'][0], d['true'][0]
    names = {'kaiser': ('Kaiser start', ORANGE), 'annealed': ('Annealed start', BLUE)}

    ax = axes[0, 0]
    for h in hist:
        ax.plot(h[: (h <= 1).argmax() + 1], color=BLUE, lw=2)
    ax.axhline(1, color=MUTED, lw=1.5, ls='--')
    ax.axvline(256, color=GRID, lw=1)
    ax.text(250, 3.95, 'smoothing 8 to 0.4 cells', ha='right', color=MUTED, fontsize=9)
    ax.text(262, 3.95, 'to 0', color=MUTED, fontsize=9)
    ax.text(5, 1.06, 'noise level, 1: stop here', color=MUTED, fontsize=9)
    ax.set(xlabel='optimiser step', ylabel=r'$\chi^2$ per cell', title='Annealing: fit to the data, 4 chains')
    ax.set(xlim=(0, 310), ylim=(0.8, 4.2))

    ax = axes[0, 1]
    ax.axhspan(0.99, 1, color=GRID, zorder=0)
    for h, color, label in [(hist64, ORANGE, '64-step ramp (old plan)'), (hist[0], BLUE, '256-step ramp (now)')]:
        stop = (h <= 1).argmax()
        ax.plot(h[: stop + 1], color=color, lw=2, label=label)
        ax.plot(stop, h[stop], 'o', color=color, ms=8, mec='w', mew=1.5)
    ax.legend(frameon=False)
    ax.text(251, 0.9925, 'required range', color=MUTED, fontsize=9)
    ax.set(xlabel='optimiser step', ylabel=r'$\chi^2$ per cell', title='Zoom on the stop, chain 1')
    ax.set(xlim=(250, 295), ylim=(0.975, 1.15))

    k_nyq = np.pi * MESH[0] / BOX[0]
    stats = {name: bin_stats(d[name], true, BOX) for name in names}
    noise = np.full(MESH, 0.0)
    noise[0, 0, 0] = np.prod(MESH) ** 0.5 / d['gxy_count'] ** 0.5  # flat spectrum, at the noise level
    misfit = {name: bin_stats(d['obs'] - d[name + '_gxy'], noise, BOX)['T'] ** 2 for name in names}
    k, w = stats['kaiser']['k'], d['w']
    panels = [
        ('T', 'Amplitude vs truth, T(k)', {'draw': np.ones_like(w), 'best fit': w**0.5}),
        ('r', 'Correlation with truth, r(k)', {'draw': w, 'best fit': w**0.5}),
        ('misfit', 'Data - model: power / noise power', {'truth': np.ones_like(w)}),
    ]
    for ax, (key, title, theory) in zip(axes[0, 2:], panels):
        for name, (label, color) in names.items():
            for i, y in enumerate(misfit[name] if key == 'misfit' else stats[name][key]):
                ax.plot(k, y, color=color, lw=2, label=label if i == 0 else None)
        for (label, y), ls in zip(theory.items(), ('--', ':')):
            ax.plot(k, y, color=INK, lw=1.5, ls=ls, label=f'expected for the {label}' if key == 'misfit' else f'theory: {label}')
        ax.axvline(k_nyq / 2, color=GRID, lw=1, zorder=0)
        ax.set(xlabel=r'$k$ [$h$/Mpc]', title=title, xlim=(0, k_nyq), ylim=(0, None if key == 'misfit' else 1.2))
        ax.legend(
            facecolor='w', edgecolor='none', framealpha=1, loc='upper left' if key == 'misfit' else 'lower left', fontsize=9
        )

    kvec = np.meshgrid(*[2 * np.pi * np.fft.fftfreq(m, b / m) for m, b in zip(MESH, BOX)], indexing='ij')
    smooth = np.exp(-(SMOOTH**2) / 2 * sum(k**2 for k in kvec))  # for display only

    def slab(field):  # one cell thick
        return np.fft.ifftn(np.fft.fftn(field) * smooth).real[:, 0].T

    div = LinearSegmentedColormap.from_list('div', ['#184f95', '#2a78d6', '#f0efec', '#e34948', '#8f2221'])
    kai, ann, obs = d['kaiser'][0], d['annealed'][0], d['obs']
    kai_g, ann_g = d['kaiser_gxy'][0], d['annealed_gxy'][0]
    kernel = np.fft.ifftn(smooth).real
    sd_noise = (np.sum(kernel**2) / d['gxy_count']) ** 0.5  # of the noise in the smoothed slab
    sd_true = slab(true).std()
    rows = [
        (
            r'$\delta_L$, scaled to $z=0$',
            [('Initial field scaled to z = 0: truth, no noise', true), ('Kaiser start', kai), ('Annealed start', ann)],
            r'$\Delta\delta_L$ / std of the true field',
            [('(Kaiser start - truth) / field std', kai - true), ('(Annealed start - truth) / field std', ann - true)],
            sd_true,
            1,
        ),
        (
            r'$\delta_g$ at $z=1$',
            [
                ('Galaxy field, z = 1: noisy data', obs - 1),
                ('1LPT from Kaiser start', kai_g - 1),
                ('1LPT from annealed start', ann_g - 1),
            ],
            r'$\Delta\delta_g$ / std of the noise',
            [('(Data - Kaiser model) / noise std', obs - kai_g), ('(Data - annealed model) / noise std', obs - ann_g)],
            sd_noise,
            3,
        ),
    ]
    for row, (label, maps, diff_label, diffs, sd, diff_max) in zip(axes[1:], rows):
        vmax = 2.5 * slab(maps[0][1]).std()
        for part, cmap, unit, lim, cbar_label in [(maps, div, 1, vmax, label), (diffs, 'viridis', sd, diff_max, diff_label)]:
            panels = row[:3] if part is maps else row[3:]
            for ax, (title, field) in zip(panels, part):
                img = slab(field) / unit
                im = ax.imshow(img, origin='lower', extent=(0, BOX[0], 0, BOX[2]), cmap=cmap, vmin=-lim, vmax=lim)
                ax.set_title(f'{title} (rms {img.std():.2f})', fontsize=11)
                ax.set_xlabel(r'$x$ [Mpc/$h$]' if row[0] is axes[2, 0] else None)
            fig.colorbar(im, ax=panels, shrink=0.85, label=cbar_label, pad=0.01, extend='both')
        row[0].set_ylabel(r'$z$ (line of sight) [Mpc/$h$]')
    title = 'Annealed start at the T1 setup (640 Mpc/h, 64³, 1LPT, redshift space, b1 = 1).'
    title += f' Maps: chain 1, one-cell slice, smoothed on 1/k_max = {SMOOTH:.1f} Mpc/h'
    fig.suptitle(title, x=0.01, ha='left', fontsize=13)
    fig.savefig(path, dpi=110)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    if '--plots-only' not in sys.argv:
        with ProcessPoolExecutor(3, mp_context=get_context('spawn')) as ex:
            jobs = [ex.submit(compute, 256, [0, 1]), ex.submit(compute, 256, [2, 3]), ex.submit(compute, 64, [0])]
            first, second, old = (job.result() for job in jobs)
        for key in ('hist', 'kaiser', 'kaiser_gxy', 'annealed', 'annealed_gxy'):
            first[key] = np.concatenate([first[key], second[key]])
        np.savez(OUT / 'data.npz', **first, hist64=old['hist'])
    with np.load(OUT / 'data.npz') as data:
        plot(dict(data), OUT / 'summary.png')
    print(OUT / 'summary.png')
