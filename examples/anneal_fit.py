"""Annealed best fits (anneal_init) of several forward models (1LPT, 2LPT, PM) to the same data from the make_truth output,
synthetic (truth's z=0 field + Gaussian noise) or particles (counts of the saved subset). The reference model (PM) runs first
without stopping and the others stop at its chi^2/cell, so all fit the data equally well. Plots P(k), T(k), r(k) against the
true linear and non-linear fields, residual power and the chi^2 history (fits.png)."""
import numpy as np
import matplotlib.pyplot as plt
from jax import numpy as jnp
from flbench.metrics import deconv_paint
from flbench.nbody import rfftk, paint_kernel, a2g
from flbench.bricks import get_cosmology
from flbench.utils import Path, ysafe_load
from infer_init import resample, make_obs, build_model, field_fn, true_init, make_synthetic, kaiser_init, anneal_init, forward


def load_data(truth_dir, obs_mode, n_mesh=64, density=1e-3, seed=0):
    """Truth, inference config (64^3) and the observed 1+delta shared by all models: 'synthetic' (the truth's z=0 field,
    CIC-deconvolved and Fourier-truncated, + Gaussian noise 1/n_bar) or 'particles' (NGP counts of a random subset of the
    saved particles at `density`, None: all). Also the noise-free truth z=0 field on the inference mesh, with the window the
    model mesh carries: none for 'synthetic' (deconv=2), NGP for 'particles' (deconv=1, matching counts per cell)."""
    truth = dict(np.load(truth_dir / "truth.npz"))
    conf = ysafe_load(truth_dir / "model.yaml") | {'mesh_shape': 3 * [n_mesh]}
    pos = truth['pos']
    if density is not None:
        pos = pos[np.random.default_rng(seed).choice(len(pos), int(density * np.prod(conf['box_shape'])), replace=False)]
    obs, noise_var = make_obs(pos, conf['mesh_shape'], conf['box_shape'])
    if obs_mode == 'synthetic':
        obs = make_synthetic(truth, conf['mesh_shape'], noise_var)
    true_z0 = resample(deconv_paint(jnp.asarray(truth['final_field'], dtype=float), order=2), conf['mesh_shape'])
    if obs_mode == 'particles':
        true_z0 = jnp.fft.irfftn(jnp.fft.rfftn(true_z0) * paint_kernel(rfftk(conf['mesh_shape']), order=1), s=true_z0.shape)
    print(f"{obs_mode}: {len(pos)} tracers, {1 / noise_var:.3g} per cell", flush=True)
    return truth, conf, obs, noise_var, true_z0


def fit(truth, conf, obs, noise_var, true_z0, obs_mode, evolution, lpt_order=2, **anneal_kw):
    """Annealed best fit of one forward model from one Kaiser draw. Returns its fields, chi^2 history and spectra in k_f bins:
    P(k) of the forward-modelled field and of the initial field (linear, scaled to a_obs), with those of the truth; T, r of
    the initial field vs the true linear field and of the forward-modelled field vs the noise-free truth; residual power of
    that field (fit) and of the true initial field through the model (model error) vs the noise-free truth."""
    model, cond = build_model(conf, truth, noise_var, evolution=evolution, lpt_order=lpt_order,
                              deconv={'synthetic': 2, 'particles': 1}[obs_mode])
    true, _ = true_init(model, cond, truth)
    init, _ = kaiser_init(model, obs, 1)
    x, hist = anneal_init(model, obs, cond, init, return_hist=True, **anneal_kw)
    field = field_fn(model, cond)(x['init_mesh_'][0])
    z0, z0_true = forward(model, cond, field), forward(model, cond, true)
    kf = 2 * np.pi / np.min(model.box_shape)
    k, _, t_lin, r_lin = model.powtranscoh(true, field, kedges=kf)
    _, _, t_z0, r_z0 = model.powtranscoh(true_z0 - 1, z0 - 1, kedges=kf)
    g_obs = a2g(get_cosmology(**{k_: cond[k_] for k_ in ('Omega_m', 'sigma8')}), model.a_obs)  # init fields are at a=1
    p_z0, p_lin, p_true_z0, p_true_lin = [model.spectrum(f, kedges=kf)[1]
                                          for f in (z0 - 1, g_obs * field, true_z0 - 1, g_obs * true)]
    p_fit, p_err = [model.spectrum(true_z0 - f, kedges=kf)[1] for f in (z0, z0_true)]
    p_noise = noise_var * np.prod(np.asarray(model.box_shape) / np.asarray(model.mesh_shape))
    out = dict(field=field, z0=z0, chi2=hist[0], k=k, t_lin=t_lin, r_lin=r_lin, t_z0=t_z0, r_z0=r_z0, p_z0=p_z0, p_lin=p_lin,
               p_true_z0=p_true_z0, p_true_lin=p_true_lin, z_obs=1 / model.a_obs - 1,
               res_fit=p_fit / p_noise, res_err=p_err / p_noise)
    return {key: np.asarray(v) for key, v in out.items()}


def plot_fits(fits, path, title=''):
    """Top row, as in infer_init's plot_test: P(k) (black: true linear, dashed, and non-linear, solid; colours: each best fit
    forward-modelled, solid, and its initial field, dashed, linear at z_obs), T(k) and r(k) of the forward-modelled fields vs
    the noise-free truth (solid) and of the initial fields vs the true linear field (dashed). Bottom row: residual power vs
    the noise-free truth of each best fit (solid) and of the true initial field through the same model (dashed), in units
    of the noise power; chi^2/cell history of the optimisation."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout='constrained')
    fig.suptitle(title)
    (ax_p, ax_t, ax_r), (ax_res, ax_chi, ax_off) = axes
    f0, k_ = next(iter(fits.values())), '$k$ [$h$/Mpc]'
    z = f"z={f0['z_obs']:g}"
    ax_p.plot(f0['k'], f0['k'] * f0['p_true_lin'], 'k--', label=f'true linear, {z}')
    ax_p.plot(f0['k'], f0['k'] * f0['p_true_z0'], 'k', label=f'true non-linear, {z}')
    for (name, f), c in zip(fits.items(), [f'C{i}' for i in range(len(fits))]):
        ax_p.plot(f['k'], f['k'] * f['p_z0'], color=c, label=name)
        ax_p.plot(f['k'], f['k'] * f['p_lin'], '--', color=c)
        [ax.plot(f['k'], f[q], ls, color=c) for ax, q, ls in
         [(ax_t, 't_z0', '-'), (ax_t, 't_lin', '--'), (ax_r, 'r_z0', '-'), (ax_r, 'r_lin', '--')]]
        ax_res.plot(f['k'], f['res_fit'], color=c)
        ax_res.plot(f['k'], f['res_err'], '--', color=c)
        ax_chi.plot(f['chi2'], color=c)
    [ax.axhline(1, color='k', lw=0.5) for ax in (ax_t, ax_chi)]
    ax_t.plot([], [], 'k-', label=f'vs true non-linear, {z}')
    ax_t.plot([], [], 'k--', label='vs true linear')
    ax_p.set(xlabel=k_, ylabel='$kP(k)$ [Mpc/$h$]$^2$', title=f'power spectra, {z}')
    ax_t.set(xlabel=k_, ylabel='$T(k)$', title='transfer function')
    ax_r.set(xlabel=k_, ylabel='$r(k)$', ylim=(0, 1.02), title='cross-correlation')
    ax_res.set(xlabel=k_, ylabel=r'$P_{\rm res}/P_{\rm noise}$', yscale='log',
               title='residual vs noise-free truth (dashed: true IC)')
    ax_chi.set(xlabel='step', ylabel=r'$\chi^2$/cell', yscale='log', title='optimisation')
    ax_off.axis('off')
    ax_p.legend(fontsize=8)
    ax_t.legend(fontsize=8)
    plt.savefig(path, dpi=150)
    plt.show()


def replot(out_dir, names=('1LPT', '2LPT', 'PM'), title=''):
    """Remake fits.png from saved {model}.npz files without refitting."""
    plot_fits({n: dict(np.load(out_dir / f"{n}.npz")) for n in names if (out_dir / f"{n}.npz").exists()},
              out_dir / "fits.png", title=title)


if __name__ == "__main__":
    truth_dir = Path(__file__).resolve().parent / "save_dir"
    obs_mode = 'synthetic'  # 'synthetic' or 'particles'
    density = 1e-3  # tracer density [(Mpc/h)^-3]: noise level (and particle subset); None: all saved particles
    models = {'1LPT': ('lpt', 1), '2LPT': ('lpt', 2), 'PM': ('nbody', 2)}  # name: (evolution, lpt_order)
    # Reference model, fitted first without stopping (all steps); the others stop at its lowest chi^2/cell, so
    # all fit the data equally well (PM cannot reach chi^2/cell = 1). None: every model uses anneal_kw['chi2_stop'].
    ref = 'PM'
    anneal_kw = dict(chi2_stop=1.)  # 0: no stop, optimise towards the MAP for all steps

    tag = f"_match{ref}" if ref else ("" if anneal_kw.get('chi2_stop', 1.) else "_nostop")
    out_dir = truth_dir / "anneal_fit" / (f"{obs_mode}" + ("" if density is None else f"_n{density:g}") + tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(truth_dir, obs_mode, density=density)
    fits = {}
    for name in ([ref] if ref else []) + [n for n in models if n != ref]:
        kw = anneal_kw | ({} if not ref else dict(chi2_stop=0.) if name == ref else dict(chi2_stop=target))
        fits[name] = fit(*data, obs_mode, *models[name], **kw)
        if name == ref:
            target = float(fits[name]['chi2'].min())
            print(f"{ref} reaches chi2/cell {target:.4f}: threshold for the other models", flush=True)
        print(f"{name}: chi2/cell {fits[name]['chi2'][-1]:.4f}", flush=True)
        np.savez(out_dir / f"{name}.npz", **fits[name])
    title = f"annealed best fits, obs: {obs_mode}" + (f", stopped at {ref}'s chi$^2$/cell = {target:.3f}" if ref else "")
    plot_fits({n: fits[n] for n in models}, out_dir / "fits.png", title=title)
