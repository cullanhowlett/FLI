"""Field-level inference of the initial density field with cosmology and biases fixed, by MCLMC sampling from an annealed
(or Kaiser) start. Test case set in __main__: 'paper' (self-specified Simon-Onfroy et al. 2025 setup), 'synthetic' (truth's
z=0 field + Gaussian noise), 'self' (inference model applied to the true initial field + noise: no model error) or
'particles' (counts of the saved particle subset), with a Kaiser, 1LPT/2LPT or PM forward model on a 64^3 mesh. Saves the
chains and plots the reconstruction against the truth (result.png), large-scale traces (trace.png) and mixing (ess.png).
Also holds the shared helpers (data, model set-up, anneal_init, post-processing) used by anneal_fit.py."""
import time
import numpy as np
import matplotlib.pyplot as plt
from functools import partial
from tqdm import tqdm
from jax import numpy as jnp, random as jr, config as jconfig, devices as jdevices, jit, vmap, tree, grad, lax
jconfig.update("jax_enable_x64", True)
from blackjax.adaptation.mclmc_adaptation import MCLMCAdaptationState

from flbench.model import FieldLevelModel, default_config
from flbench.bricks import get_cosmology
from flbench.nbody import a2g
from flbench.metrics import deconv_paint
from flbench.samplers import get_mclmc_warmup, get_mclmc_run
from flbench.plot import plot_mesh
from flbench.utils import Path, ysafe_load, pdump, pload


def resample(field, shape):
    """Fourier-truncate a real periodic field onto a coarser mesh (keeps |k_i| < k_Nyq of the coarse mesh).
    Not an average or interpolation of the fine grid: the output contains exactly the fine field's large-scale modes,
    rescaled for the change in grid size (rfftn normalisation scales with the number of cells)."""
    n_f, n_c = np.array(field.shape), np.array(shape)
    fk = jnp.fft.rfftn(field)
    fk = jnp.concatenate([fk[:n_c[0] // 2], fk[-(n_c[0] // 2):]], 0)
    fk = jnp.concatenate([fk[:, :n_c[1] // 2], fk[:, -(n_c[1] // 2):]], 1)[..., :n_c[2] // 2 + 1]
    return jnp.fft.irfftn(fk * np.prod(n_c / n_f), s=tuple(shape))


def make_obs(pos, mesh_shape, box_shape):
    """Observed 1+delta: tracer counts per cell (nearest grid point, cells centred on mesh nodes) over the mean count n_bar,
    and the Poisson noise variance per cell, 1 / n_bar."""
    mesh_shape = np.asarray(mesh_shape)
    idx = np.rint(np.asarray(pos) / (np.asarray(box_shape) / mesh_shape)).astype(int) % mesh_shape
    counts = np.zeros(mesh_shape)
    np.add.at(counts, tuple(idx.T), 1.)
    n_bar = len(pos) / np.prod(mesh_shape)
    return jnp.asarray(counts / n_bar), 1 / n_bar


def build_model(conf, truth, noise_var, evolution='nbody', lpt_order=2, deconv=1):
    """Inference model from the (possibly re-meshed) truth config, observed as real-space 1+delta per cell: no RSD, zero
    Lagrangian bias, likelihood variance noise_var per cell. The CIC-painted model mesh is deconvolved to a nearest-grid-point
    window (deconv=1) to match counts per cell, or fully (deconv=2) to match a Fourier-truncated field. evolution is 'kaiser', 'lpt' or 'nbody'. Cosmology and biases are conditioned
    on (cond); fiducial values are set to them for the Kaiser posterior."""
    cond = {'Omega_m': float(truth['Omega_m']), 'sigma8': float(truth['sigma8'])} | dict.fromkeys(('b1', 'b2', 'bs2', 'bn2'), 0.)
    latents = {k: v | ({'loc_fid': cond[k]} if k in cond else {}) for k, v in conf['latents'].items()}
    gxy_density = 1 / noise_var / np.prod(np.asarray(conf['box_shape']) / np.asarray(conf['mesh_shape']))  # gxy_count = 1 / noise_var
    over = {'los': None, 'gxy_density': float(gxy_density), 'latents': latents, 'deconv': deconv,
            'evolution': evolution, 'lpt_order': lpt_order}
    return FieldLevelModel(**conf | over), cond


def field_fn(model, cond):
    """Map a sample-space initial mesh (init_mesh_) to the real-space initial field at a=1."""
    cond_ = model.reparam(cond, inv=True)
    return jit(lambda m: jnp.fft.irfftn(model.reparam(cond_ | {'init_mesh_': m})['init_mesh'], s=model.mesh_shape))


def true_init(model, cond, truth):
    """True initial field Fourier-truncated onto the inference mesh, and its sample-space version.
    true:  real-space linear delta, normalised to a=1 (the linear field extrapolated to today). Compared with reconstructions.
    true_: the same field as the model's sampled variable init_mesh_, i.e. the preconditioned latent (roughly the Fourier
           field divided by a scale-dependent transfer function, so roughly whitened). Not a density; it is the model input.
    The a=1 normalisation is only an amplitude convention: every evolution model applies the growth factors itself."""
    true = resample(jnp.asarray(truth['init_field'], dtype=float), model.mesh_shape)
    return true, model.reparam(cond | {'init_mesh': jnp.fft.rfftn(true)}, inv=True)['init_mesh_']


def make_synthetic(truth, mesh_shape, noise_var, seed=1):
    """Synthetic 1+delta: the truth's z=0 N-body field (fine mesh), CIC-deconvolved on its own mesh and Fourier-truncated
    onto the inference mesh, plus Gaussian noise of variance noise_var per cell. The result has no paint window on the
    coarse mesh, so the inference model should fully deconvolve its CIC window (deconv=2). The same data are used whatever
    the inference model, so the tests compare how well Kaiser (Wiener filter), 2LPT and N-body reconstruct the same
    non-linear field; all of them carry some model error relative to the fine truth.
    Unlike adding noise to the true initial field, this is a late-time, non-linear field; the noise is Gaussian at the
    Poisson level 1/n_bar, the likelihood the models assume. Genuine Poisson sampling enters with the particle tests."""
    final = resample(deconv_paint(jnp.asarray(truth['final_field'], dtype=float), order=2), mesh_shape)
    return final + noise_var**.5 * jr.normal(jr.key(seed), final.shape)


def paper_setup(seed=0, evolution='lpt', lpt_order=1, box=320.):
    """Self-specified test in the configuration of Simon-Onfroy et al. (2025), using the repo defaults: 320 Mpc/h box
    (`box` changes it, keeping the mesh), 64^3 mesh, a_obs=0.5, 1LPT, RSD along z, Lagrangian bias with b1=1, n_gal=1e-3 (Mpc/h)^-3, kaiser_dyn preconditioning.
    The truth is a prior draw evolved by the same model, and the data its own noisy observation, so there is no model error.
    Cosmology and biases are fixed at their true values (field-only inference, like the paper's first warmup stage).
    Returns the model, cond, the true initial field (real space, a=1), the noise-free observed-space field and the data."""
    cond = {'Omega_m': 0.3, 'sigma8': 0.8, 'b1': 1., 'b2': 0., 'bs2': 0., 'bn2': 0.}
    latents = {k: v | ({'loc_fid': cond[k]} if k in cond else {}) for k, v in default_config['latents'].items()}
    model = FieldLevelModel(**default_config | {'evolution': evolution, 'lpt_order': lpt_order, 'latents': latents,
                                                 'box_shape': 3 * (float(box),)})
    tr = model.predict(rng=seed, samples=cond, hide_base=False, hide_det=False, hide_samp=False, frombase=True)
    return model, cond, jnp.fft.irfftn(tr['init_mesh'], s=model.mesh_shape), tr['gxy_mesh'], tr['obs']


def kaiser_init(model, obs, n_chains, seed=0):
    """Kaiser (linear, Wiener-filter) posterior: one draw per chain in sample space, and the posterior mean real-space field."""
    init = jit(vmap(partial(model.kaiser_post, delta_obs=obs - 1)))(jr.split(jr.key(seed), n_chains))
    mean = model.kaiser_post(jr.key(seed), obs - 1, base=True, temp=0.)['init_mesh']
    return {'init_mesh_': init['init_mesh_']}, jnp.fft.irfftn(mean, s=model.mesh_shape)


def anneal_init(model, obs, cond, init, n_anneal=256, n_ramp=64, n_final=256, r_max=8., r_min=0.4, lr=0.05, lr_final=0.1,
                chi2_stop=1., return_hist=False):
    """Coarse-to-fine optimisation to a starting point for the sampler: Adam ascent of model.smoothed_logpdf, with the
    likelihood residual smoothed on radius R decreasing geometrically from r_max to r_min [cells] over n_anneal steps, then
    linearly to 0 over n_ramp steps, then up to n_final steps on the exact posterior (R=0) with the step size reduced by
    lr_final. The ramp and the smaller steps make chi^2 fall gradually, so the stop lands close to chi2_stop (a direct jump
    from r_min to 0 fits the near-Nyquist residuals within a step or two and overshoots the threshold). Fitting the large scales first stops the poorly fit small scales from
    dragging the large-scale amplitude down (chains from Kaiser draws relax very slowly).
    Each chain stops once the data are fit to the noise level, chi^2 per cell <= 1 (discrepancy principle): optimising
    further, towards the MAP, shrinks the small scales Wiener-like and the large-scale amplitude overshoots (T > 1).
    chi2_stop sets the stopping threshold (0 never stops: all n_anneal + n_ramp + n_final steps). return_hist also returns
    the exact chi^2/cell at every step, (chains, steps).
    init holds sample-space positions with a leading chain axis; each chain is optimised independently."""
    model.reset()
    model.condition({'obs': obs} | cond, frombase=True)  # only init_mesh_ free; not blocked, so gxy_mesh stays in the trace
    cell = np.min(np.asarray(model.box_shape) / np.asarray(model.mesh_shape))
    # R schedule [Mpc/h]: data count for k <~ 1/R; at 640 Mpc/h on 64^3, 80 -> 4 Mpc/h (k ~ 0.0125 -> 0.25), ramp to 0, exact
    radii = jnp.concatenate([jnp.geomspace(r_max * cell, r_min * cell, n_anneal),
                             jnp.linspace(r_min * cell, 0., n_ramp + 1)[1:], jnp.zeros(n_final)])
    lrs = jnp.concatenate([jnp.full(n_anneal + n_ramp, lr), jnp.full(n_final, lr * lr_final)])  # Adam step size per step

    @jit
    def run(x):  # one chain
        def step(carry, inp):
            x, m, v, done, n_done, chi2_done = carry  # position, Adam moments, stop flag, step and chi^2 at stop
            r, lr_i, i = inp  # smoothing radius, step size, step number (from 1)
            g, chi2 = grad(model.smoothed_logpdf, has_aux=True)(x, r)  # gradient and exact chi^2/cell at x, before update
            n_done, chi2_done = jnp.where(done, n_done, i - 1), jnp.where(done, chi2_done, chi2)  # record until stopped
            done = done | (chi2 <= chi2_stop)  # stop at the first point fitting the data to the noise level
            m, v = tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g), tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, v, g)
            # Adam ascent with bias-corrected moments: each coordinate moves ~lr per step; frozen once stopped
            x = tree.map(lambda x, m, v: jnp.where(done, x, x + lr_i * m / (1 - 0.9**i) / ((v / (1 - 0.999**i))**.5 + 1e-8)),
                         x, m, v)
            return (x, m, v, done, n_done, chi2_done), chi2
        zeros = tree.map(jnp.zeros_like, x)
        carry = (x, zeros, zeros, False, 0, jnp.inf)
        (x, _, _, done, n_done, chi2), hist = lax.scan(step, carry, (radii, lrs, jnp.arange(1, len(radii) + 1)))  # compiled
        return x, done, n_done, chi2, hist

    t0 = time.perf_counter()
    out, done, n_done, chi2, hist = lax.map(run, init)  # chains in sequence (one chain's gradient in memory at a time)
    print(f"Annealed initialisation ({time.perf_counter() - t0:.0f} s): " + ", ".join(
        f"{'stopped' if d else 'not converged'} at step {n} (chi^2/cell {c:.3f})" for d, n, c in zip(done, n_done, chi2)),
          flush=True)
    return (out, hist) if return_hist else out


def infer_init(model, obs, cond, out_dir, init, n_warmup=2**8, desired_energy_var=1e-5, step_size0=1., n_samples=128,
               n_runs=1, thinning=1, chunk=16, eval_per_ess=2e2, seed=42, resume=False):
    """MCLMC sampling of the initial field given obs (1+delta) with cosmology and biases fixed, starting from init
    (sample-space positions with a leading chain axis). Saves warmup.npz (field at the end of warmup), run_{i}.npz
    (real-space initial field samples at a=1, float32, (chains, samples, *mesh), and diagnostics) and last_state.p.
    resume=True skips the warmup and continues from last_state.p (state and tuned step size/L), appending n_runs more
    runs after the existing run files; init is then only used to time the gradient.
    Returns the total number of runs on disk. Burn-in is left to post-processing. Sampling is done in calls of `chunk`
    samples (one compiled function reused) to report progress."""
    assert n_samples % chunk == 0, "n_samples must be a multiple of chunk"
    out_dir.mkdir(parents=True, exist_ok=True)
    tic = lambda: time.perf_counter()
    n_chains = len(init['init_mesh_'])
    model.reset()
    model.condition({'obs': obs} | cond, frombase=True)
    model.block()
    to_field = vmap(vmap(field_fn(model, cond)))
    runs_done = len(list(out_dir.glob("run_*.npz"))) if resume else 0
    assert not resume or (out_dir / "last_state.p").exists(), f"nothing to resume in {out_dir}"
    k_warm, k_run = jr.split(jr.fold_in(jr.key(seed), runs_done))  # fresh keys for each continuation

    # Time one gradient (2 per MCLMC step) to estimate the total cost before compiling the samplers
    grad_fn, x0 = jit(grad(model.logpdf)), tree.map(lambda x: x[0], init)
    t0 = tic()
    grad_fn(x0)['init_mesh_'].block_until_ready()
    print(f"[{model.evolution}] gradient compiled ({tic() - t0:.0f} s)", flush=True)
    t0 = tic()
    [grad_fn(x0)['init_mesh_'].block_until_ready() for _ in range(3)]
    t_grad, n_grad = (tic() - t0) / 3, 2 * n_chains * ((0 if resume else n_warmup) + n_runs * n_samples * thinning)
    print(f"{t_grad:.2f} s per gradient, {n_grad} gradients: ~{t_grad * n_grad / 60:.0f} min, excluding compilation", flush=True)

    if resume:  # same state and tuned step size/L as at the end of the last run
        state, conf = pload(out_dir / "last_state.p")
        print(f"Resuming after {runs_done} runs: step size {conf.step_size[0]:.3g}, L {conf.L[0]:.3g}", flush=True)
    else:
        # Tune step size and L on the field, starting from a small step so the warmup does not wreck the initialisation,
        # then fix L from the expected cost per effective sample
        keys, n_dim = jr.split(k_warm, n_chains), init['init_mesh_'][0].size
        t0 = tic()
        print(f"Compiling warmup ({n_warmup} steps)...", flush=True)
        # step_size0=None uses blackjax's default start (step sqrt(d)/4), as in the original notebook
        conf0 = None if step_size0 is None else {'L': n_dim**.5, 'step_size': step_size0, 'inverse_mass_matrix': jnp.ones(n_dim)}
        warmup_fn = jit(vmap(get_mclmc_warmup(model.logpdf, n_steps=n_warmup, config=conf0,
                                              desired_energy_var=desired_energy_var, diagonal_preconditioning=False)))
        warmup_fn = warmup_fn.lower(keys, init).compile()
        print(f"Warmup compiled ({tic() - t0:.0f} s); running, expected ~{2 * n_chains * n_warmup * t_grad / 60:.0f} min...",
              flush=True)
        t0 = tic()
        state, conf = warmup_fn(keys, init)
        ss = jnp.median(conf.step_size)
        conf = MCLMCAdaptationState(L=0.4 * eval_per_ess / 2 * ss, step_size=ss,
                                    inverse_mass_matrix=jnp.median(conf.inverse_mass_matrix, 0))
        conf = tree.map(lambda x: jnp.broadcast_to(x, (n_chains, *jnp.shape(x))), conf)
        print(f"Warmup done ({(tic() - t0) / 60:.1f} min): step size {ss:.3g}, L {conf.L[0]:.3g}", flush=True)
        np.savez(out_dir / "warmup.npz", init_field=np.float32(to_field(state.position['init_mesh_'][:, None])[:, 0]),
                 logdensity=np.asarray(state.logdensity))

    t0 = tic()
    print(f"Compiling sampler ({chunk} samples x {thinning} steps per call)...", flush=True)
    run_fn = jit(vmap(get_mclmc_run(model.logpdf, chunk, thinning=thinning, progress_bar=False)))
    run_fn = run_fn.lower(jr.split(k_run, n_chains), state, conf).compile()
    print(f"Sampler compiled ({tic() - t0:.0f} s)", flush=True)
    n_total = runs_done + n_runs
    for i_run in range(runs_done + 1, n_total + 1):
        out = []
        for _ in tqdm(range(n_samples // chunk), desc=f"run {i_run}/{n_total}", unit=f"x{chunk} samples"):
            k_run, key = jr.split(k_run)
            state, samples = run_fn(jr.split(key, n_chains), state, conf)
            samples['init_field'] = np.float32(to_field(samples.pop('init_mesh_')))
            out.append(tree.map(np.asarray, samples))
            tqdm.write(f"  mean log density {np.mean(samples['logdensity'][:, -1]):.6g}, "
                       f"MSE per dim {np.mean(samples['mse_per_dim']):.2e} (target {desired_energy_var:.0e})")
        samples = tree.map(lambda *x: np.concatenate(x, 1), *out)
        np.savez(out_dir / f"run_{i_run}.npz", **samples)
        pdump((state, conf), out_dir / "last_state.p")
    return n_total


def posterior(out_dir, n_runs, n_burn=0):
    """Post-processing: concatenate runs and drop the first n_burn samples of each chain. Returns the posterior mean of the
    initial field, the last sample of the first chain, the end-of-warmup field of the first chain, and the log-density
    traces (including burn-in)."""
    runs = [np.load(out_dir / f"run_{i}.npz") for i in range(1, n_runs + 1)]
    fields = np.concatenate([r['init_field'] for r in runs], 1)[:, n_burn:]
    logdens = np.concatenate([r['logdensity'] for r in runs], 1)
    warmup = np.load(out_dir / "warmup.npz")['init_field'][0]
    return {'mean': fields.mean((0, 1)), 'sample': fields[0, -1], 'warmup': warmup}, logdens


def forward(model, cond, field):
    """Evolve a real-space initial field (a=1) to z=0 with the model, noise-free (the model's gxy_mesh)."""
    model.reset()
    x_ = model.reparam(cond | {'init_mesh': jnp.fft.rfftn(field)}, inv=True)
    return model.predict(samples=x_, hide_det=False)['gxy_mesh']


def plot_trace(model, true, out_dir, n_runs, path, n_k=4):
    """Large-scale transfer function of every saved sample against the true initial field, per chain, in the first n_k
    bins (one fundamental mode wide): shows whether the chains' large-scale amplitude relaxes over the run."""
    kf = 2 * np.pi / np.min(model.box_shape)
    fields = np.concatenate([np.load(out_dir / f"run_{i}.npz")['init_field'] for i in range(1, n_runs + 1)], 1)
    ts = np.array([[np.asarray(model.powtranscoh(true, f, kedges=kf)[2])[:n_k] for f in chain] for chain in fields])
    ks = np.asarray(model.powtranscoh(true, fields[0, 0], kedges=kf)[0])[:n_k]
    fig, axes = plt.subplots(1, n_k, figsize=(4 * n_k, 3.5), layout='constrained', sharey=True)
    for i, ax in enumerate(axes):
        [ax.plot(t[:, i], alpha=0.8) for t in ts]
        ax.axhline(1, color='k', lw=0.5)
        ax.set(xlabel='saved sample', title=f'$k$ = {ks[i]:.3f} $h$/Mpc')
    axes[0].set(ylabel='$T(k)$ vs true initial field')
    plt.savefig(path, dpi=150)
    plt.show()


def autocorr_time(x, c=5.):
    """Integrated autocorrelation time along axis 1 of x (chains, samples, n), from the chain-averaged autocorrelation,
    with Sokal's adaptive window (smallest M with M >= c tau(M)); set to tau(n/2) where no window is found."""
    n = x.shape[1]
    x = x - x.mean(1, keepdims=True)
    f = np.fft.rfft(x, n=2 * n, axis=1)
    acf = np.fft.irfft(f * f.conj(), axis=1)[:, :n].mean(0)
    taus = 1 + 2 * np.cumsum(acf[1:] / acf[:1], 0)  # tau(M), M = 1..n-1
    ok = np.arange(1, n)[:, None] >= c * taus
    return taus[np.where(ok.any(0), ok.argmax(0), n // 2), np.arange(x.shape[2])]


def mixing(model, out_dir, n_runs, thinning, path, n_burn=0, n_modes=128, seed=0):
    """Mixing of the initial-field Fourier modes: integrated autocorrelation time (in sampler steps) and effective sample size
    of the real and imaginary parts of up to n_modes random modes per k_f-wide k bin (bins as in plot_test), medians per bin.
    Estimates need chains much longer than tau (dotted line: tau = 1/50 of the steps per chain); for longer tau they are
    biased low, so treat them as lower limits on tau."""
    kf = 2 * np.pi / np.min(model.box_shape)
    fields = np.concatenate([np.load(out_dir / f"run_{i}.npz")['init_field'] for i in range(1, n_runs + 1)], 1)[:, n_burn:]
    n_chains, n = fields.shape[:2]
    freqs = [np.fft.fftfreq, np.fft.fftfreq, np.fft.rfftfreq]
    k = np.sqrt(sum(np.meshgrid(*[(2 * np.pi * f(m, l / m))**2 for f, m, l in zip(freqs, model.mesh_shape, model.box_shape)],
                                indexing='ij'))).ravel()
    ibin = np.floor(k / kf).astype(int)
    rng, bins = np.random.default_rng(seed), np.arange(1, int(np.pi * np.min(model.mesh_shape) / np.max(model.box_shape) / kf))
    sel = [rng.permutation(np.flatnonzero(ibin == b))[:n_modes] for b in bins]
    idx = np.concatenate(sel)
    modes = np.array([[np.fft.rfftn(f).ravel()[idx] for f in chain] for chain in fields])
    del fields
    # in steps, floored at the thinning interval: shorter times are not resolved by the saved samples
    tau = np.split(np.maximum(autocorr_time(np.concatenate([modes.real, modes.imag], -1)), 1.) * thinning, 2)  # real, imag
    edges = np.cumsum([len(s) for s in sel])[:-1]
    tau_b = np.array([np.median(np.concatenate(t)) for t in zip(*[np.split(t, edges) for t in tau])])
    ks, ess = np.array([k[s].mean() for s in sel]), n_chains * n * thinning / tau_b
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    ax0.semilogy(ks, tau_b, 'o-')
    ax0.axhline(n * thinning / 50, color='k', ls=':', lw=1)
    ax0.set(xlabel='$k$ [$h$/Mpc]', ylabel=r'$\tau_{\rm int}$ [steps]', title='autocorrelation time (median per bin)')
    ax1.semilogy(ks, ess, 'o-')
    ax1.set(xlabel='$k$ [$h$/Mpc]', ylabel='ESS', title=f'effective samples ({n_chains} chains x {n * thinning} steps)')
    plt.savefig(path, dpi=150)
    plt.show()
    print("k [h/Mpc]:   " + " ".join(f"{x:6.3f}" for x in ks[:8]) + "\ntau [steps]: " + " ".join(f"{x:6.0f}" for x in tau_b[:8])
          + "\nESS:         " + " ".join(f"{x:6.1f}" for x in ess[:8]), flush=True)
    return ks, tau_b, ess


def plot_test(model, cond, true, true_z0, fields, fields_z0, path, title='', z_init=8., slab=20., axis=1):
    z_obs = 1 / model.a_obs - 1
    """Row 1: true linear field and posterior-mean reconstructed initial field, both scaled to z_init, and their difference.
    Row 2: true non-linear z=0 field (noise-free) and the mean reconstruction forward-modelled to z=0 with the inference
    model (for Kaiser just the linear field at z=0), and their difference. Differences are in units of the true field's rms.
    Row 3: power spectra of the true linear and non-linear z=0 fields, the forward-modelled reconstructions (solid) and the
    reconstructed initial fields (dashed, linear at z=0), then
    transfer function and cross-correlation of the forward-modelled reconstructions against the true non-linear field
    (solid) and of the reconstructed initial fields against the true linear field (dashed; growth factors cancel, so this
    is the same at z=8 and z=0).
    `fields`/`fields_z0` hold 'mean' and, if present, 'sample' and 'warmup'; only the mean is shown in the slices."""
    cell = np.array(model.box_shape) / np.array(model.mesh_shape)
    sli = max(1, round(slab / cell[axis]))
    labels = [f'${c}$ [Mpc/$h$]' for i, c in enumerate('xyz') if i != axis]
    cosmo = get_cosmology(**{k: cond[k] for k in ('Omega_m', 'sigma8')})
    growth = a2g(cosmo, 1 / (1 + z_init)) / a2g(cosmo, 1.)
    fig, axes = plt.subplots(3, 3, figsize=(13, 12), layout='constrained')
    fig.suptitle(title)
    k_, colours = '$k$ [$h$/Mpc]', {'mean': 'C0', 'sample': 'C1', 'warmup': 'C2'}
    kf = 2 * np.pi / np.min(model.box_shape)  # bins one fundamental mode wide

    def slice_row(row, tru, rec, name):
        vlim = tuple(np.quantile(tru, [0.005, 0.995]))
        diff = (rec - tru) / np.std(tru)
        for ax, (lab, f, vl) in zip(row, [(f'true {name}', tru, vlim), (f'reconstructed {name} (mean)', rec, vlim),
                                         ('(reconstructed $-$ true) / rms(true)', diff, (-3., 3.))]):
            plt.sca(ax)
            plot_mesh(f, model.box_shape, sli, axis=axis, vlim=vl)
            ax.set(xlabel=labels[0], ylabel=labels[1], title=f"{lab}, ${'xyz'[axis]}<{sli * cell[axis]:g}$")

    slice_row(axes[0], growth * true, growth * fields['mean'], f'linear, z={z_init:g}')
    slice_row(axes[1], true_z0 - 1, fields_z0['mean'] - 1, f'non-linear, z={z_obs:g}')
    g_obs = a2g(cosmo, model.a_obs) / a2g(cosmo, 1.)  # scale linear fields to z_obs for the power spectra

    ax_p, ax_t, ax_r = axes[2]
    for f, c, lab in [(g_obs * true, 'k--', f'true linear, z={z_obs:g}'), (true_z0 - 1, 'k', f'true non-linear, z={z_obs:g}')]:
        ks, p = model.spectrum(f, kedges=kf)
        ax_p.plot(ks, ks * p, c, label=lab)
    ts = [np.ones(1)]
    for kind, f in fields_z0.items():
        ks, p, t, r = model.powtranscoh(true_z0 - 1, f - 1, kedges=kf)
        _, _, t_lin, r_lin = model.powtranscoh(true, fields[kind], kedges=kf)
        ax_p.plot(ks, ks * p, color=colours[kind], label=f'reconstructed {kind}, z={z_obs:g}')
        ks, p_lin = model.spectrum(g_obs * fields[kind], kedges=kf)
        ax_p.plot(ks, ks * p_lin, '--', color=colours[kind], label=f'reconstructed {kind}, linear')
        ax_t.plot(ks, t, color=colours[kind], label=kind)
        ax_r.plot(ks, r, color=colours[kind])
        ax_t.plot(ks, t_lin, '--', color=colours[kind])
        ts += [np.asarray(t), np.asarray(t_lin)]
        ax_r.plot(ks, r_lin, '--', color=colours[kind])
    ax_t.axhline(1, color='k', lw=0.5)
    ax_t.plot([], [], 'k-', label=f'vs true non-linear, z={z_obs:g}')
    ax_t.plot([], [], 'k--', label='vs true linear')
    ax_t.legend(fontsize=8)
    ax_p.set(xlabel=k_, ylabel='$kP(k)$ [Mpc/$h$]$^2$', title=f'power spectra, z={z_obs:g}')
    t_lo, t_hi = np.min(np.concatenate(ts)), np.max(np.concatenate(ts))
    ax_t.set(xlabel=k_, ylabel='$T(k)$', ylim=(t_lo - 0.1 * (t_hi - t_lo), t_hi + 0.1 * (t_hi - t_lo)), title='transfer function')
    ax_r.set(xlabel=k_, ylabel='$r(k)$', ylim=(0, 1.02), title='cross-correlation')
    ax_p.legend(fontsize=8)
    plt.savefig(path, dpi=150)
    plt.show()


if __name__ == "__main__":
    print(jdevices())
    truth_dir = Path(__file__).resolve().parent / "save_dir"

    # Test case: observation 'paper' (self-specified reproduction of Simon-Onfroy et al. 2025: data drawn from the inference
    # model itself, repo default configuration, see paper_setup), 'synthetic' (the truth's z=0 field Fourier-truncated onto the
    # inference mesh, plus Gaussian noise), 'self' (the inference model applied to the truth's initial field, plus the same
    # Gaussian noise: no model error) or 'particles' (counts of the saved particle subset), and inference model
    # 'kaiser' (Wiener filter), 'lpt' or 'nbody'
    obs_mode, evolution, lpt_order = 'synthetic', 'nbody', 2  # lpt_order for 'lpt' with synthetic/particles ('paper': 1LPT)
    n_mesh, n_chains, n_runs = 64, 4, 1  # inference mesh per side (the truth can be run on a finer mesh)
    paper_box = 640.  # 'paper' box size [Mpc/h] (paper: 320) on the 64^3 mesh
    start = 'anneal'  # chain starts: 'kaiser' (Kaiser posterior draws) or 'anneal' (annealed MAP from those draws)
    resume = False  # continue the chains in out_dir from last_state.p (no warmup), adding n_runs runs
    density = 1e-3  # tracer number density [(Mpc/h)^-3] setting the noise (and subsample for 'particles'); None: all saved particles

    # Sampler (paper's settings except where noted): EEVPD 1e-6, blackjax default initial step. Warmup only tunes the step size
    # (L is set from eval_per_ess), so 2^8 steps suffice from an annealed start (paper: 2^10). Thinning 64 ~ the shortest mode
    # autocorrelation time, so little information is lost. 8192 sampling steps per chain.
    sampler_kw = dict(n_warmup=2**8 if start == 'anneal' else 2**10, desired_energy_var=1e-6, step_size0=None,
                      eval_per_ess=1e3, n_samples=128, thinning=64, n_runs=n_runs, resume=resume)
    tag = ("" if evolution != 'lpt' or obs_mode == 'paper' else f"_{lpt_order}") + ("_anneal" if start == 'anneal' else "")

    if obs_mode == 'paper':
        out_dir = truth_dir / "infer_init" / f"paper_{evolution}_L{paper_box:g}{tag}"
        model, cond, true, true_z0, obs = paper_setup(evolution=evolution, box=paper_box)
    else:
        out_dir = truth_dir / "infer_init" / (f"{obs_mode}_{evolution}" + ("" if density is None else f"_n{density:g}") + tag)
        truth = dict(np.load(truth_dir / "truth.npz"))
        conf = ysafe_load(truth_dir / "model.yaml") | {'mesh_shape': 3 * [n_mesh]}
        pos = truth['pos']
        if density is not None:  # random subset of the saved particles at the requested density
            n_keep = int(density * np.prod(conf['box_shape']))
            assert n_keep <= len(pos), f"requested density needs {n_keep} tracers, only {len(pos)} saved"
            pos = pos[np.random.default_rng(0).choice(len(pos), n_keep, replace=False)]
        obs, noise_var = make_obs(pos, conf['mesh_shape'], conf['box_shape'])  # sets the noise level in both modes
        print(f"{len(pos)} tracers, {1 / noise_var:.3g} per cell", flush=True)
        model, cond = build_model(conf, truth, noise_var, evolution=evolution, lpt_order=lpt_order,
                                  deconv={'synthetic': 2, 'self': 2, 'particles': 1}[obs_mode])
        true, _ = true_init(model, cond, truth)
        # truth's noise-free z=0 field on the inference mesh, for comparison with the forward-modelled reconstructions
        true_z0 = resample(deconv_paint(jnp.asarray(truth['final_field'], dtype=float), order=2), model.mesh_shape)
        if obs_mode == 'synthetic':
            obs = make_synthetic(truth, conf['mesh_shape'], noise_var)
        elif obs_mode == 'self':  # data from the inference model itself, same truth initial field, noise level and noise seed
            true_z0 = forward(model, cond, true)
            obs = true_z0 + noise_var**.5 * jr.normal(jr.key(1), true_z0.shape)
    out_dir.mkdir(parents=True, exist_ok=True)
    init, kaiser_mean = kaiser_init(model, obs, n_chains)

    if evolution == 'kaiser':  # linear Gaussian model: analytic posterior, no sampling
        fields = {'mean': kaiser_mean, 'sample': field_fn(model, cond)(init['init_mesh_'][0])}
    else:
        if start == 'anneal' and not resume:
            init = anneal_init(model, obs, cond, init)
        n_runs = infer_init(model, obs, cond, out_dir, init, **sampler_kw)
        # burn-in: ~500 steps from an annealed start (drop 1/8 of the samples), long from Kaiser draws (drop the first half)
        n_burn = n_runs * sampler_kw['n_samples'] // (8 if start == 'anneal' else 2)
        plot_trace(model, true, out_dir, n_runs, out_dir / "trace.png")
        mixing(model, out_dir, n_runs, sampler_kw['thinning'], out_dir / "ess.png", n_burn=n_burn)
        fields, _ = posterior(out_dir, n_runs, n_burn=n_burn)
    fields_z0 = {k: forward(model, cond, v) for k, v in fields.items()}  # reconstructions evolved to a_obs
    np.savez(out_dir / "result.npz", **{k: np.float32(v) for k, v in fields.items()},
             **{f'{k}_z0': np.float32(v) for k, v in fields_z0.items()})
    title = f"obs: {obs_mode}, model: {evolution}" + (f" (order {lpt_order})" if evolution == 'lpt' and obs_mode != 'paper' else "")
    plot_test(model, cond, true, true_z0, fields, fields_z0, out_dir / "result.png", title=title)
