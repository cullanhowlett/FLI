# FLI — project notes

Fork of [hsimonfroy/benchmark-field-level](https://github.com/hsimonfroy/benchmark-field-level) (`upstream` remote),
being substantially modified. Package: `flbench`. Origin: `git@github.com:cullanhowlett/FLI.git`.

## Goal
Field-level reconstruction of the initial (linear) density field from final (z=0) tracer positions and velocities.
Test on synthetic N-body truths first, then on AbacusSummit: z=0 halos (pos, vel) vs. the Abacus initial density
fields (or the z~8 snapshot of halos / 10% particle subsets as a fallback reference).

## Workflow
- Claude edits files directly in the local repo; Cullan runs code on his laptop (PyCharm, conda env `FLI`, CPU JAX).
- Heavy runs (large meshes, sampling) go on the HPC, without an agent.
- PyCharm Community opens notebooks read-only, so work in `.py` scripts; the notebooks in `examples/` are upstream reference.
- Code style: concise, no unnecessary docstrings/scaffolding, lines up to ~130 chars, helpers/comprehensions over repetition.

## Environment
- `pip install -e .` in a Python 3.10–3.12 env; `brew install graphviz` for `model.render()`.
- jax_cosmo imports `pkg_resources`: needs `pip install "setuptools<81"`.
- Code imports blackjax internals (`progress_bar.gen_scan_fn`, `mcmc.adjusted_mclmc_dynamic`); pin `blackjax==1.2.5` if they break.
- Newer numpyro (>=0.19) rejects `DetruncTruncNorm` (`high=inf`); numpyro 0.18 / jax 0.6 known to work.

## Scripts
- `examples/make_truth.py`: N-body truth at a=1 (`evolution='nbody'`, BullFrog). Saves to `examples/save_dir/` (git-ignored):
  `truth.npz` with `init_field` (linear delta, real space, normalised to a=1; scale by D(z)/D(0) for other epochs),
  `final_field` (z=0 real-space 1+delta, CIC from all particles), `pos` [Mpc/h] and `vel` [km/s] for a random `frac` subset,
  true params, `seed`, `frac`, `config` (str(model)); plus `model.yaml`. If a saved truth matches the current config/params/seed/frac
  it is reloaded and only the plots are remade (`remake=True` forces a rerun). Plots: thin-slab slices (`slab`, `axis`) with
  mass-weighted velocity arrows from the saved subset, P(k) vs linear/halofit (Poisson shot noise not subtracted by default:
  lattice ICs are sub-Poisson), velocity histograms.

- `examples/infer_init.py`: infers the initial field (cosmology/biases fixed). One test case per run, set in `__main__`:
  - `obs_mode` 'paper' (self-specified reproduction of Simon-Onfroy et al. 2025, arXiv:2504.20130: repo default config, 320 Mpc/h,
    64^3, a_obs=0.5, 1LPT, RSD, b1=1, n=1e-3; data drawn from the inference model, `paper_setup`; box set by `paper_box`,
    currently 640). Sampler: 4 chains, 1 run of 128 samples x thinning 64 (8192 steps), warmup 2^8 from an annealed start
    (it only tunes the step size; L = 0.4 eval_per_ess/2 step), EEVPD 1e-6; burn-in 1/8 (annealed) or 1/2 (Kaiser start).
    Runs are only checkpoints (state carries over, no recompilation); several runs help only with HPC walltime + `resume`.
    'synthetic' (the truth's z=0 field, CIC-deconvolved and Fourier-truncated onto the inference mesh `n_mesh`, + Gaussian noise
    at 1/n_bar) or 'particles' (NGP counts of the saved subset at `density`).
  - `evolution` 'kaiser' (analytic Wiener filter, no sampling), 'lpt' or 'nbody' (MCLMC).
  - `start` 'anneal' (default; `anneal_init`) or 'kaiser' (Kaiser posterior draws); `resume=True` continues the chains in
    `out_dir` from `last_state.p` (no warmup), appending `run_{i}.npz`.
  - Synthetic/particles: model mesh CIC-painted then deconvolved fully (`deconv=2`, synthetic) or by one sinc factor
    (`deconv=1`, NGP counts); Gaussian likelihood, variance 1/n_bar per cell, no RSD, zero Lagrangian bias.
  - Output in `save_dir/infer_init/{case}[_anneal]/`: `result.png` (z=8 linear and z_obs non-linear slices, P(k), T(k), r(k) in
    k_f-wide bins, posterior mean from the second half of the samples), `trace.png` (T(k) per saved sample in the first 4 k_f
    bins), `ess.png` (integrated autocorrelation time / ESS per k bin after burn-in, see `mixing`; tau floored at the
    thinning interval, which the saved samples cannot resolve). Sampler settings are shared by all cases; `lpt_order` sets
    the LPT order for synthetic/particles (dir suffix, e.g. `synthetic_lpt_n0.001_1_anneal`).
  - Synthetic, 640 Mpc/h 64^3, n=1e-3 (1 tracer/cell): the true initial field through 1LPT at a=1 gives chi^2/cell = 1.50 vs the
    synthetic N-body data (model error ~half the noise variance per cell); the annealed start stops at chi^2/cell 0.96.
  - `obs_mode='self'`: the synthetic setup with data = inference model applied to the truth initial field + the same noise
    (seed 1): isolates sampler/posterior behaviour from model error.
  - Validation check: for a near-Gaussian posterior r_sample(k) ~ r_mean(k)^2 (r_mean = sqrt(W), r_sample = W). Holds in the
    paper test (k=0.3: r_mean 0.76, r_mean^2 0.58, r_sample 0.58).

- `examples/anneal_fit.py`: annealed best fits (`anneal_init`, one Kaiser draw each) of several forward models (`models`:
  1LPT, 2LPT, PM) to the same data, `obs_mode` 'synthetic' or 'particles' (density as in infer_init); helpers imported from
  infer_init. `ref` (default 'PM') is fitted first without stopping and the others stop at its lowest chi^2/cell (equal
  goodness of fit; the 64^3 PM floors at ~1.01-1.02 and never reaches 1); `ref=None` uses `anneal_kw['chi2_stop']` for all
  (0: no stop). Output in `save_dir/anneal_fit/{obs_mode}_n{density}[_matchPM|_nostop]/`: `{model}.npz` (best-fit initial and z=0 fields, chi^2/cell history,
  T/r vs true linear and vs noise-free truth, residual power of the fit and of the true IC through the model, in units of
  the noise power) and `fits.png`. For particles the truth z=0 field carries the NGP window, like the deconv=1 model mesh
  (infer_init's particle plots still compare with the window-free truth). `fits.png`: P(k), T(k), r(k) as in plot_test, plus
  residual power and chi^2 history; `replot(out_dir)` remakes it from the .npz files.

## Findings
- Kaiser-start collapse: from Kaiser draws (T~1 on large scales), the first ~64 MCLMC steps (with or without warmup) drag
  the large-scale amplitude to T(k=0.025)~0.2 while small scales relax (start log p ~1.8e5 below typical), even in the
  self-specified paper test. Not caused by our code changes (upstream code behaves the same). The chains do recover, slowly
  from small to large scales: T(k=0.025) relaxes as 1 - 0.8 exp(-t/tau), tau ~ 6000 steps; k <= 0.044 needs ~10^4 steps.
- Fix: `anneal_init`, Adam ascent of `FieldLevelModel.smoothed_logpdf(params, r)` (log posterior with the likelihood residual
  Gaussian-smoothed on radius r [Mpc/h], plus exact chi^2/cell; model conditioned on obs, unblocked), with R from 8 to
  0.4 cells geometrically over 256 steps, linearly to 0 over 64, then exact steps at lr/10, stopping when chi^2/cell <=
  chi2_stop (default 1, discrepancy principle; seconds for 1LPT 64^3). Without the ramp and smaller final steps chi^2
  dropped from ~1.15 to <1 within a step or two at the jump to R=0, so the stop overshot any threshold (LPT stopped at
  0.96-0.98 for a 1.005 target); with them it lands within 0.006 (synthetic: 1LPT 0.999, 2LPT 1.003 at steps 266-267).
  Without stopping, LPT reaches chi^2/cell ~0.62 (fitting the noise) but its low-k T barely changes (1.066 vs 1.074). Starts above the typical set (MAP-like, small scales Wiener-shrunk); MCLMC expands the small scales within ~300 steps while large scales stay at T~1. Paper test then has no
  burn-in transient, T~1 and correct P(k) at all k, r_sample ~ r_mean^2.
- MAP overshoot (mirror of the collapse): optimising towards the MAP shrinks small scales and the large-scale amplitude rises
  (640 Mpc/h: T(lowest bin) 1.23 at chi^2/cell=1, 1.39 after 128 exact steps, 1.8 after 1024). MCLMC removes it in ~500
  steps as the small scales expand (1.23 -> 1.03 by step 256, ~1 by 512); covered by the 1/8 burn-in. At 320 Mpc/h ~1.04.
- Speed (1LPT 64^3, 2 cloud CPU cores): gradient 0.36 s -> 0.22 s after the lagrangian_weights rewrite. Remaining cost is
  mostly CIC painting (scatter; ~0.07 s with its gradient) and LPT. Next options: GPU (many chains nearly free), float32
  (only ~10% on CPU; energy-error precision risk with 2.6e5 dims), larger L for the slow low-k modes (untested).
- Mixing (paper test, annealed start, 2 chains x 4096 steps, `mixing`): per-mode integrated autocorrelation time falls smoothly
  from ~400 steps at k=0.03 to ~60 at k=0.6 (ESS ~20 -> ~130). These are lower limits (tau/chain length > 1/50 below
  k~0.5); the T(k) traces in the lowest bins wander on ~1000-step timescales. Per-bin power has similar tau to single modes.
  Kaiser-dyn preconditioning makes the latent posterior ~unit width for all k in the linear limit, so the low-k slowdown
  comes from non-Gaussian coupling. For ESS ~100 at the lowest k: ~2x10^4 steps per chain with 2 chains, or more chains.

- Synthetic (N-body z=0 data, 640 Mpc/h, 64^3, 1 tracer/cell), averaged sample T vs true linear field: 1LPT is 1-3% high at
  k=0.04-0.2 (missing non-linear growth, compensated by inflated initial amplitudes); 2LPT within ~1% (+1% at k=0.04-0.1,
  -2% at k>0.25). r(k) is the same for both (0.86 at k=0.1, 0.52 at 0.21, 0.17 at 0.31).
- 2LPT synthetic, 4 x 8192 steps: k>0.04 converged (split-Rhat <1.08); the two lowest k_f bins are not: T(k=0.014) climbs
  run by run 1.06 -> 1.12 in all chains (split-Rhat 1.8), tau ~4000 steps at the lowest k.
- Same run self-specified (`self`, no model error), 2 x 8192 steps: T = 1.00 +- ~1% at all k, no drift (T(0.014) 1.004 /
  1.002 in runs 1/2), split-Rhat <1.08 everywhere, tau ~650 steps at the lowest k, and higher r (0.90 at k=0.1, 0.59 at
  0.21, 0.25 at 0.31). So the low-k drift, most of the slow mixing and part of the r loss come from model error
  (2LPT vs N-body), not the sampler; likely via small-scale/large-scale coupling (wrong small-scale response to
  large-scale modes). Candidate mitigations: N-body forward model; likelihood restricted/smoothed to large scales.

- Model error of the 64^3 forward models vs the 256^3 N-body truth (true initial field, Fourier-truncated; noise-free data;
  P_res/P_noise at n=1e-3 for k = 0.045, 0.081, 0.120, 0.158, 0.197, 0.236, 0.276): 1LPT 0.03 0.06 0.08 0.12 0.16 0.22 0.36;
  2LPT 0.00 0.01 0.03 0.05 0.10 0.17 0.32; PM 5 steps 0.01 0.03 0.07 0.13 0.21 0.31 0.46; 10 steps worse (0.51 at 0.276),
  20 steps worse still (0.56). The 64^3-particle PM model is less accurate than 2LPT here and degrades with steps
  (grid-scale growth deficit / particle undersampling), so N-body inference needs the particle-mesh separation first.
  Gradient cost: 2LPT 0.23 s, PM 5 steps 1.86 s (2 cloud cores).

## Changes to upstream physics (and why)
- Particle lattice starts at cell centres (`+0.5` in `FieldLevelModel.evolve`). On CIC nodes the kernel has a kink, giving a
  half-cell phase error that decorrelated grid-scale modes and worsened with more steps.
- `pm_forces`: painted fields are deconvolved by the paint+read CIC window (sinc^4). Fields read at the Lagrangian lattice
  (initial velocities, LPT, other solvers) are deconvolved by the exact cell-centre window `lattice_read_kernel`
  (prod cos(k_i/2); Nyquist planes zeroed). `lagrangian_weights` evaluates all terms exactly at the
  cell-centre lattice with a half-cell Fourier shift (`lattice_shift_kernel`) instead of a deconvolved CIC read, and skips
  zero b_s2 / b_nabla2 terms (lax.cond). The earlier deconvolve-then-CIC-read version corrupted the shear term (std 590 vs
  0.40: near-Nyquist amplification of the deconvolution, squared before the read); b1, b2, b_nabla2 terms were exact.
- N-body velocities recorded as deterministic site `nbody_vel` (growth-time units dq/dg, mesh units;
  physical v = a H(a) f(a) g(a) vel * cell_size).
- Validation: 512 Mpc/h, 128^3, 5 steps agrees with halofit to ~10% up to k~0.7 h/Mpc (with V/N subtracted, which over-corrects
  somewhat). 640 Mpc/h, 64^3: P_nbody/P_lin = 0.91-1.0 up to k_Nyq without subtraction; subtracting V/N (1000 (Mpc/h)^3) is wrong here.

## Open items
- Large-scale mixing: longer chains / more chains for reliable tau at low k; test whether larger L (eval_per_ess) or a
  k-dependent mass matrix speeds up the lowest modes.
- Test ladder with annealed starts: synthetic and particles with LPT, then N-body (model error vs truth).
- Separate particle lattice from force/observation mesh (`ptcl_shape` vs `mesh_shape`): new config, lattice offset on the
  finer mesh, paint normalisation, generalised read kernel, IC padding. Proper fix for grid-scale force errors.
- Remaining grid-scale growth deficit: force deconvolution assumes sinc^4 while particles stay near lattice (cos^2).
- Shot noise: discreteness noise of lattice-based sims is sub-Poisson; no correct simple subtraction (Jing 2005 assumes Poisson).
- Known misspecification (64^3, 5-step PM vs 256^3 truth): model error exceeds Poisson noise for k > ~0.17 h/Mpc; candidate
  fixes are a Fourier-space likelihood with k_max and scale-dependent noise, or a better forward model.
- Velocities currently only enter via RSD; using them as data needs a likelihood extension.
- Check AbacusSummit IC availability/normalisation for the boxes used.
- Upstream notebook bug: NUTS/HMC branch imports `flbench.flbench.samplers`.
