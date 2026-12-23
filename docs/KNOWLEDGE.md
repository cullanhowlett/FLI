# FLI knowledge base

What the first exploration phase (Sept–Dec 2026) established. The code it refers to is on branch
`archive/v0-exploration` (tag `v0-exploration`), not on `main`, which was reset to the original public code (upstream
`c0dd8cf`). Read a file there with `git show v0-exploration:<path>`. Treat this file as evidence and lessons for planning;
nothing here is a frozen contract.

## Setup and environment
- `pip install -e .` in Python 3.10–3.12; `brew install graphviz` for `model.render()`.
- jax_cosmo imports `pkg_resources`: needs `pip install "setuptools<81"`.
- blackjax internals are imported (`progress_bar.gen_scan_fn`, `mcmc.adjusted_mclmc_dynamic`); they import and run with
  blackjax 1.3 (2026-12-18).
- Exploration notes said numpyro >= 0.19 rejects `DetruncTruncNorm` (`high=inf`). Not reproduced on 2026-12-18: env `FLI`
  (Python 3.10, jax 0.6.2, numpyro 0.19.0, blackjax 1.3) gives a finite default-model log density and gradient at 16³,
  and MCLMC warmup and thinned runs work. No pins needed so far.
- Upstream notebook bug: the NUTS/HMC branch imports `flbench.flbench.samplers`.
- PyCharm Community opens notebooks read-only: work in `.py` scripts.

## Forward-model and painting pitfalls (all fixed in the archive; must be redone on main)
- Particle lattice on CIC nodes gives a half-cell phase error that decorrelates grid-scale modes and worsens with PM
  steps. Fix: lattice at cell centres (`+0.5` in `FieldLevelModel.evolve`).
- PM forces: painted fields need deconvolving by the paint+read CIC window (sinc^4); fields read at the lattice
  (initial velocities, LPT) by the exact cell-centre window prod cos(k_i/2) (Nyquist planes zeroed). This read kernel
  amplifies near-Nyquist modes up to ~8000x (32% of modes >10x): never deconvolve then square.
- `lagrangian_weights`: the deconvolve-then-CIC-read version corrupted the shear term (std 590 vs correct 0.40). Correct
  approach: evaluate every term exactly at the cell-centre lattice with a half-cell Fourier shift, exp(i k·1/2) with
  Nyquist planes zeroed; skipping zero-bias shear/Laplacian terms (lax.cond) cut the 1LPT gradient 0.36 s -> 0.22 s.
- N-body velocities: growth-time units, physical v = a H(a) f(a) g(a) vel × cell size.
- Shot noise: lattice-based simulations are sub-Poisson; subtracting V/N over-corrects (wrong at 640 Mpc/h, 64^3).
- Validation reached: 512 Mpc/h, 128^3, 5 PM steps within ~10% of halofit to k~0.7 h/Mpc; 640 Mpc/h, 64^3:
  P_nbody/P_lin = 0.91–1.0 up to k_Nyq.

## Data / observation model
- Truth: 640 Mpc/h, 256^3 BullFrog N-body at a=1 (`make_truth`), 10% particle subset saved with velocities.
- Observations on a 64^3 inference mesh: synthetic = truth z=0 field CIC-deconvolved at 256^3, Fourier-truncated,
  + Gaussian noise 1/n_bar; particles = NGP counts of a random subset (model mesh then deconvolved by one sinc so it
  carries the NGP window; compare against a truth carrying the same window).
- Noise model: variance 1/n_bar per cell (not (1-f)/n_sub). Counts (NGP), not CIC-deconvolved counts, avoid noise
  amplification.

## Sampler findings (MCLMC, kaiser_dyn preconditioning)
- Reproduced Simon-Onfroy et al. 2025 (arXiv:2504.20130) self-specified test (64^3, 1LPT, RSD, b1=1, n=1e-3, a=0.5) at
  320 and 640 Mpc/h: T~1, correct P(k), and the calibration check r_sample ≈ r_mean^2 (Gaussian posterior:
  r_mean = sqrt(W), r_sample = W; e.g. k=0.3: 0.76^2 = 0.58 vs 0.58).
- Kaiser-start collapse: from Kaiser draws the first ~64 MCLMC steps drag large-scale T to ~0.2 (upstream code does the
  same); recovery takes ~1e4 steps (tau ~ 6000 steps at k=0.025).
- Fix: annealed optimisation start (`anneal_init`): Adam on the log posterior with the likelihood residual
  Gaussian-smoothed on radius R (8 -> 0.4 cells geometric, linear ramp to 0, exact stage at lr/10), stopping at
  chi^2/cell <= threshold (discrepancy principle). Without the ramp the stop overshoots any threshold.
- MAP overshoot (mirror of the collapse): optimising towards the MAP shrinks small scales and inflates large scales
  (T up to 1.8 in the lowest bin); MCLMC removes it in ~500 steps.
- Mechanism behind both: non-Gaussian coupling of large-scale amplitude to small-scale variance.
- Mixing: per-mode tau ~400 steps at k=0.03 to ~60 at k=0.6 (paper test); low-k slowdown comes from non-Gaussian
  coupling (preconditioning makes the linear posterior ~unit width at all k). Runs are only checkpoints.
- Diagnostics worth keeping: T/r vs true linear and non-linear fields in k_f bins, per-sample T traces in the lowest
  bins, per-mode integrated autocorrelation time (Sokal window, floored at the thinning), split-Rhat on bin T.

## Model-error findings (64^3 models vs the 256^3 N-body truth, n=1e-3)
- True IC through each model, residual power / noise power at k = 0.045, 0.081, 0.120, 0.158, 0.197, 0.236, 0.276:
  1LPT 0.03 0.06 0.08 0.12 0.16 0.22 0.36; 2LPT 0.00 0.01 0.03 0.05 0.10 0.17 0.32; PM 5 steps 0.01 0.03 0.07 0.13
  0.21 0.31 0.46 (10 and 20 steps worse). chi^2/cell of the truth ~1.5 for all.
- The 64^3-particle PM model is less accurate than 2LPT and degrades with steps (grid-scale growth deficit, particle
  undersampling): N-body inference needs particles separated from the mesh first. PM gradient ~8x 2LPT.
- Posterior T vs true linear: 1LPT 1–3% high at k=0.04–0.2 (missing growth, compensated by inflated ICs); 2LPT within
  ~1%. r identical for both (0.86 at k=0.1, 0.17 at k=0.31).
- 2LPT on N-body data: the two lowest k_f bins drift (T(0.014) 1.06 -> 1.12 over 4 runs, split-Rhat 1.8, tau ~4000
  steps). The same setup without model error (`self` data) shows no drift, 6x faster mixing and higher r.
  Conclusion: low-k drift, slow mixing and part of the r loss come from model error, likely via small/large-scale
  coupling. Candidate mitigations: better forward model; likelihood restricted or smoothed to large scales (untested).
- Annealed best fits at equal chi^2: PM cannot reach chi^2/cell = 1 (floor ~1.005) and inflates large scales
  (T ~1.34 in the lowest bin); longer LPT optimisation barely changes LPT's large scales.

## Validation criteria: ideal-sampler null distribution (2026-12-18)
- `scripts/criteria_null.py`: exact linear-Kaiser posterior draws at the T1 setup (640 Mpc/h, 64³, b1=1, n=1e-3, a=0.5,
  RSD), 1000 truth + noise realizations × 100 samples, k_f bins with k < k_Nyq/2 (16 bins).
- The posterior-mean T misses 1 by about one posterior width, because the noise realization shifts the whole posterior:
  sd(<T> − 1) = 0.038 (lowest bin, 18 modes), 0.019, 0.017, 0.013, ... 0.007 at k ≈ 0.14 h/Mpc. ESS ≥ 100 makes the
  sampling error negligible next to this.
- Fixed tolerances fail an ideal sampler: 0.02/0.03 (two lowest bins) passes 24% of realizations; 0.02 everywhere 15%.
- z = (<T> − 1)/σ_T is N(0, 1) in every bin (sd 1.00–1.06). |z| ≤ 3 per bin: ideal pass 95%; flags a uniform T bias of
  1% / 2% / 5% with probability 0.44 / 0.99 / 1.00. Adding |mean z over bins| · √n_bins ≤ 3 (sd 1.04): ideal pass 94%,
  flags 1% / 2% with 0.92 / 1.00.
- r_sample − r_mean² scatters by 0.002–0.005 per bin: |dr| ≤ 0.015 passes 99% (failures only in the lowest bin).
- C-χ (same linear setup, separate simulation not in `criteria_null.py`, 200 realizations × 100 samples): q = residual
  power / noise power has mean 1.00 in every bin for exact samples; over data sets it scatters by 0.036 (lowest bin), 0.018,
  0.017, ... 0.005 at k ≈ 0.14 h/Mpc, and by 0.002 (R = 6.4 Mpc/h) to 0.010 (40 Mpc/h) when smoothed. A fixed ±0.05 per bin
  fails an ideal sampler 19% of the time (80 realizations).
- The linear scatter of q does not carry over to 1LPT. From 22 data sets (32³, 10 Mpc/h cells, otherwise T1; 2 chains × 5120
  steps after 1024 of burn-in): mean of q consistent with 1 in every bin, scatter 0.39–0.59 · √(2/n_modes) with no trend in
  k, and 0.43–0.58 · √(2/n_eff) when smoothed, against ~0.13 in the linear model. The true field is a typical sample (rms z of
  its q among the samples 0.7–1.4 per bin). The first C-χ limits, 0.5·√(2/n_modes) and 0.03, failed 21 of the 22; those now
  adopted, 1.5·√(2/n_modes) and 1.5·√(2/n_eff), fail 1 of 22.
- Likely reason: at T1 the prediction from the posterior-mean field leaves q = 0.43 (R = 6.4 Mpc/h) and the sample scatter adds
  0.57; in the linear model the first part is only ~0.1, so less of each data set's own noise stays in q.
- Response of C-χ to errors put into the T1 samples, as shift of q / limit (largest smoothed one): posterior width −2% 1.3,
  −5% 3.3, no scatter 34; amplitude −2% 0.2, −5% 1.6.
- χ²/cell = 1 does not imply a fit at the noise level on each scale: the annealed start at T1 has residual/noise power 0.35
  for k < k_Nyq/2, 0.76 up to k_Nyq and ≥ 1.26 beyond.
- Caveat: the C-T and C-r numbers are for a linear Gaussian posterior; the 1LPT posterior of T1 is mildly non-Gaussian.

## T1 results (data seed 0, 2026-12-18 to 20, commit `c6c833f`)
- 4 annealed chains, 2 runs of 8192 steps (65 min each on a quiet laptop), 1/8 burn-in. C-r (0.003), C-R (1.008), C-ESS (138 in
  the lowest bin) and C-χ (new limits) pass; C-T fails in one bin of 15: T = 1.022, z = 3.2 at k = 0.147 h/Mpc, the same in
  both runs and all chains, so not sampling noise. All other bins are within 2σ. After one run, C-R (1.073) and C-ESS (92)
  still failed in the lowest bin: T1 needs two runs.
- The 22 data sets above show no T bias near that scale (mean z 0.17 ± 0.12 at k = 0.12–0.16 h/Mpc), but at 32³.

## T1 results (data seed 1, 2026-12-20 to 21, commit `35d9452`): pass
- Same settings, 4 runs (~1 h each on a quiet laptop), 1/8 burn-in. All five criteria pass: C-T worst z = 2.09 (k = 0.098),
  C-r 0.002, C-R 1.022 and C-ESS 249 (both lowest bin), C-χ within every limit. At k = 0.147 h/Mpc, T = 1.003 (z = 0.4).
- After 2 runs, C-R failed in the lowest bin (1.095): all four chains rose by ~0.008 between the run halves. Mean T in that
  bin per run: 0.995, 1.004, 1.002, 1.001, i.e. still settling during run 1, then level. τ of the bin's T ~800 steps.
  Burn-in of 1/8 can be too short for the lowest bin: allow ~1 run (8192 steps).
- On the largest scales, smoothed C-χ is below 1 for both seeds (0.964, 0.922 at R = 40 Mpc/h; within limits), and
  slightly so on average over the 22 data sets at 32³. Mild; to watch.

## T1 from Kaiser draws (data seed 1, 2026-12-21 to 22, commit `fadbc83`)
- 4 chains, no annealing, 4 runs. The chains collapse to T ≈ 0.12, 0.2, 0.28 in the three lowest bins, then recover: lowest-bin
  T per run 0.46, 0.85, 0.97, 0.99, the shortfall falling ~4× per run (8192 steps). From k ≈ 0.04 h/Mpc up, T(k) and r(k)
  over runs 3–4 match the annealed chains closely; no sign of a second mode.
- The warmup tunes the step size where it starts: from Kaiser draws it ran during the collapse and gave 2.3 against 13 from
  the annealed start (energy error 1e-9 per dimension against the 1e-6 target), so τ of the lowest bin's T was ~1700 steps
  against ~800. Starts far from the posterior need the step size re-tuned after burn-in.
- Restart from the end of those 4 runs with a new warmup (commit `27e0880`): step size 9.5, energy error 7e-8 per
  dimension, τ of the lowest bin ~600 steps (median over modes). After 2 burn-in runs, over 2 runs kept: all five criteria
  pass (C-T worst z 2.20, C-R 1.036, C-ESS 110, all lowest bins); split-R̂ with the annealed chains ≤ 1.027; T(k) and r(k)
  agree with the annealed run to ~0.001. The chains started at T ≈ 1, so the evidence that the start does not matter is
  the first run's recovery; this run shows where it ends.
- 64³ needs 64-bit: float32 rounding alone gives an energy error of 2e-6 per dimension, above the 1e-6 target.

## Practical lessons
- Each laptop LPT run of 8192 MCLMC steps × 4 chains ~2 h (64^3); PM ~8x per gradient.
- XLA compile time, not run time, dominates short MCLMC runs (16³, CPU, 2026-12-18): compile 0.8 s for the gradient,
  1.4 s for one step, 102 s for an 8-sample `run_inference_algorithm` scan, 512 s for the nested thinning scan; each
  then runs in < 0.05 s. Cause: two XLA passes, `constant_folding` and `simplify-while-loops`, which repeatedly traverse or
  rebuild the large nested loops. Disabling both compiles the thinned scan in 19 s, with the same log density. Per function:
  `jit(f).lower(...).compile({'xla_disable_hlo_passes': 'constant_folding,simplify-while-loops'})`, as in
  `tests/test_inference.py`. Not used in `flbench`: the effect on run time, and the compile time at 64³, are unmeasured.
- Claude Code runs on the laptop (env `FLI`) and can run tests itself; the earlier cloud-workspace limits no longer apply.

## Open questions carried forward
- Does a likelihood restricted to large scales remove the low-k drift?
- Particle-mesh separation (ptcl_shape vs mesh_shape) for an accurate PM model.
- Remaining grid-scale growth deficit (force deconvolution assumes sinc^4 while particles stay near the lattice).
- Using velocities as data (likelihood extension); AbacusSummit IC availability/normalisation.
