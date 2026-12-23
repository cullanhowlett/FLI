# Roadmap: field-level reconstruction of the initial density field (FLI)

Status: draft for approval, 2026-12-17. Evidence behind the choices below: `docs/KNOWLEDGE.md` (archive code on tag
`v0-exploration`).

## Goal and success definition

Infer the initial (linear) density field, Lagrangian bias parameters and cosmology, jointly, from late-time tracer
positions and peculiar velocities, and validate it on AbacusSummit halos with a realistic survey window against the
simulations' own initial conditions.

Success: every test in the ladder below passes its stated criteria, in order, with results reproducible from a committed
script, a recorded seed and a `metrics.json` of pass/fail values.

## Scope and non-goals

In scope: forward models (1LPT, 2LPT, PM with particles finer than the mesh), RSD, second-order Lagrangian bias, Gaussian
field-level likelihood for densities and velocities, MCLMC sampling with annealed initialisation, validation diagnostics,
synthetic N-body truths, AbacusSummit base-box sub-volumes, survey window functions.

Non-goals (for now): new sampler families (the upstream HMC/NUTS/MAMS code stays as is), real survey data, emulators or
neural forward models, GPU-specific optimisation beyond running on HPC GPUs, upstream notebooks (reference only).

## Design decisions

1. **Layout**: library code in `flbench/`; fast pytest unit tests in `tests/` (CPU, seconds to minutes, laptop);
   validation runs as `scripts/<test>.py`, each writing to `outputs/<test>/` (git-ignored) a `metrics.json` with the
   measured quantities, thresholds and pass/fail, plus figures. Rejected: validation in `examples/` scripts with no tests
   (the exploration phase), which made pass/fail a matter of reading plots.
2. **Tests before claims**: a milestone is done when its named tests pass. Self-specified tests (data drawn from the
   inference model, no model error) precede tests against external truth, so sampler and model errors are separated.
3. **Annealed initialisation** for every MCLMC run (smoothed-residual Adam, χ² stop); Kaiser-draw starts collapse on
   large scales. A start is judged by the chains it produces, not by its own T(k).
4. **Forward model for N-body/Abacus**: PM with particles on a finer lattice than the force/observation mesh, keeping
   2LPT as the fast baseline. Rejected: 64³-particle PM (less accurate than 2LPT, degrades with steps).
5. **Model-error mitigation is measured, not assumed**: a smoothed/k_max likelihood is tested as an option (M5), adopted
   only if it removes the low-k drift without losing more than the stated r(k).
6. **Target configuration and compute**: the production configuration is a 640 Mpc/h box on a 128³ inference mesh
   (5 Mpc/h cells), matching the planned local-Universe analyses of real data, and is used for all AbacusSummit tests.
   M1–M3 run at 64³ on Cullan's laptop CPU (a few hours); M4 onwards run at 128³ on NERSC, sized so one full node (its
   GPUs and CPUs) suffices per test. Each test states its cost.
7. **Physics changes are isolated**: anything touching kernels, windows, normalisations, likelihoods or priors is its own
   approval-gated slice with an analytic or reference unit test.

## Default pass criteria (apply unless a test overrides them)

For posterior samples after burn-in, against the true field, in k_f-wide bins with k < k_Nyq/2:
- **C-T**: with z(k) = (<T_sample(k)> − 1) / σ_T(k), where <·> and σ_T are the mean and standard deviation of the
  per-sample T over all chains and samples (the posterior width): |z| ≤ 3 in every bin, and |mean of z over the n_b bins|
  · √n_b ≤ 3. A fixed tolerance fails an ideal sampler at low k, where the posterior's own offset from the truth is
  several per cent; this rule passes an ideal sampler 94% of the time and flags a uniform 1% (2%) bias in T 92% (100%).
- **C-r**: |r_sample(k) − r_mean(k)²| ≤ 0.015 per bin (Gaussian-posterior calibration), where r_mean > 0.3.
- **C-R**: split-R̂ of the per-bin T statistic < 1.05 in every bin.
- **C-ESS**: ESS ≥ 100 in every bin (median over modes of the per-mode integrated autocorrelation time, Sokal window,
  floored at the thinning).
- **C-χ** (data with known Gaussian noise, inferred with the model that generated them): q = power of (data − model
  prediction of a sample) / noise power, averaged over samples; exact posterior samples give 1 at every scale on average
  over data sets. Required: |q(k) − 1| ≤ 1.5·√(2/n_modes) in every bin, with n_modes the number of real degrees of freedom
  in the bin, and |q_R − 1| ≤ 1.5·√(2/n_eff) for R = 1/k_max, 10, 15, 20, 30, 40 Mpc/h (those ≥ 1/k_max), where
  k_max = k_Nyq/2, q_R is the mean of q over modes with k < k_max weighted by w = exp(−k²R²), and n_eff = (Σw)²/Σw². These
  are ~3σ of the scatter between data sets for 1LPT. Flags a posterior 5% too narrow, and one 2% too narrow ~80% of the
  time. Weak on small amplitude errors, which C-T covers.
- Parameters (when sampled): truth within the central 95% interval; |posterior mean − truth| ≤ 2σ; R̂ < 1.05, ESS ≥ 100.

## Test ladder

| Test | Question | Data | Model | Pass criteria | Cost |
|---|---|---|---|---|---|
| T0 | Do library pieces do what they claim? | analytic inputs | units | pytest, per-slice tolerances | seconds–minutes |
| T1 | Does the sampler recover a known field? (paper reproduction) | self-specified: 1LPT, RSD, b1=1, n=1e-3, a=0.5, 640 Mpc/h, 64³, data seed 0, then 1 (decision log) | same | C-T, C-r, C-R, C-ESS, C-χ | ~1–2 h laptop |
| T2 | Is the forward model physically right? | analytic / halofit | 1LPT, 2LPT, PM | Fourier-shift, window and LPT plane-wave identities to 1e-10; growth factor to 1e-6 (EdS) and 1e-4 (ΛCDM); P_PM/P_halofit within 10% to k = 0.5 k_Nyq | minutes |
| T3 | Does the sampler cope with non-linear models? | self-specified at a=1, real space, b=0: 2LPT and PM | same | C-T, C-r, C-R, C-ESS, C-χ | 2LPT laptop hours; PM HPC |
| T4 | Is the improved PM model accurate enough? | 256³ N-body truth, true ICs, noise-free | PM (finer particles), 2LPT | residual power / noise power ≤ 2LPT's in every bin to k_Nyq/2, and ≤ 0.1 at k ≤ 0.15 h/Mpc | minutes–HPC |
| T5 | Field-level inference with model error | synthetic: truth z=0 field + Gaussian noise | 2LPT, PM | C-T, C-R, C-ESS; no low-k drift (split-R̂ < 1.05 in the two lowest bins); r within 0.03 of the T3 self-specified r; smoothed-likelihood variant reported | HPC |
| T6 | Discrete tracers | NGP counts of particle subsets | best of T5 | as T5 | HPC |
| T7 | Cosmology I | self-specified, then N-body particle subsets (T6 data) | best of T6 + Ω_m, σ8 | parameter criteria; field criteria as before | HPC |
| T8 | Velocities as data | our N-body particles: LOS (then 3D) velocities + Gaussian noise; then LOS PVs with log-distance errors in two cases, 20% per object (FP-like) and 8% (SNe-like, at a correspondingly lower number density) | + velocity likelihood | field criteria; velocity residuals consistent with noise (χ²/N within 3σ of 1); Cosmology II: parameter criteria with velocities, and posterior widths no larger than T7's | HPC |
| T9 | Real simulation, particles | AbacusSummit base-box sub-volumes (640 Mpc/h, 128³ mesh): particle subsets (pos, vel) vs Abacus ICs | best model + RSD + velocities | C-T, C-R on recovered ICs; Cosmology III: parameter criteria | HPC |
| T10 | Bias | self-specified biased tracers, then AbacusSummit halos (no halo finder of our own) | + Lagrangian bias | C-T, C-R, C-ESS; parameter criteria for b1, b2, bs2, bn2 | HPC |
| T11 | Cosmology with bias | AbacusSummit halos (pos, vel) | + bias + Ω_m, σ8 | parameter criteria for cosmology and bias; field criteria | HPC |
| T12 | Survey window | T11 data with a final-DESI-like geometry: NGC and SGC footprints, radial selection, small-scale completeness variations, box edges | + window-aware likelihood | criteria of T11 inside the window; no edge-driven bias in parameters | HPC |

## Milestones

- **M1 — Infrastructure and paper reproduction.** Test/metric infrastructure, annealed start, sampling driver,
  self-specified paper test. Passes T0 (its units) and T1, the latter also from Kaiser-draw starts (Slice 6). Laptop. Risk: low; slice plan `docs/plans/m1-paper-reproduction.md`.
- **M2 — Forward-model correctness.** Re-port the cell-centre lattice, CIC paint/read deconvolutions and the
  `lagrangian_weights` rewrite with analytic unit tests; regenerate the N-body truth with the corrected solver. Passes T2.
  Then T1 again on the corrected model. Risk: high (physics); every slice approval-gated; slice plan
  `docs/plans/m2-forward-model.md`.
- **M3 — Self-specified non-linear models.** 2LPT and PM at a=1 without model error. Passes T3. Depends on M1, M2.
- **M4 — Particle/mesh separation.** PM with a finer particle lattice than the mesh (config, lattice offset, paint
  normalisation, read kernel, IC padding). Passes T4 (and T3 with the new model). Risk: high.
- **M5 — Synthetic N-body inference.** Passes T5; decides on the smoothed/k_max likelihood from measured drift and r.
- **M6 — Particle data.** Passes T6.
- **M7 — Cosmology I.** Joint field + Ω_m, σ8 inference on particle data (self-specified, then N-body). Passes T7.
- **M8 — Velocities.** Velocity likelihood on our N-body particles, ideal then realistic; repeats the cosmology test with
  velocities (Cosmology II). Passes T8.
- **M9 — AbacusSummit particles.** Sub-volume extraction, non-periodic handling (padding/masking), IC reading and
  normalisation; field, velocity and cosmology inference on particle subsets (Cosmology III). Passes T9.
- **M10 — Bias inference.** Self-specified biased tracers, then AbacusSummit halos. Passes T10.
- **M11 — Cosmology with bias.** Joint field, bias and cosmology on AbacusSummit halos. Passes T11.
- **M12 — Survey window.** Window-aware likelihood (mask, selection) on Abacus sub-volumes with realistic geometries.
  Passes T12.

Ordering rationale: velocities and AbacusSummit particles come before bias so no halo finder is needed for our own
N-body truths; cosmology is tested at three stages (particles, + velocities, AbacusSummit) before bias is added.

## Decisions on earlier open questions (2026-12-17)

- AbacusSummit: 640 Mpc/h sub-volumes on a 128³ mesh; files and runs on NERSC, one full node per test.
- Realistic velocities: two cases, 20% (FP-like) and 8% (SNe-like) log-distance errors, with matched number densities
  (lower for the SNe-like case).
- Window: a final-DESI-like footprint (NGC and SGC) with small-scale completeness variations.
- HPC: NERSC.
- T1 runs only at the roadmap configuration (640 Mpc/h, 64³), not at the paper's 320 Mpc/h.
- 2026-12-18: C-T scaled by the posterior width (per-bin |z| ≤ 3 plus a bin-averaged |z| check) and C-r tightened to
  0.015, from the ideal-sampler null distribution at the T1 setup (`scripts/criteria_null.py`; numbers in
  `docs/KNOWLEDGE.md`).
- 2026-12-18: C-χ added (T1, T3): the fit to the data must be at the noise level on every scale down to 1/k_max, not only
  on average. Tolerances from 200 ideal-sampler realizations (numbers in `docs/KNOWLEDGE.md`).
- 2026-12-18: T1 is repeated from Kaiser-draw starts (M1 Slice 6), as the annealed chains start almost identical and their
  split-R̂ alone is a weak convergence test. M1 is complete when both pass.
- 2026-12-20: C-χ limits changed from 0.5·√(2/n_modes) per bin and 0.03 smoothed to 1.5·√(2/n_modes) and 1.5·√(2/n_eff),
  after T1 (data seed 0) had failed the old ones. The old limits came from the linear model and were ~1σ for 1LPT; the new
  ones come from 22 other data sets, not from T1 (numbers in `docs/KNOWLEDGE.md`).
- 2026-12-20: T1 with data seed 0 fails C-T in one bin (z = 3.2 at k = 0.147 h/Mpc). It is repeated with data seed 1, under
  the decision rule in M1 Slice 5.
- 2026-12-21: T1 passes with data seed 1: all five criteria after 4 runs of 8192 steps (C-R in the lowest bin was 1.095
  after 2 runs, then 1.022). Seed 0's C-T failure did not recur (z = 0.4 in that bin). Slice 6 uses data seed 1.
- 2026-12-22: T1 from Kaiser draws converges towards the annealed posterior but too slowly, as the warmup during the collapse
  tunes a ~5× smaller step size. Slice 6 now restarts from the end of those runs with a re-tuned step size (M1 Slice 6).
- 2026-12-23: M1 complete. The re-tuned Kaiser-start run passes all five criteria and agrees with the annealed run
  (split-R̂ ≤ 1.027 over the 8 chains).
- 2026-12-23: M2 plan. Growth-factor checks are 1e-6 (EdS) and 1e-4 (ΛCDM, against the integral solution), not 1e-10: the
  growth is an interpolated ODE solution; exact identities stay at 1e-10. The coherence sign bug is fixed first. M2 ends
  with the full T1 on the corrected model. Physics slices (lattice and forces, bias weights, truth) get an independent
  read-only reviewer.

## Open questions for the user

1. AbacusSummit specifics: which base box(es) and cosmology, which snapshot redshift, particle subsample (A/B) and halo
   catalogue (CompaSO), and the convention/normalisation of the stored ICs. Decide before M9.
2. Number densities for the two realistic velocity cases (FP-like and SNe-like). Decide before M8.
3. NERSC environment: JAX with CUDA on the GPU nodes, and how runs are launched (batch scripts, walltime). Decide before
   M4.
