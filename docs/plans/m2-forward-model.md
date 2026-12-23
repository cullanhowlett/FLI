# M2 plan: forward-model correctness

Roadmap: `docs/plans/roadmap.md` (M2; test T2, then T1 again on the corrected model). Branch: `m2-forward-model` from
`main` at `e05278b` (M1 merged).

Starting state: `main` has the upstream forward model: particle lattice on the CIC nodes, no force deconvolution, and
`lagrangian_weights` reading every term by CIC. Corrected versions exist on tag `v0-exploration` (`flbench/nbody.py`:
`lattice_read_kernel`, `lattice_shift_kernel`, `pm_forces`; `flbench/bricks.py`: `lagrangian_weights`; `flbench/model.py`:
`evolve`; `examples/make_truth.py`), and `docs/KNOWLEDGE.md` ("Forward-model and painting pitfalls") records what went wrong
without them. Slices may port from the archive; the contracts here govern.

Implementation profile: frontier implementer, slices individually. Every slice is approval-gated (physics risk). Slices
3, 4 and 6 also need an independent read-only reviewer for their drift audit and code review (decided 2026-12-23).

Validation split: Claude runs pytest, ruff and short scripts locally in the conda env `FLI` (CPU JAX), including
`scripts/forward_check.py` and smoke runs; Cullan runs the N-body truth (Slice 6) and the full T1 (Slice 7) on the laptop,
and Claude reads the named output files. The existing 256³ truth was made on the laptop, so no NERSC jobs are planned.

Summary figures: each slice with numerical results (Slices 3–7) shows its figures, under `outputs/` (git-ignored), before
commit approval.

T2 tolerances (decided 2026-12-23, refining the roadmap): exact identities (Fourier shift, windows, LPT plane-wave
solutions) to 1e-10; the growth factor, solved as an ODE and interpolated, to 1e-6 in Einstein–de Sitter and 1e-4 against
the integral solution in ΛCDM; P_PM / P_halofit within 10% up to 0.5 k_Nyq.

## Slice 1: Sign of the cross spectrum and coherence

### Intended Change
- In `flbench/metrics.py` `spectrum`, bin the real part of the cross power instead of the modulus of its binned real and
  imaginary parts, so cross spectra, `coherence` and `powtranscoh` keep their sign.

### Acceptance Criteria
- [ ] For a random 16³ field f, `coherence(f, -f)` is −1 in every bin and `coherence(f, f)` is 1, to 1e-10.
- [ ] The cross spectrum of f with itself equals its auto spectrum to 1e-10 in every bin.
- [ ] `powtranscoh(f, -f)` returns coherence −1 and transfer 1, to 1e-10.
- Behaviour that must not change: auto spectra (`mesh2=None`), multipoles of auto spectra, and every existing test.

### Authorized Surface
- Files allowed to change:
  - `flbench/metrics.py`
  - `tests/test_metrics.py`
- Functions/classes/components allowed to change: `spectrum` (cross-power branch only)
- Tests allowed or expected to change: `tests/test_metrics.py` (new)

### Explicit Non-Goals
- No other change to `flbench/metrics.py` (estimators, binning, deconvolution); no change to `flbench/diagnostics.py`.

### Risk Flags
- Risky surfaces touched: none
- Approval needed before implementation: yes
- Independent audit required: no
- Difficulty: easy
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: `tests/test_metrics.py`.
- Commands to run (and who runs them, where): Claude, locally in `FLI`: `pytest -q tests/test_metrics.py`, then the other
  test files in parallel.
- Lint (differential, via the `lint` skill): required.
- Manual checks: none.

### Rollback Path
- Revert the slice commit.

## Slice 2: Cell-centre lattice kernels

### Intended Change
- Add to `flbench/nbody.py`: `lattice_read_kernel(kvec)`, the CIC read window at the cell-centre lattice,
  prod_i cos(k_i/2), set to exactly 0 where |value| < 1e-6 (the Nyquist planes); and `lattice_shift_kernel(kvec)`, the
  half-cell shift exp(i(k_x + k_y + k_z)/2), 0 where the read kernel is 0. Neither is used by the model yet.

### Acceptance Criteria
- [ ] For a random band-limited 16³ field (Nyquist planes zeroed), `cic_read` at the cell centres equals the inverse FFT of
      the field times `lattice_read_kernel`, evaluated at the nodes, to 1e-10.
- [ ] For the same field, the inverse FFT of the field times `lattice_shift_kernel` equals the field's exact Fourier series
      evaluated at the cell centres, to 1e-10.
- [ ] Both kernels are exactly 0 on the Nyquist planes, and the read kernel has the shape `rfftk` gives.
- Inputs: `kvec` from `rfftk` (cell units, even mesh sizes).
- Behaviour that must not change: everything else in `flbench`; every existing test.

### Authorized Surface
- Files allowed to change:
  - `flbench/nbody.py`
  - `tests/test_forward.py`
- Functions/classes/components allowed to change: two new functions only
- Tests allowed or expected to change: `tests/test_forward.py` (new)

### Explicit Non-Goals
- No use of the kernels anywhere yet; no lattice change.

### Risk Flags
- Risky surfaces touched: none
- Approval needed before implementation: yes
- Independent audit required: no
- Difficulty: easy
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: `tests/test_forward.py`.
- Commands to run (and who runs them, where): Claude, locally in `FLI`: `pytest -q tests/test_forward.py`.
- Lint (differential, via the `lint` skill): required.
- Manual checks: none.

### Rollback Path
- Revert the slice commit.

## Slice 3: Cell-centre lattice and force windows

### Intended Change
- `FieldLevelModel.evolve`: particle lattice at the cell centres, `jnp.indices(...) + 0.5`.
- `pm_forces`: for a painted field (`mesh=None`), divide the potential by the CIC paint-and-read window
  `paint_kernel(kvec, 2)**2`; for a given field (`mesh` set, read at the lattice: initial velocities, LPT), divide by
  `lattice_read_kernel` (`safe_div`, so the Nyquist planes stay 0). The two together make the 1LPT displacement exact at
  the lattice. No code may deconvolve a field and then square it (the read kernel amplifies near-Nyquist modes up to
  ~8000×, `docs/KNOWLEDGE.md`).

### Acceptance Criteria
- [ ] 1LPT on a single plane wave (32³, k = 3 k_f along a non-axis direction, no Nyquist component) equals the exact
      Zel'dovich displacement at the cell centres, to 1e-10.
- [ ] 2LPT on the same single plane wave equals 1LPT (its second-order source vanishes), to 1e-10.
- [ ] Particles exactly on the cell-centre lattice feel zero painted-field force, to 1e-12.
- [ ] For particles on the lattice displaced by a Zel'dovich plane wave, the painted-field PM force is parallel to the
      analytic linear force with ratio R(k): R is independent of the amplitude (1e-6 vs 1e-4 cells) to 1e-4, and
      |R(k_f) − 1| ≤ 1e-2 at 32³. R(k) up to k_Nyq/2 is recorded in a figure (its departure from 1 near the grid scale is
      the known deficit of the sinc⁴ deconvolution for particles near the lattice, left to M4).
- [ ] PM (BullFrog) on a 1D plane wave with k = k_f (32³), amplitude reaching half of shell crossing at a = 1, matches the
      Zel'dovich displacement at a = 1 to relative 1e-2 with 5 steps, and the error does not grow from 5 to 10 steps.
- [ ] Every existing test passes unchanged; a test that fails because it encodes the node lattice stops the slice for a
      report, rather than being edited.
- [ ] The T1 smoke run (`scripts/paper_test.py --smoke --out <scratch dir>`) completes; its `result.png` is shown.
- Inputs: even mesh sizes; float64.

### Authorized Surface
- Files allowed to change:
  - `flbench/model.py`
  - `flbench/nbody.py`
  - `tests/test_forward.py`
- Functions/classes/components allowed to change: `FieldLevelModel.evolve` (lattice line only), `pm_forces`
- Tests allowed or expected to change: `tests/test_forward.py`

### Explicit Non-Goals
- No change to `lagrangian_weights` (Slice 4), painting of the galaxy field, `deconv_paint`, the BullFrog integrator,
  `pm_forces2` beyond what follows from `pm_forces`, or particle/mesh separation (M4).

### Risk Flags
- Risky surfaces touched: forward model (lattice and forces used by every evolution)
- Approval needed before implementation: yes
- Independent audit required: yes
- Difficulty: hard
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: `tests/test_forward.py`.
- Commands to run (and who runs them, where): Claude, locally in `FLI`: the test files in parallel; the T1 smoke run into a
  scratch directory.
- Lint (differential, via the `lint` skill): required.
- Manual checks: a figure of the 1LPT and PM plane-wave errors against position, and of R(k).

### Rollback Path
- Revert the slice commit.

## Slice 4: Lagrangian bias weights at the lattice

### Intended Change
- Rewrite `lagrangian_weights` in `flbench/bricks.py`: δ, δ², s² and ∇²δ are evaluated exactly at the cell-centre lattice by
  the half-cell shift (`lattice_shift_kernel`), with no CIC read; `pos` must be the lattice built in `evolve` (C order).
  The shear and Laplacian terms are computed only when their bias is non-zero (`lax.cond`). Signature unchanged.

### Acceptance Criteria
- [ ] For a single plane wave δ = A cos(k·x) (32³, no Nyquist component), the weights for b1 alone, b2 alone, bs2 alone and
      bn2 alone equal 1 + b1 δ, 1 + b2 (δ² − ⟨δ²⟩), 1 + bs2 (s² − ⟨s²⟩) with s² = (2/3) δ², and 1 − bn2 k² δ (k in h/Mpc),
      evaluated at the cell centres, to 1e-10.
- [ ] With bs2 = bn2 = 0 the weights equal those computed with both terms forced on and multiplied by zero, to 1e-12.
- [ ] Weights are finite and differentiable (gradient of their sum with respect to `init_mesh` finite) when the biases are
      vmapped.
- [ ] Every existing test passes; the 1LPT gradient time at 64³ is reported before and after.
- Inputs: the cell-centre lattice from `evolve`; even mesh sizes.

### Authorized Surface
- Files allowed to change:
  - `flbench/bricks.py`
  - `tests/test_forward.py`
- Functions/classes/components allowed to change: `lagrangian_weights`
- Tests allowed or expected to change: `tests/test_forward.py`

### Explicit Non-Goals
- No Gaussian or smoothed Lagrangian bias; no change to bias priors or to `kaiser_model`.

### Risk Flags
- Risky surfaces touched: forward model (bias weights)
- Approval needed before implementation: yes
- Independent audit required: yes
- Difficulty: moderate
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: `tests/test_forward.py`.
- Commands to run (and who runs them, where): Claude, locally in `FLI`: the test files in parallel; gradient timing.
- Lint (differential, via the `lint` skill): required.
- Manual checks: a figure of each weight term against its analytic value on a slice.

### Rollback Path
- Revert the slice commit.

## Slice 5: T2 physics check

### Intended Change
- Growth tests in `tests/test_forward.py`: `a2g`, `a2f` against D = a, f = 1 in Einstein–de Sitter, and `a2g` against the
  integral solution D ∝ H ∫ da / (aH)³ in ΛCDM.
- `scripts/forward_check.py`: PM (BullFrog, 5 steps) from a linear field to a = 1 at 512 Mpc/h, 128³, and 640 Mpc/h, 64³;
  P_PM(k) / P_lin,measured(k) of the same initial field against P_halofit / P_lin (cosmic variance cancels; shot noise not
  subtracted, as the lattice is sub-Poisson). Writes `outputs/forward_check/metrics.json` and a figure.

### Acceptance Criteria
- [ ] Einstein–de Sitter: `a2g(a)` = a and `a2f(a)` = 1 for a in [0.01, 1], to 1e-6.
- [ ] ΛCDM (T1 cosmology): `a2g` equals the normalised integral solution for a in [0.05, 1], to 1e-4.
- [ ] Both runs: |P_PM / P_lin,measured ÷ (P_halofit / P_lin) − 1| ≤ 0.10 in every bin up to 0.5 k_Nyq, in
      `metrics.json`.
- [ ] The script runs on the laptop in under 15 minutes.

### Authorized Surface
- Files allowed to change:
  - `tests/test_forward.py`
  - `scripts/forward_check.py`
- Functions/classes/components allowed to change: new script and tests only
- Tests allowed or expected to change: `tests/test_forward.py`

### Explicit Non-Goals
- No change to `flbench/` (a failure is reported, not fixed here); no comparison at k > 0.5 k_Nyq as a criterion.

### Risk Flags
- Risky surfaces touched: none
- Approval needed before implementation: yes
- Independent audit required: no
- Difficulty: moderate
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: growth tests in `tests/test_forward.py`.
- Commands to run (and who runs them, where): Claude, locally in `FLI`: the tests; `python scripts/forward_check.py`.
- Lint (differential, via the `lint` skill): required.
- Manual checks: the figure shows the ratio to halofit for both runs, with the 10% band and 0.5 k_Nyq marked.

### Rollback Path
- Revert the slice commit.

## Slice 6: N-body truth

An N-body truth already exists: `examples/save_dir/truth.npz` (git-ignored, with `model.yaml`), made on the laptop on
2026-10-01 by `examples/make_truth.py` at archive commit `38db0a9` or later (after the lattice and force fixes): 640 Mpc/h,
256³, BullFrog 5 steps to a = 1, seed 42, Ω_m = 0.3, σ8 = 0.8, a 10% particle subset with velocities. This slice
regenerates it with the M2 code and checks it against that file, so the port is tested against the archive as well as
against halofit.

### Intended Change
- `FieldLevelModel.evolve`: register the N-body velocities as `nbody_vel` (deterministic), as the positions are.
- `scripts/make_truth.py` (ported from `examples/make_truth.py` on `v0-exploration`), with the settings of the existing
  truth by default; saves to `outputs/truth/truth.npz` the linear initial field (a = 1), the z = 0 density field, the 10%
  particle subset with positions (Mpc/h) and peculiar velocities (km/s, v = a H f D × velocity × cell size), and the
  parameters; plus `metrics.json` and figures (slices, P(k), velocities). Option `--compare PATH` checks the result
  against an earlier truth file. The existing file is never overwritten.

### Acceptance Criteria
- [ ] Against `examples/save_dir/truth.npz`: the initial fields are identical (same seed); the z = 0 density fields agree to
      rms difference ≤ 1e-3 of their standard deviation; the particle subsets are the same particles with positions within
      1e-3 cells and velocities within 1e-3 of their rms. Any larger difference stops the slice for a report.
- [ ] P / P_lin,measured against P_halofit / P_lin within 10% in every bin up to 0.5 k_Nyq.
- [ ] The rms line-of-sight velocity of the subset is within 10% of the linear prediction.
- [ ] `truth.npz` reloads, with the shapes and units above; peak memory and run time are reported.
- Behaviour that must not change: model outputs other than the added `nbody_vel` site.

### Authorized Surface
- Files allowed to change:
  - `flbench/model.py`
  - `scripts/make_truth.py`
- Functions/classes/components allowed to change: `FieldLevelModel.evolve` (the `nbody_vel` site only); new script
- Tests allowed or expected to change: none

### Explicit Non-Goals
- No observation model (synthetic noise, particle subsets as data): M5–M6. No particle/mesh separation (M4). No change of
  the truth's cosmology to the T1 values (a later milestone may decide).

### Risk Flags
- Risky surfaces touched: forward model (new deterministic site); data products used by later milestones
- Approval needed before implementation: yes
- Independent audit required: yes
- Difficulty: moderate
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: none (the run is the test).
- Commands to run (and who runs them, where): Claude, locally in `FLI`: a 64³ smoke run of the script; Cullan, laptop:
  `python scripts/make_truth.py --compare examples/save_dir/truth.npz` (256³, as the existing truth was made). Claude
  reads `outputs/truth/metrics.json` and the figures.
- Lint (differential, via the `lint` skill): required.
- Manual checks: density and velocity slices look like a z = 0 cosmic web; no grid artefacts.

### Rollback Path
- Revert the slice commit; delete `outputs/truth/`.

## Slice 7: T1 on the corrected model

### Intended Change
- No code change. Cullan runs T1 with the M2 forward model: annealed start, data seed 1, 4 runs, into a new directory so
  the M1 record in `outputs/paper_test_seed1/` is untouched.

### Acceptance Criteria
- [ ] `python scripts/paper_test.py --data-seed 1 --n-runs 4 --out outputs/paper_test_seed1_m2` reports C-T, C-r, C-R, C-ESS
      and C-χ all passing (roadmap criteria, 1/8 burn-in).
- [ ] T(k), r(k) and the tuned step size are compared with the M1 run on the node lattice and recorded in
      `docs/KNOWLEDGE.md`.
- Decision rule, fixed now: if only C-R or C-ESS fails, add up to 2 runs; if C-T, C-r or C-χ fails, stop and look for a
  bias in the forward model, with no other data seed and no change of thresholds.

### Authorized Surface
- Files allowed to change:
  - `docs/KNOWLEDGE.md`
  - `docs/plans/m2-forward-model.md`
  - `docs/plans/roadmap.md`
- Functions/classes/components allowed to change: none
- Tests allowed or expected to change: none

### Explicit Non-Goals
- No code change; no Kaiser-start repeat (the start-independence of M1 Slice 6 is not re-tested).

### Risk Flags
- Risky surfaces touched: none
- Approval needed before implementation: yes
- Independent audit required: no
- Difficulty: easy
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: none.
- Commands to run (and who runs them, where): Cullan, laptop, ~4 h: the command above with `caffeinate -i`. Claude reads
  `metrics.json` and the four figures.
- Lint (differential, via the `lint` skill): required (documents only).
- Manual checks: trace shows no burn-in transient after 1/8; T ≈ 1 across k.

### Rollback Path
- Revert the documentation commit.

## Next chat prompt (Mode A)

```md
Plan file: docs/plans/m2-forward-model.md
Scope: Slice 1
Supervision: checkpointed — I am present: ask me before coding an approval-flagged slice and before each commit
Reviewers (optional): independent read-only reviewer agent for Slices 3, 4 and 6; self-audit otherwise

Read the full plan file and the project guide first (and HANDOFF.md if it exists). If a slice receipt in scope is incomplete or the plan state is unclear, stop and tell me before coding.

Work on the plan's feature branch; if none exists, create one and tell me the name.

Act as the Developer: keep implementation, validation, Git operations and commits with you. Use a read-only Reviewer only for investigation, drift audit and code review. If none is configured, self-audit and record that provenance; for a slice whose Risk Flags say `Independent audit required: yes`, use the independent reviewer, and stop and report if none is available.

For each slice or batch in scope, in plan order:
1. Restate the frozen contract (authorized surface + non-goals).
2. If the slice is approval-flagged, stop before coding: checkpointed, get my approval; autonomous, end the run and report.
3. Apply the scoped-implementation skill.
4. Apply the drift-audit skill; report the verdict and who performed it before any quality review.
5. If it fails, fix the drift inside the contract and re-audit; if it cannot be fixed inside the contract, stop and report.
6. On a pass, apply the code-review skill; record who performed it.
7. Collect every finding of the round before fixing (checkpointed: show me first), fix as one batch, re-run the relevant gate; stop iterating once reviews return only converged minor findings, recording residuals.
8. Commit with the commit skill: checkpointed, ask me first; autonomous, only a slice that passed validation, drift audit and code review.

Validation I must run (my laptop or the HPC): give me the exact commands and the files to send back, then wait; judge from the outputs, never from my summary alone.

Stop early on a blocker, an unapproved scope change, a gate or validation failure unfixable inside the contract, or context pressure. At the end of the scope, or on any stop with slices remaining, use the handoff skill. When the plan is complete, use the report skill for a final report with gate results and audit provenance per slice, validation, and residuals.

Confirm before starting: plan file read, scope, supervision, branch, first slice. Then begin.
```
