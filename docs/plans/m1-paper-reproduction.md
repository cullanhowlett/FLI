# M1 plan: infrastructure and paper reproduction

Status: complete 2026-12-23 (all six slices accepted; T1 passes from annealed and Kaiser starts).

Roadmap: `docs/plans/roadmap.md` (M1; tests T0, T1). Branch: `m1-paper-reproduction` from `main`.

Starting state: `main` = upstream `c0dd8cf` plus this plan, `CLAUDE.md` and `docs/KNOWLEDGE.md`, committed before Slice 1
(planning commit, approved with this plan). Earlier implementations of the pieces below exist on tag `v0-exploration`
(`examples/infer_init.py`: `anneal_init`, `mixing`, `autocorr_time`, `posterior`, `infer_init`; `flbench/model.py`:
`smoothed_logpdf`); slices may port from them but the contracts here govern.

Implementation profile: frontier implementer, slices individually (Slices 1 and 3 are approval-gated). Optional
Batch A: Slices 4–5 (sampling driver and paper script) once Slice 3 is committed.

Validation split: Claude runs pytest, ruff and short scripts (including the T1 `--smoke` run) locally in the conda env
`FLI` (CPU JAX); Cullan runs the full T1 script on the same laptop, and Claude reads the named output files.

Summary figures: from Slice 3 on, each slice's results come with a summary figure under `outputs/` (git-ignored), shown to
Cullan before commit approval. Maps are one grid cell thick and smoothed with a Gaussian of R = one grid cell;
smaller scales are covered by the summary statistics and criteria. Slice 3: `scripts/anneal_summary.py`.

## Slice 1: Test and lint infrastructure

### Intended Change
- Add a `tests/` package with pytest configuration and a smoke test that builds the default `FieldLevelModel` and
  evaluates its log density at a prior draw on a 16³ mesh.
- Add optional `dev` dependencies (`pytest`, `ruff`) and a ruff configuration; git-ignore `outputs/`.

### Acceptance Criteria
- [ ] `pytest -q` from the repo root collects and passes the smoke test on CPU in under 2 minutes.
- [ ] The smoke test asserts the log density at a prior draw (16³, 1LPT, seed 0) is finite.
- [ ] `pip install -e ".[dev]"` installs pytest and ruff without changing the runtime dependency list.
- [ ] `ruff check tests/` passes with the added configuration (line length 130).
- [ ] `outputs/` is git-ignored.
- Behaviour that must not change: all `flbench` code and runtime dependencies.

### Authorized Surface
- Files allowed to change:
  - `pyproject.toml`
  - `.gitignore`
  - `tests/__init__.py`
  - `tests/conftest.py`
  - `tests/test_smoke.py`
- Functions/classes/components allowed to change: none in `flbench/`
- Tests allowed or expected to change: `tests/test_smoke.py` (new)

### Explicit Non-Goals
- No changes to `flbench/`, runtime dependencies or version pins.
- No CI configuration.

### Risk Flags
- Risky surfaces touched: dependency manifest (`pyproject.toml`, optional dev extras only)
- Approval needed before implementation: yes
- Independent audit required: no
- Difficulty: easy
- Recommended Developer: frontier model, low effort

### Validation Plan
- Tests to add/update: `tests/test_smoke.py`.
- Commands to run (and who runs them, where): Claude, locally in `FLI`: `pip install -e ".[dev]"`, `pytest -q` and
  `ruff check tests/`.
- Expected results and tolerances: 1 passed; ruff clean.
- Lint (differential, via the `lint` skill or ruff): required.
- Manual checks: `git diff pyproject.toml` shows only the `[project.optional-dependencies]` dev entry and the ruff/pytest
  tool sections.

### Rollback Path
- Revert the slice commit.

## Slice 2: Validation diagnostics module

### Intended Change
- Add `flbench/diagnostics.py` with pure NumPy functions:
  - `kbins(mesh_shape, box_shape)`: k_f-wide bin edges up to k_Nyq and per-mode bin indices (rfft layout).
  - `bin_stats(samples, truth, box_shape)`: per-bin T and r of each sample vs the truth, and of the sample mean.
  - `autocorr_time(x)`: integrated autocorrelation time along the sample axis, chain-averaged, Sokal window (c=5).
  - `mode_ess(samples, box_shape, thinning, n_modes=128, seed=0)`: per-bin median τ over up to `n_modes` random modes
    (real and imaginary parts), floored at the thinning interval, and ESS.
  - `split_rhat(x)`: split-R̂ over chains for a per-bin statistic.
  - `check_criteria(...)`: evaluates C-T, C-r, C-R, C-ESS for k < k_Nyq/2 and returns a JSON-serialisable dict of
    measured values, thresholds and pass/fail per criterion and per bin.

### Acceptance Criteria
- [ ] `autocorr_time` on AR(1) chains with ρ = 0.9 (4 chains × 4000 samples, seed 0) returns τ within 15% of 19.
- [ ] `autocorr_time` on independent Gaussian samples returns τ within 0.2 of 1.
- [ ] `split_rhat` returns < 1.01 for 4 independent N(0,1) chains of 2000, and is within 0.02 of its expected value
      √(1 + 1.5/7) = 1.102 when one chain is shifted by 1 (scatter 0.005 over seeds).
- [ ] For Wiener-filter posterior draws of a Gaussian field with known per-mode W (32³, analytic), `bin_stats` gives
      r_mean within 0.03 of √W and r_sample within 0.03 of W in every bin with ≥ 50 modes.
- [ ] `check_criteria` marks a criterion failed when any in-range bin exceeds its threshold, sets the C-T threshold of
      each bin to 3 σ_T (standard deviation of the per-sample T over chains and samples), fails C-T when
      |mean of z| · √n_b > 3 with z = (<T> − 1)/σ_T over the n_b in-range bins, and ignores bins with k ≥ k_Nyq/2.
- [ ] `check_criteria` output round-trips through `json.dumps` without custom encoders.
- Inputs: real fields of shape (chains, samples, *mesh) or (*mesh), float32 or float64; periodic cubic or rectangular
  boxes.

### Authorized Surface
- Files allowed to change:
  - `flbench/diagnostics.py`
  - `tests/test_diagnostics.py`
- Functions/classes/components allowed to change: new module only
- Tests allowed or expected to change: `tests/test_diagnostics.py` (new)

### Explicit Non-Goals
- No plotting; no changes to `flbench/metrics.py` (its spectra stay as they are).
- No dependence on JAX in this module.

### Risk Flags
- Risky surfaces touched: none
- Approval needed before implementation: no
- Independent audit required: no
- Difficulty: moderate
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: `tests/test_diagnostics.py` covering every criterion above.
- Commands to run (and who runs them, where): Claude, locally in `FLI`: `pytest -q tests/test_diagnostics.py`.
- Expected results and tolerances: as in the acceptance criteria; whole file < 60 s.
- Lint (differential, via the `lint` skill or ruff): required.
- Manual checks: none.

### Rollback Path
- Revert the slice commit (new files only).

## Slice 3: Smoothed log posterior and annealed initialisation

### Intended Change
- Add `FieldLevelModel.smoothed_logpdf(params, r)`: the log posterior with the likelihood residual (obs − gxy_mesh)
  Gaussian-smoothed on radius r [Mpc/h], returning (value, exact χ² per cell); requires the model conditioned on obs and
  not blocked.
- Add `flbench/anneal.py` with `anneal_init(model, obs, cond, init, n_anneal=256, n_ramp=256, n_final=256, r_max=8.,
  r_min=0.4, lr=0.05, lr_final=0.1, chi2_stop=1., return_hist=False)`: Adam ascent of `smoothed_logpdf` with R from
  r_max to r_min cells (geometric), linear ramp to 0, exact stage at lr·lr_final; each chain stops at the first step with
  exact χ²/cell ≤ chi2_stop; chains optimised in sequence (`lax.map`); prints stop step and χ² per chain.

### Acceptance Criteria
- [ ] `smoothed_logpdf(x, 0.)[0]` equals `logpdf(x)` to relative 1e-10 (16³, 1LPT, prior draw, float64).
- [ ] At the true field of a self-specified 16³ dataset, the returned χ²/cell equals
      Σ(obs − gxy_mesh)² · gxy_count / N_cells computed directly (relative 1e-10), and |χ²/cell − 1| ≤ 3√(2/N_cells)
      = 0.066.
- [ ] On a self-specified 32³ dataset (320 Mpc/h, 1LPT, a=0.5, n=1e-3 so 1 tracer per cell, seed 0), `anneal_init`
      from a Kaiser draw stops before its final step (the stop triggered, not the step budget) with χ²/cell in
      [0.99, 1] (chi2_stop = 1).
- [ ] With `chi2_stop=0` it runs all n_anneal + n_ramp + n_final steps and its returned history has that length.
- [ ] `anneal_init` returns positions with the same pytree structure, shapes and dtypes as `init`.
- [ ] Model behaviour is unchanged: `logpdf`, `predict` and `reparam` give identical values before and after the slice
      for a fixed draw (16³).
- Inputs: `init` with a leading chain axis; field observable; temp = 1.

### Authorized Surface
- Files allowed to change:
  - `flbench/model.py`
  - `flbench/anneal.py`
  - `tests/test_anneal.py`
- Functions/classes/components allowed to change: new method `FieldLevelModel.smoothed_logpdf` and the imports it needs;
  new module `flbench/anneal.py`
- Tests allowed or expected to change: `tests/test_anneal.py` (new)

### Explicit Non-Goals
- No change to existing `FieldLevelModel` methods, priors, likelihood or preconditioning.
- No sampler changes; no plotting.

### Risk Flags
- Risky surfaces touched: public model API (`flbench/model.py`, additive method)
- Approval needed before implementation: yes
- Independent audit required: no
- Difficulty: moderate
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: `tests/test_anneal.py`.
- Commands to run (and who runs them, where): Claude, locally in `FLI`: `pytest -q tests/test_anneal.py`.
- Expected results and tolerances: as in the acceptance criteria; file < 5 min on CPU.
- Lint (differential, via the `lint` skill or ruff): required.
- Manual checks: `git diff flbench/model.py` adds only the new method and imports.

### Rollback Path
- Revert the slice commit.

## Slice 4: Sampling driver

### Intended Change
- Add `flbench/inference.py` with `sample_field(model, obs, cond, init, out_dir, n_warmup=256, desired_energy_var=1e-6,
  eval_per_ess=1e3, n_samples=128, thinning=64, chunk=16, n_runs=1, resume=False, seed=42)` built on the existing
  `get_mclmc_warmup`/`get_mclmc_run`: warmup tunes the step size from blackjax's default start, L = 0.4·eval_per_ess/2·step;
  samples saved per run as `run_{i}.npz` (real-space initial field at a=1, float32, (chains, samples, *mesh), plus log
  density and energy diagnostics), `warmup.npz` and `last_state.p`; `resume=True` continues from `last_state.p` without
  warmup and appends runs; prints a cost estimate from a timed gradient. Returns the total number of runs on disk.
- Add `load_samples(out_dir, n_burn)` returning (chains, samples, *mesh) after burn-in.

### Acceptance Criteria
- [ ] On a self-specified 16³ model with 2 chains, `sample_field(n_warmup=16, n_samples=32, thinning=2, chunk=16)` writes
      `warmup.npz`, `run_1.npz` and `last_state.p`, with `init_field` shaped (2, 32, 16, 16, 16) and finite.
- [ ] A second call with `resume=True, n_runs=1` writes `run_2.npz`, runs no warmup, and returns 2.
- [ ] `load_samples(out_dir, n_burn=8)` returns shape (2, 56, 16, 16, 16).
- [ ] The last saved sample of chain 0 equals the real-space initial field computed from the chain-0 position stored in
      `last_state.p` (relative 1e-6).
- Inputs: `init` with a leading chain axis; `n_samples` a multiple of `chunk`.

### Authorized Surface
- Files allowed to change:
  - `flbench/inference.py`
  - `tests/test_inference.py`
- Functions/classes/components allowed to change: new module only
- Tests allowed or expected to change: `tests/test_inference.py` (new)

### Explicit Non-Goals
- No changes to `flbench/samplers.py` or other samplers; no parameter (cosmology/bias) sampling; no plotting.

### Risk Flags
- Risky surfaces touched: none
- Approval needed before implementation: no
- Independent audit required: no
- Difficulty: moderate
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: `tests/test_inference.py`.
- Commands to run (and who runs them, where): Claude, locally in `FLI`: `pytest -q tests/test_inference.py`.
- Expected results and tolerances: as in the acceptance criteria; file < 5 min on CPU.
- Lint (differential, via the `lint` skill or ruff): required.
- Manual checks: none.

### Rollback Path
- Revert the slice commit (new files only).

## Slice 5: Paper reproduction script (T1)

Status: accepted 2026-12-21. T1 passes with data seed 1 and 4 runs (`docs/KNOWLEDGE.md`); data seed 0 failed C-T.

### Intended Change
- Add `scripts/paper_test.py`: builds the self-specified T1 setup (default config with box 640 Mpc/h, 64³, 1LPT, RSD
  along z, b1=1 Lagrangian bias, n=1e-3, a_obs=0.5, cosmology and biases fixed at truth, data seed 0), Kaiser draws for
  4 chains, `anneal_init`, `sample_field` (4 chains, 1 run of 128 samples × thinning 64, warmup 256), burn-in 1/8;
  writes to `outputs/paper_test/`: run files, `metrics.json` from `check_criteria`, `result.png` (true vs posterior-mean
  initial-field slices; P(k), T(k), r(k) of samples and mean vs truth), `trace.png` (per-sample T in the four lowest
  bins per chain), `ess.png` (τ and ESS per bin), `residual.png` (residual/noise power per bin and vs smoothing scale, with
  the C-χ tolerances). Command-line options: `--out`, `--resume`, `--n-runs`, `--plots-only`, `--data-seed`.
- Add C-χ (roadmap definition) to `flbench/diagnostics.py`: NumPy only, taking the data, the predicted galaxy field of each
  sample and the noise power; reported by `check_criteria` when these are given. `paper_test.py` computes the predictions.

### Acceptance Criteria
- [ ] `python scripts/paper_test.py --smoke` (16³, 2 chains, 64 steps) completes in under 5 minutes on the laptop and
      writes `metrics.json` and the four figures.
- [ ] The full run's `metrics.json` reports C-T, C-r, C-R, C-ESS and C-χ all passing (roadmap defaults, k < k_Nyq/2), under
      the decision rule below.
- [ ] C-χ on exact posterior samples of a linear Gaussian model (fixed seed) passes; the same samples with their scatter
      about the posterior mean removed fail, as does a residual with the wrong power in a single bin.
- [ ] Without the data and predictions, `check_criteria` returns the same output as before.
- [ ] `metrics.json` records the config, data seed, sampler settings, anneal stop step and χ² per chain, git commit hash
      and run time.
- [ ] `--plots-only` regenerates the figures and `metrics.json` from saved runs without sampling.
- Inputs: defaults as stated; `--n-runs` ≥ 1.
- Behaviour that must not change: library modules from Slices 2–4, apart from the C-χ addition.

### Authorized Surface
- Files allowed to change:
  - `scripts/paper_test.py`
  - `flbench/diagnostics.py`
  - `tests/test_diagnostics.py`
- Functions/classes/components allowed to change: new script; in `diagnostics.py`, a new C-χ function and `check_criteria`
- Tests allowed or expected to change: `tests/test_diagnostics.py` (C-χ tests added; existing tests unchanged)

### Explicit Non-Goals
- No other changes to `flbench/`; no 2LPT/PM or N-body data; no tuning of thresholds to make the test pass.

### Risk Flags
- Risky surfaces touched: none
- Approval needed before implementation: no
- Independent audit required: no
- Difficulty: moderate
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: `tests/test_diagnostics.py` (C-χ).
- Commands to run (and who runs them, where): Claude, locally in `FLI`: `pytest -q tests/test_diagnostics.py` and
  `python scripts/paper_test.py --smoke`; then
  Cullan, laptop: `python scripts/paper_test.py` (~1 h per run on a quiet laptop). Claude reads `outputs/paper_test/metrics.json` and the four
  figures.
- Expected results and tolerances: all five criteria pass. If one fails, the slice is not accepted: report which bins
  fail and by how much; do not loosen thresholds (a threshold change is a roadmap amendment for Cullan).
- Lint (differential, via the `lint` skill or ruff): required.
- Manual checks: figures show T ≈ 1 and r_sample ≈ r_mean² across k; trace shows no burn-in transient after 1/8.

### Decision rule for T1 (fixed 2026-12-20, before the run with data seed 1)
- Data seed 0 failed C-T in one bin (z = 3.2 at k = 0.147 h/Mpc), unchanged by a second run. This stays on record.
- T1 is repeated with `--data-seed 1 --n-runs 2`, criteria as in the roadmap on this date. T1 passes if all five pass.
- If only C-R or C-ESS fails, add runs. If C-T, C-r or C-χ fails, stop and look for a bias: no third data set, no change of
  thresholds.
- Added 2026-12-20, before runs 3–4: at most 4 runs. If C-R still fails after 4, treat it as a drift and investigate.
- Outcome: after 2 runs only C-R failed (1.095, lowest bin); after 4 runs all five pass.

### Rollback Path
- Revert the slice commit.

## Slice 6: Independence from the starting point (T1 from Kaiser draws)

Status: accepted 2026-12-23 under the amendment below (re-tuned run, commit `27e0880`).

Starts only once the full T1 run of Slice 5 passes. The annealed chains start almost identical (correlation ≥ 0.998 with each
other), so their split-R̂ alone is a weak convergence test. Chains from Kaiser draws first collapse to T ~ 0.2 on large scales
and recover in ~1e4 steps (`docs/KNOWLEDGE.md`): reaching the same posterior from there shows that the start does not matter.

### Intended Change
- `scripts/paper_test.py`: option `--init kaiser` (start the sampler from the Kaiser draws, skipping `anneal_init`; default
  `anneal`), an option for the number of burn-in runs, and a comparison mode that takes the two output directories.
- The comparison writes `comparison.json` (split-R̂ of the per-bin T over the chains of both directories) and `comparison.png`
  (T in the lowest bins against step for all chains, burn-in included; T(k) and r(k) of both sets).

### Acceptance Criteria
- [ ] `python scripts/paper_test.py --smoke --init kaiser` and the comparison of two smoke runs complete and write their files.
- [ ] Without the new options the script behaves as in Slice 5.
- [ ] Full run: 4 chains from Kaiser draws, data seed and sampler settings of the accepted T1 run, 4 runs of 128 samples
      × thinning 64, the first 2 runs dropped as burn-in: C-T, C-r, C-R, C-ESS and C-χ all pass.
- [ ] Split-R̂ of T < 1.05 in every bin (k < k_Nyq/2) over the 8 chains, annealed and Kaiser, after their burn-in.
- [ ] The tuned step size is reported next to that of Slice 5 (the warmup starts from the Kaiser draws too).
- Behaviour that must not change: `flbench/`, and the output of Slice 5's run.

### Authorized Surface
- Files allowed to change:
  - `scripts/paper_test.py`
- Functions/classes/components allowed to change: as needed for the two options and the comparison
- Tests allowed or expected to change: none (the run is the test)

### Explicit Non-Goals
- No changes to `flbench/`; no mixing of starts within a run; no tuning of thresholds to make the test pass.

### Risk Flags
- Risky surfaces touched: none
- Approval needed before implementation: no
- Independent audit required: no
- Difficulty: low
- Recommended Developer: frontier model

### Validation Plan
- Tests to add/update: none.
- Commands to run (and who runs them, where): Claude, locally in `FLI`: the smoke runs; then Cullan, laptop: the full run
  (~4 h on a quiet laptop, resumable run by run). Claude reads the JSON files and figures.
- Expected results and tolerances: as in the acceptance criteria. On failure: if the T traces still drift towards the annealed
  chains, the test is inconclusive and needs more runs; if they have settled elsewhere, T1 is in doubt and M1 stops there.
- Lint (differential, via the `lint` skill or ruff): required.
- Manual checks: the figure shows the collapse and recovery of the Kaiser chains within the burn-in.

### Amendment (2026-12-22, approved by Cullan, before the re-tuned run)
- First full run (4 runs from Kaiser draws, commit `fadbc83`): C-T, C-r, C-χ pass; C-R (1.49), C-ESS (39) and split-R̂ over
  the 8 chains (1.65) fail, worst in the lowest bin. The Kaiser chains recover towards the annealed ones (lowest-bin T per
  run 0.46, 0.85, 0.97, 0.99) but slowly: the warmup ran during the collapse and tuned a step size of 2.3 against 13 for
  the annealed start (energy error 1e-9 per dimension against a 1e-6 target). Not a failure under the rule above; more runs
  would do, but slowly.
- Added to `scripts/paper_test.py`: `--init-from DIR`, which starts from the last state of the runs in DIR, with a new
  warmup that re-tunes the step size, writing to `DIR_retuned`. The 4 runs of the first full run are its burn-in.
- Acceptance of the full run, replacing the one above: `--data-seed 1 --init-from outputs/paper_test_seed1_kaiser --burn-runs
  2 --n-runs 4`, i.e. 4 runs after the re-tuned warmup, the first 2 dropped. C-T, C-r, C-R, C-ESS and C-χ all pass, and
  split-R̂ of T < 1.05 in every bin over these 4 chains and the 4 annealed ones (`--compare`). The tuned step size is
  reported. If it fails, M1 stops for a look at the sampler; no further runs or threshold changes.
- Outcome: all five criteria pass (worst: C-T z = 2.20, C-R 1.036, C-ESS 110), split-R̂ over the 8 chains ≤ 1.027, step
  size 9.5.

### Rollback Path
- Revert the slice commit.

## Next chat prompt (Mode A)

```md
Plan file: docs/plans/m1-paper-reproduction.md
Scope: Slice 1
Supervision: checkpointed — I am present: ask me before coding an approval-flagged slice and before each commit
Reviewers (optional): self-audit

Read the full plan file and the project guide first (and HANDOFF.md if it exists). If a slice receipt in scope is incomplete or the plan state is unclear, stop and tell me before coding.

Work on the plan's feature branch; if none exists, create one and tell me the name.

Act as the Developer: keep implementation, validation, Git operations and commits with you. Use a read-only Reviewer only for investigation, drift audit and code review. If none is configured, self-audit and record that provenance; for a slice whose Risk Flags say `Independent audit required: yes`, stop and report instead of self-auditing.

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
