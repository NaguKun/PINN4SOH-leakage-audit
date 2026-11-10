# Pre-registration: stitched partial-charge memory on RWTH home-storage field data (Stage RS)

Fixed 2026-11-10, after `rawcurves/rwth_extract.py` was written and BEFORE `pcdvn/rwth_stitch.py` was written,
before any RWTH operational data or capacity value was seen. Purpose: a decisive real-data test of paper 1,
§"Stitching partial charges", in the regime the method is designed for (shallow, irregular field cycling), after the
null result on KIT (near-full charges) and the mixed NASA result.

## 0. Disclosure

- Nothing of the RWTH operational data has been seen: only the metadata, schema, the capacity-test start times, the
  first 8,092 rows of one CSV (ID 17, 2019-03-19, a rest at 53.0 V) and the published papers
  (`research_notes/paper1/rwth_structure.md`). No capacity value was read, computed or looked up.
- Known beforehand from the papers (Figgener et al. 2024): rainflow DODs mostly < 20 % with a mode near 100 %; full
  cycles regular in spring/autumn; usable capacity falls 2–3 pp per year on average; EOD/EOC voltages were changed
  by BMS software updates; tests discharge at maximum power.
- Design choices informed by paper 1's earlier results: the information-matched control hist-w (from NASA), the
  IR-corrected axis as a secondary (plain memory failed under varying current on NASA RW9–12), self-referenced
  zero-parameter estimators (too few labels for gradient boosting). The thresholds below are fixed now.
- Amended once on 2026-11-10, still before any RWTH data was downloaded, after a smoke test of both scripts on
  synthetic data: gate R added (§7), the reference curve fixed at the first test's cut (label-free) and the
  full-charge check widened to 24 h (§2). Nothing else changed.

## 1. Data and data-version rule

- Output of `rawcurves/rwth_extract.py` (kernel `natsukiseba/pinn4soh-rwth-extract`, `rwth.zip`): per system
  `sysNN.npz` (operational charge segments as 10 s traces and scalars, capacity-test windows, daily throughput),
  `systems.csv`, `tests.csv`. Segment, rest and window thresholds are those in the extraction script and are not
  changed after its output is seen. A re-extraction is allowed only to fix a crash or a violated assumption reported
  by the script ("ASSUMPTION VIOLATED"); it is documented, and no threshold changes.
- Systems: the 17 with >= 2 capacity tests. **Primary set P**: the 11 LMO/NMC systems {1–10, 12} (the voltage-indexed
  memory needs a voltage–charge map with slope). **Secondary set L**: the 6 LFP systems {14, 15, 17, 19, 20, 21}
  (flat OCV; reported with the same statistics, not gated).

## 2. Labels (computed by the analysis from the test windows; never an input)

For test k of system s with start time t_k (Capacity_Tests.xlsx), in the 10 s blocks of [t_k − 36 h, t_k + 72 h]:
- discharge blocks: mean current < −0.02 C_nom (C_nom = nominal pack Ah); discharge segments = runs of discharge
  blocks joined across interruptions of <= 15 min without a missing block.
- the **label discharge** = the segment with the largest discharged Ah that starts at or after t_k − 12 h.
- valid if: discharged Ah >= 0.40 C_nom; median |I| over its discharge blocks >= 0.10 C_nom (full power); no block
  missing inside it; and a charge block of the window (I > 0.02 C_nom) within the 24 h before the discharge starts reaches a cell
  voltage >= the system's grid top `hi` (raw axis, §4) − 0.02 V (the battery was full). Label C_k = discharged Ah
  (−Σ I·dt over the segment; the ~30 mA BMS offset is not corrected).
- **test charge** = the last charge segment (I > 0.02 C_nom, joined across <= 15 min) ending at or before the
  label discharge start within the window; its start is t_tc.
- y_k = C_k / C_ref, ref = the system's first test that is valid and passes the sample filter (§3). The reference
  test itself is not a sample.
- Printed: counts of valid / invalid tests and the reason; label summary only as SOH relative to nominal (median,
  range) for a plausibility check (paper: SOH_C ~ 0.75–1.05).

## 3. Samples and inputs

- Input cut for test k: t_cut,k = min(t_k − 12 h, t_tc − 1 h) (t_tc if a test charge was found, else t_k − 12 h).
  Exclusion interval of test k: [t_cut,k, t_k + 72 h]. Operational charges = the extracted charge segments that do
  not overlap the exclusion interval of ANY test (test charges are never inputs, neither for this nor later tests).
- Inputs of test k = the operational charges with end time <= t_cut,k (the whole causal history; the memory is
  never reset, also not across data gaps).
- Sample filter (all estimators): the last usable charge (§5) ends >= t_cut,k − 7 days; else the test is dropped
  for every estimator (expected: ID 15 2019-10, ID 21 2019-07).
- Sample = (system, valid later test). Evaluated systems = systems with a reference and >= 1 sample.

## 4. Voltage axes and grids (label-free, per system, from its own charges before its first test)

- Raw axis: per-cell voltage V / cells-in-series of the 10 s blocks. IR axis: V_cell − I·R, R = median of the
  previous 200 valid ohmic jumps of the same system (jump after a rest >= 300 s; valid if 0 < R < 0.05 V/A per
  cell); a charge with < 20 earlier valid jumps has no IR axis.
- Grid per system and axis: from the operational charges ending before t_cut,0 of the system's first test (test 0,
  valid or not; >= 20 charges required, else the
  system is excluded and counted): lo = 10th percentile of the charges' start voltages, hi = 90th percentile of their
  maximum voltages, both rounded inward to 5 mV; step 5 mV; requires hi − lo >= 0.05 V, else excluded.
- Increments of a charge: running maximum of its voltage (envelope); cumulative Ah interpolated at the grid points
  inside [first voltage, maximum voltage]; increments = differences (as `pcdvn/stitch_nasa.increments`). A charge
  "covers" the increments between its first and last interior grid points.

## 5. Estimators

Each estimator gives a curve-scale quantity r at every cut; the prediction is **ŷ_k = r(t_cut,k) / r(t_cut,ref)**
(self-referenced; no label other than the reference is used). The reference curve ref_s,j = the stitched memory
(below; same axis) at t_cut,0 of the system's first test (label-free, so that usability and P0 need no label). A charge is **usable** if it covers >= 2 increments with finite ref and its window
share Σ_{j∈W} ref_j / Σ_j ref_j >= 0.05. Window ratio of a charge c: ρ_c = Σ_{j∈W_c} ΔQ_c,j / Σ_{j∈W_c} ref_j.

- **current**: r = ρ of the last usable charge.
- **hist**: pooled ratio of the last 10 usable charges, r = Σ_c Σ_{W_c} ΔQ / Σ_c Σ_{W_c} ref.
- **hist-w** (primary control): pooled ratio of ALL usable charges ending in [τ, t_cut], τ = the oldest
  observation time among the increments the memory currently uses (the memory's time span); at least the last 10.
- **stitch** (primary): memory m_j = increment of the most recent charge covering j; r = Σ_{j∈J} m_j / Σ_{j∈J} ref_j
  over J = increments defined in both (at test 0, r = 1).
- **stitch-ir**, **hist-w-ir**, **current-ir**: the same on the IR axis (own grid and reference).
- **kscalar**: `pcdvn/kstitch.ScalarKF` (scalar Kalman filter with fade trend) on the raw axis, prior = ref, one
  predict step per operational charge and an update per usable charge with contiguous window (share from ref);
  parameters (σ_e, q_x, q_v, σ_share) maximise the innovation likelihood of the unlabeled charges of <= 5 seeded
  training systems of the same set (Nelder–Mead, kstitch bounds, 80 iterations); r = filtered capacity.
- **stitch-lin**, **hist-w-lin**: ŷ = 1 + β (r_k/r_ref − 1), β fitted leave-one-system-out by least squares through
  the origin of (y − 1) on (r_k/r_ref − 1) over the training systems' samples of the same set.
- **time**: ŷ = 1 − α Δt (years since the reference test), **thr**: ŷ = 1 − α ΔEFC (charged Ah from the daily
  throughput between the two cuts / C_nom); α leave-one-system-out by least squares through the origin.
- Reference (not gated): **carry** = previous valid test's y (uses a label).

## 6. Split, metric, statistics

- Leave-one-system-out within each set (only stitch-lin, hist-w-lin, time, thr and kscalar fit anything).
- Metric: per-system RMSE of ŷ − y (×100, pp of the first-test capacity) over the system's samples.
- Pair A/B over the systems where both are defined on >= 1 common sample (computed on the common samples):
  ratio = geometric mean over systems of RMSE_A / RMSE_B; 95 % CI: bootstrap over systems (10,000 resamples,
  seed 0, percentile); wins = systems with RMSE_A < RMSE_B; two-sided sign test (binomial) and Wilcoxon signed-rank
  on the per-system log ratios (reported).

## 7. Thresholds (fixed)

- **G0 sufficiency**: set P has >= 6 evaluated systems and >= 12 samples. Else verdict INSUFFICIENT.
- **P0 informativeness** (inputs only; printed before any label is computed): over the tests of set P after each
  system's first test that pass the sample filter (the label-free superset of the samples), the share of tests in which the raw-axis memory covers >= 20 % of the grid increments that the last usable charge does not
  cover is >= 0.50. Else verdict UNINFORMATIVE (on these grids the windows are effectively fixed; no claim for or
  against stitching).
- **H1 primary** (set P): stitch / hist-w <= 0.85, bootstrap CI upper bound < 1, and stitch better in >= 2/3 of the
  evaluated systems (rounded up).
- **H2 secondary** (set P): stitch / current <= 0.80.
- **R robustness** (set P): stitch / hist <= 0.95. (hist-w pools every charge of the memory's time span, which can
  be months when an edge of the grid is rarely reached, so it can be stale-biased; a POSITIVE must also not rest on
  that, i.e. stitching must also beat the recent-charge average.)
- Reported, not gated: stitch-ir / hist-w-ir and stitch-ir / current-ir (if H1 fails and stitch-ir meets the H1
  thresholds, this is reported as an exploratory secondary, the verdict stays NULL); stitch /
  kscalar; stitch-lin / hist-w-lin; stitch / time and hist-w / time (whether any curve estimator beats the trend in
  time); P0 share; everything for set L.
- **Verdict**: INSUFFICIENT if G0 fails; else UNINFORMATIVE if P0 fails; else POSITIVE if H1 ∧ H2 ∧ R, PARTIAL if H1
  holds but H2 or R fails (the failing one named), NULL if H1 fails. POSITIVE → the paper may state that the stitched memory was validated on multi-year field
  data of home storage systems with independent capacity tests (relative to the first test, LMO/NMC). NULL → the
  stitching claim is limited to simulated/NASA charges; the paper reports the field null.

## 8. Outputs

`python pcdvn/rwth_stitch.py --data /kaggle/tmp/rwth --out results/rwth_stitch` (unzips
`/kaggle/input/**/rwth.zip` if `--data` does not exist). Prints the sample table (inputs only), grids, P0, label
validity counts, per-system errors, the ratio table and "=== GO / NO-GO (pre-specified ...)". Saves `samples.csv`,
`grids.csv`, `preflight.csv`, `labels.csv`, `predictions.csv`, `systems_rmse.csv`, `ratios.csv`, `verdict.json`.
