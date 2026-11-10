# Pre-registration: stitched partial-charge memory on KIT operational charges (Stage KS)

Fixed 2026-11-10, before `pcdvn/kit_stitch.py` was written and before any stitching estimator was run on KIT.
Purpose: the real-data validation of paper 1, §"Stitching partial charges", requested by the review of 2026-11-10
(`research_notes/paper1/review_2026-11-10.md`, section "KIT validation a reviewer would want"; items 1, 2, 3, 4, 8, 13).

## 0. Disclosure

- KIT labels (check-up capacities) were already used in Stages K0, K1, K2 and X (GRAYBOX_NOTES §21–23, §25) and KIT is
  the development set of Stage V (§26). Those stages fitted single-charge estimators (raw / IR-compensated bins,
  self-referenced ratios, ridge+GB hybrid); none used a memory of past charges, history features, or a scalar Kalman
  filter, and no result of this stage has been seen. KIT is therefore not untouched data: a positive result here is a
  validation of a method fixed beforehand (paper 1), not a confirmation on unseen data.
- Inputs-only facts seen before fixing this file (no labels): regular charges of cyclic cells start at a median of
  ~3.28–3.40 V (2.5 V-floor cells lower, ~2.7–3.1 V) and end at 4.2 V or 4.09 V; within-cell IQR of the start voltage
  median 0.115 V (116/144 cyclic cells > 50 mV); profile (WLTP) cells start at 2.81–3.23 V (IQR 0.27 V).
  Coverage of the stored curves of 4 cells (P017_1, P033_3, P047_1, P065_1): the extraction `pinn4soh-kit-extract3`
  stores the charge only on a 10 mV grid of **3.40–4.15 V**, and ≥ 95 % of regular charges cover the whole grid on the
  raw-voltage axis. Most of the window variation (below 3.40 V) is therefore NOT in extract3. This is the reason for the
  informativeness gate P0 (§5) and the data-version rule (§1).

## 1. Data and data-version rule

- Per-cell npz files of `rawcurves/kit_extract.py` (kernel source `natsukiseba/pinn4soh-kit-extract3`, `kit.zip`):
  `q_raw` (CC-phase cumulative charge on the raw-voltage grid), `q_ircw` (whole-charge cumulative charge on the
  IR-compensated voltage V − I·R30, R30 from the same charge), per-charge `t0, t1, i_cc, temp, v_start, v_cc_end,
  q_total, r30, cond`; `cells.csv`, `cu.csv`.
- The analysis uses the voltage grid stored in the files (no assumption on its range).
- Data-version rule: the analysis is run on extract3. If P0 fails there, ONE re-extraction is allowed whose only
  change is the stored grid range (lower bound ≤ 2.70 V, upper bound ≤ 4.19 V, 10 mV step; segment detection,
  R30, alignment and `cond` unchanged). The re-extraction run is then the primary result under exactly the thresholds
  below; the extract3 run is reported as uninformative. No other re-run or change.

## 2. Samples

- Cells: age_type 2 (cyclic, 48 conditions) and 3 (profile/WLTP, 12 conditions), ≥ 3 check-ups; cells whose clock
  offset differs from the global mode by > 300 s dropped (as K0).
- Sample = (cell, check-up j ≥ 1). Label = check-up capacity / 3.0 Ah (1/3 C, 25 °C; never an input).
- Inputs = the causal history of the cell's regular operational charges (`cond == 1`) ending before the check-up
  time; check-up charges (`cond == 2`), unmatched (`−1`) and other (`0`) charges are never inputs. The memory is never
  reset (it spans earlier check-up intervals).
- Same sample filter as K0, for comparability: the last regular charge must end ≤ 7 days before the check-up, and its
  mean temperature must be within 8 °C of the chamber temperature; samples failing this are dropped from all arms.
- Condition = (age_type, temperature, charge rate, discharge rate, profile, v_min, v_max) from `cells.csv`
  (expected 60; 3 cells each). Rate (for the rate split) = measured CC current of the cell's regular charges,
  nearest of 1 / 3 / 5 A (as K0).

## 3. Voltage grid (label-free, training cells only — review item 13)

Per fold and per voltage axis (raw for stitch/current/hist/kscalar, IR-compensated whole-charge for stitch-ir):
for every TRAINING cell, the median over its regular charges of the first and of the last covered grid voltage;
lo = 10th percentile over training cells of the per-cell medians of the first covered voltage; hi = 90th percentile
over training cells of the per-cell medians of the last covered voltage, capped at 4.19 V; both snapped to the stored
grid; if hi − lo < 0.06 V the stored grid is used. Test cells never enter the grid. 16 bins of equal increment count
over [lo, hi] (the paper's general estimator uses 16 bins); a bin is defined only if all its 10 mV increments are.

## 4. Estimators (all gradient boosting unless noted)

GB = `HistGradientBoostingRegressor(max_iter=200, min_samples_leaf=5, random_state=0)`, no sample weights, training
columns with < 2 distinct finite values dropped (as `pcdvn/stitch_nasa.py`). Per regular charge, the "charge features"
are its 16 binned increments on the raw axis + CC current, start voltage, CC-end voltage, total charge, mean
temperature.

- **thr**: throughput of regular charges so far (Ah) and hours since the first regular charge.
- **current**: thr + charge features of the last regular charge.
- **hist**: current + mean (NaN-aware) of the charge features of the previous 10 regular charges.
- **stitch** (primary): current + stitched memory on the raw axis: per 10 mV increment the charge of the most recent
  regular charge covering it; 16 bin charges, 16 bin ages (hours since the oldest increment of the bin was seen), and
  the stitched total (sum over the grid, NaN unless every increment has been seen).
- **stitch-ir**: current + the same memory on the IR-compensated whole-charge axis (`q_ircw`).
- **stitch-lin**: linear map of the stitched total (raw axis) to SOH, fitted on training samples with a finite total
  (NaN where undefined; coverage reported).
- **kscalar** (Zheng 2019 / Lai 2021 style; `pcdvn/kstitch.py` `ScalarKF`): every regular charge is turned into a
  full-grid charge estimate (window charge / the window's share of the curve; share from an EMA fine memory once the
  grid is fully seen, else the training mean shape); a scalar Kalman filter with a fade trend fuses them, one step per
  charge. Parameters (σ_e, q_x, q_v, σ_share) maximise the innovation likelihood of the unlabeled charges of 5
  training cells (seeded choice; Nelder–Mead, kstitch bounds, 80 iterations); prior = mean of the training cells'
  first 10 charges. Features: current + filtered estimate and its sd. Windows with < 2 increments or share < 0.05 are
  skipped (predict only).
- References (not gated): **carry** = previous check-up capacity (uses a label); **mean** = training mean SOH.

## 5. Splits, metric, statistics

- **S5** (primary): 5-fold by cell, seeded permutation as K0 (`default_rng(0)`, `ids[i::5]`).
- **ST**: leave-one-temperature-out (0 / 10 / 25 / 40 °C).
- **SR**: leave-one-rate-out (1 / 3 / 5 A). Expected to fail (K0–K2); reported, not gated.
- Metric: per-cell RMSE of SOH ×100 over the cell's check-up samples (each cell is a test cell exactly once per split).
- Aggregation: per condition, the mean per-cell RMSE of a method over its cells; ratio A/B = geometric mean over
  conditions of the per-condition ratios. 95 % CI: cluster bootstrap over conditions (10,000 resamples, seed 0,
  percentile). Sign test: two-sided binomial test of the number of conditions with A < B.
- Strata (descriptive): cyclic (48 conditions) vs profile (12 conditions); per temperature.
- Window variability of a condition (inputs only): median over its cells of the within-cell IQR of the first covered
  voltage of regular charges on the stored raw grid.

## 6. Thresholds (fixed)

- **P0 informativeness (inputs only; printed before any model is fitted)**, S5 test samples: share of samples in
  which the stitched memory covers at least one grid increment that the last charge does not ≥ 0.25, AND mean over
  samples of the fraction of grid increments supplied only by older charges ≥ 0.05. If P0 fails, the verdict is
  UNINFORMATIVE (windows are effectively fixed on the analysis grid; the mechanism then predicts stitch ≈ current) and
  no claim for or against stitching on KIT is made from that run.
- **H1 primary**: S5, pooled 60 conditions: stitch / hist ≤ 0.90 and 95 % CI upper bound < 1.
- **H2 secondary**: S5 stitch / current ≤ 0.85.
- **H3 secondary**: S5 stitch / kscalar ≤ 1.00 (the curve memory must not lose to the scalar filter).
- **F falsification**: in the third of conditions with the lowest window variability (20 conditions), S5 stitch /
  hist within [0.90, 1.10]. (Deviation from the review's "cyclic cells" stratum, fixed now from the inputs-only fact
  that 116/144 cyclic cells have start-voltage IQR > 50 mV, so "cyclic" is not a fixed-window stratum. The
  cyclic-stratum ratio is still reported.) Supporting, not gated: Spearman over the 60 conditions between window
  variability and log(stitch/hist), expected negative.
- **R robustness**: ST stitch / hist ≤ 0.95.
- Verdict: UNINFORMATIVE if P0 fails; else POSITIVE if H1 ∧ F ∧ R; PARTIAL if H1 holds but F or R fails; NULL if H1
  fails. H2, H3 are reported with the verdict. POSITIVE → the paper may state that the stitched memory was validated on
  KIT real operational charges with independent check-up labels; NULL → the claim narrows to "stitching helps only when
  windows vary substantially"; PARTIAL → reported as such with the failing condition named.

## 7. Outputs

`python pcdvn/kit_stitch.py --data /kaggle/tmp/kit --out results/kit_stitch` (unzips `/kaggle/input/**/kit.zip` if
`--data` does not exist). Prints the P0 pre-flight, grids per fold, per-split / per-stratum tables, and a
"=== GO / NO-GO (pre-registered)" block. Saves `samples.csv` (inputs summary, no curves), `preflight.csv`,
`grids.csv`, `cells_rmse.csv` (per split, fold, cell, method), `conditions.csv` (per condition mean RMSE),
`predictions.csv` (per sample, all methods), `ratios.csv` (all ratio / CI / sign-test rows), `verdict.json`.
