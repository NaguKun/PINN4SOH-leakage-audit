# Pre-registration: self-calibrating stitching on RWTH home-storage field data (Stage SC)

Fixed 2026-11-10 16:15 (+07), after development on NASA Randomized Battery Usage and KIT and BEFORE
`pcdvn/rwth_selfcal.py` was run on the RWTH field data. Purpose: test whether a label-free, causal correction of the
voltage axis, identified from overlapping partial charges, removes enough of the condition-dependent bias of
voltage-window estimators on the field data (GRAYBOX_NOTES.md §28: every window estimator 18–55 pp vs 3.6 for a time
trend) to make the stitched memory useful there. Code frozen at (sha256):
`pcdvn/selfcal.py` 628bef96…e20b8f, `pcdvn/rwth_selfcal.py` bbf8d381…060dae, `pcdvn/rwth_stitch.py` (imported,
unchanged) 7973e75a…c6a726.

## 0. Disclosure

- **The field results of the uncorrected estimators have been seen.** Stage RS (`rwth_stitch_prereg.md`, GRAYBOX §28)
  reported, on the same samples and labels, the per-system and mean errors of current / hist / hist-w / stitch on the
  measured and on the IR-corrected axis, kscalar, the one-coefficient maps, the time and throughput trends, carry and
  no fade, the label range (0.77–1.02, mean drop 5.9 pp), and the verifier's post-hoc findings (ID 1 sweeps the whole
  grid with ~1/5 of its usual charge from ~2018-04 to 2019-06; ID 7 has a current-dependent overpotential comparable to
  its grid width). The self-calibration was motivated by those results. This is therefore a pre-specified test of a
  method designed after seeing the field failure, not a blind test; a positive result would need confirmation on
  untouched data (the CMU eVTOL data are reserved for that and were not touched here).
- No self-calibration quantity (fit, out-of-sample mismatch, corrected grid) and no new quantity of any kind has been
  computed on the RWTH data before this file was fixed. The code was smoke-tested only on the synthetic look-alike
  of Stage RS (`/tmp/rwth_smoke`, not real data).
- **Development (labels seen; GRAYBOX §29):** constants of `selfcal.py` were fixed on synthetic data and on NASA RW9
  (label-free quantities only). Two label-free design decisions were made there: (i) the pair set is fixed at the
  pairs that overlap on the prior (IR) axis and a pair whose overlap a candidate correction destroys is charged
  rho(E_MISS) (otherwise the fit lowers the mean mismatch by removing difficult overlaps); (ii) a first-order RC term
  (polarisation building up from zero at the charge start) was tried on RW9 and rejected: on a fixed pair set it gave
  no consistent out-of-sample gain and destroyed overlaps. Labels of the development data were looked at only after
  the method was fixed, and nothing was changed afterwards. Development outcome:
  - KIT (177 cells, 5-fold by cell): every cell charges at one current in a climate chamber, so the fit was skipped
    for lack of condition diversity in 168/177 cells (sc = running-IR axis). stitch-sc / hist-sc 0.999 [0.925, 1.076],
    stitch-sc / stitch 1.063 [0.999, 1.136], stitch-sc / stitch-ir 1.023 (geometric means over 60 conditions).
  - NASA topup (24 cells, all charges at 2 A): fit skipped (no diversity); stitch-sc 36.1 vs stitch-ir 35.9, stitch
    35.7, hist 44.4 (×1e-3).
  - NASA walk (4 cells, 0.75–4.5 A): fitted, theta ≈ the IR prior (a 0.234–0.266 V/C vs prior 0.234–0.266, b = 0);
    out-of-sample pair mismatch 0.2–2.2 % below the IR axis (about 50 % below the raw axis); stitch-sc 71.2 vs stitch
    73.4, stitch-ir 73.4, hist 70.3, hist-sc 64.2, current 71.4 (×1e-3; 4 cells, nothing testable). Pairs of charges
    at the SAME current disagree by a median |log ratio| of 0.79 on these cells: the distortion there is dynamic
    (polarisation carried over sub-second rests), which a static correction cannot remove.
  So the development data could not show a gain: they either lack within-battery condition variation (KIT, topup) or
  are dominated by dynamic effects (walk). The field data are the first data with the targeted variation
  (PV-driven current within and between charges, seasonal housing temperature).

## 1. Data, samples, labels, raw and IR axes

Identical to `rwth_stitch_prereg.md` §1–§4 and implemented by importing `pcdvn/rwth_stitch.py` unchanged: the output of
kernel `natsukiseba/pinn4soh-rwth-extract` (`rwth.zip`, no re-extraction), the label rule, test cuts and exclusion
intervals, the operational charges (test charges never inputs), the 7-day sample filter (on the raw axis, as before,
so the sample set is the same), the reference test, sets P (LMO/NMC {1–10, 12}, primary) and L (LFP {14, 15, 17, 19,
20, 21}, reported, not gated), the raw and IR axes with their grids, references and usable flags.
Consistency check after the run: labels y and the raw-axis predictions current / hist / hist-w / stitch and time / thr
must equal `results/rwth_stitch/predictions.csv`; if not, that is a bug, which is fixed and the run repeated
(documented); thresholds are not changed.

## 2. The self-calibrated axis 'sc' (`pcdvn/selfcal.py`, constants as frozen)

- Per system, per 10 s block of an operational charge: U = V_cell − eta(x, T), eta(x, T) = x (a + b|x|) exp(k (25 − T)),
  x = I / C_nom (pack current over nominal pack Ah), T = housing temperature (`T_Bat`; NaN blocks → median of the fit
  window; a charge without temperature → system median).
- theta = (a, b, k) fitted label-free by minimising the mean pseudo-Huber (delta 0.1) log-ratio mismatch of the charge
  between the common lower and upper corrected voltages (running maximum of U, overlap ≥ 15 mV per cell) of pairs of
  charges: each charge with up to 20 preceding charges ending within 7 days; at most 1,500 pairs per fit (seeded
  subsample); pair set fixed at the pairs that overlap on the prior axis; lost overlaps charged rho(1.0); ridge 1e-4 on
  ((theta − theta0) / (0.1, 0.1, 0.03))^2; theta0 = (R C_nom, 0, 0) with R the rwth_stitch running ohmic estimate (0
  where undefined); bounds a, b ∈ [0, 0.6], k ∈ [0, 0.08]; Nelder–Mead, ≤ 120 iterations, started from the previous fit.
- Causal schedule: a fit after every 50th operational charge on the most recent 300 charges ending within 90 days;
  ≥ 30 pairs required. The charges up to the next fit use the new fit; if the window's C-rate IQR < 0.05 and its
  temperature IQR < 3 K, the fit is skipped and those charges keep their own IR axis; k is fitted only when the
  temperature IQR ≥ 3 K (else k = 0); after a fit with too few pairs the previous fit is kept. Charges before the first
  fit use the IR axis (none where R is undefined).
- Grid, reference curve, usable flags, memory, ratios on the sc axis: the rules of `rwth_stitch_prereg.md` §4–§5
  applied to U (grid from the system's sc-axis charges before its first test's cut; ≥ 20 such charges required).
- Label-free out-of-sample score of every fit: mean mismatch on the pairs whose later charge is one of the next 50
  charges (fixed pair set as above), for the fit, for theta0 (IR axis) and for theta = 0 (raw axis).

## 3. Estimators

- On the sc axis, defined exactly as the raw-axis estimators of `rwth_stitch_prereg.md` §5: **current-sc**,
  **hist-sc**, **hist-w-sc** (pooled ratio of all usable sc-axis charges over the time span of the sc memory, at least
  the last 10), **stitch-sc**; one-coefficient LOSO maps anchored at no change **stitch-sc-lin**, **hist-w-sc-lin**.
- Recomputed for comparison (same definitions as Stage RS): current, hist, hist-w, stitch (raw), the same on the IR
  axis, stitch-lin, hist-w-lin, **time**, thr, carry, no fade (ŷ = 1). kscalar is not recomputed.

## 4. Metric and statistics

As `rwth_stitch_prereg.md` §6: per-system RMSE ×100 (pp of the first-test capacity); pair A/B on the systems where both
are defined on ≥ 1 common sample: geometric mean over systems of RMSE ratios, 95 % percentile bootstrap over systems
(10,000, seed 0), wins, two-sided sign test, Wilcoxon (reported).

## 5. Thresholds (fixed; set P)

- **G0 sufficiency**: ≥ 6 evaluated P systems and ≥ 12 samples (as RS). Else INSUFFICIENT.
- **C0 mechanism (label-free)**: the pooled out-of-sample mismatch of the sc fits is below that of the IR axis in
  ≥ 2/3 (rounded up) of the P systems with ≥ 1 scored fit. Reported with the verdict; if C0 fails, any H1/H2 pass is
  labelled "not supported by the mechanism check".
- **H1 primary**: stitch-sc / hist-w-sc ≤ 0.85, bootstrap CI upper < 1, stitch-sc better in ≥ 2/3 of the systems
  (rounded up).
- **H2**: stitch-sc / stitch ≤ 0.85 and CI upper < 1 (the self-calibration improves the stitched memory).
- **T field usefulness**: stitch-sc / time ≤ 1.00 and CI upper < 1 (the corrected memory beats a trend in time fitted
  on the other systems).
- Reported, not gated: hist-w-sc / time, hist-sc / time, current-sc / time, stitch-sc-lin / time, hist-w-sc-lin /
  time (whether ANY window estimator beats the time trend; only stitch-sc / time is gated, the rest are exploratory
  and uncorrected); stitch-sc / stitch-ir; hist-w-sc / hist-w; stitch-sc / hist-sc, / current-sc; time / no fade;
  absolute mean RMSE of every estimator against time (3.6 in RS) and no fade (7.1); the share of tests whose sc
  memory extends the last usable charge by ≥ 20 % of the grid; everything for set L.
- **Verdict**: INSUFFICIENT if G0 fails; POSITIVE if H1 ∧ H2; PARTIAL if exactly one of H1, H2 (named); NULL if
  neither. T is reported as a separate field-usefulness verdict.
- Consequences: POSITIVE → the paper may state that self-calibration made the stitched memory beat both the plain
  memory and an information-matched history average on the field data, as a pre-specified but not blind test (§0),
  pending confirmation on untouched data. T PASS → a corrected window estimator beat the time trend. NULL / T FAIL →
  reported as such; the field limitation of §8.3 stands, now also for a label-free condition correction.

## 6. Run

One Kaggle CPU kernel `pinn4soh-selfcal-rwth`:
`python pcdvn/rwth_selfcal.py --data /kaggle/tmp/rwth --out results/rwth_selfcal` (kernel source
`natsukiseba/pinn4soh-rwth-extract`). Outputs `calibration.csv`, `fits.json`, `samples.csv`, `predictions.csv`,
`systems_rmse.csv`, `ratios.csv`, `verdict.json`. A crash may be fixed and the run repeated (documented); no constant,
estimator or threshold is changed after any output of this stage is seen. Whatever comes out is reported.
