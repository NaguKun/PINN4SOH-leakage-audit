# Pre-registration PI12: multi-family bake-off on DEV (KIT + eVTOL), one frozen winner scored ONCE on Farasis + WMG pooled

Fixed 2026-11-14 15:27 +07 (08:27 UTC), BEFORE any computation of this stage on any label (no pi12 code exists yet; no pi12 fit,
prediction or score exists). Session: start 2026-11-14 15:20 +07; no new Kaggle push after 2026-11-15 02:00 +07; final report before
2026-11-15 03:30 +07. Code (new files only): `pcdvn/pi12.py` (feature builder, families, fits; Kaggle), `pcdvn/pi12_eval.py`
(offline dev table, winner rule, held-out gate), `pcdvn/pi12_check.py` (independent recompute, numpy / pandas only).
Results `results/pi12/` (dev/ for the bake-off, verdict.json, ratios.csv, pooled_rmse.csv for the held-out). Kaggle slugs
`pinn4soh-pi12-*`, raw outputs `rawdata/kaggle_out/pi12_*`. Frozen imports (hash-asserted, never edited): pi3.py, kshift.py,
kit_stitch.py, kshift_eval.py, pi2_confirm.py (prefixes as `shrink.FROZEN`), plus pi4_third.py / pi11_third.py / shrink.py / pool.py
(loaders, fold specs) imported unchanged.

## 0. Honest disclosure
- POST HOC. The labels of all four datasets (KIT, eVTOL, Farasis, WMG) were already used by earlier stages (pi4_third, pi11_third,
  shrink, pool, pool2, pi6-pi10). No clean unused public dataset remains (`pi11_prereg.md` §1). The value of this stage is power:
  the held-out of THIS round is Farasis + WMG pooled (10 + 7 = 17 unseen-condition (LCO) conditions), scored ONCE with a winner
  frozen on DEV only. It is a pre-specified consistency test on already-seen labels, not a clean confirmation; it is reported as such.
- What the author already knows about the held-out (from earlier stages): pi4-dlc LCO ratio Farasis 0.934, WMG 0.898; pi2-com
  Farasis 0.795, WMG 0.939; ID pi4-dlc 0.953 / 1.145. The families below were chosen from the DEV diagnostics
  (`resid_analysis.md`: the correction learns protocol-specific ageing rates; between-cell anchor bias dominates eVTOL; clipping helps;
  kNN distance flags the large errors) and the failed-family list, not from held-out per-condition results (which were not reopened).
- Not repeated (failed before): raw pooling of datasets (pool, pool2), importance weighting / CORAL / per-condition standardisation
  (pi10), semi-empirical ageing laws (pi8), per-cell offset from the previous check-up label (pi6/pi7), multi-point OCV deformation,
  local GP, bagging (stab), lambda-shrink toward a baseline with inner CV (shrink).

## 1. Data, folds, baselines (all reused, unchanged)
- DEV: KIT all 177 cells with the published confirm-mode folds (`kshift.fold_specs('confirm')`: ID 5-fold by cell, LTO 4, LRO 3;
  12 folds), eVTOL 22 cells (`pi2_confirm.fold_specs`: ID 5-fold by cell, LCO 13 conditions; 18 folds). Labels, samples, reference OCV
  per fold built from the fold's training cells (as pi4-dlc). Plus LODO inside DEV: train all KIT -> test all eVTOL rows, and train all
  eVTOL -> test all KIT rows (reference OCV from the training dataset's cells only). Farasis / WMG are never loaded by any DEV kernel.
- HELD-OUT: Farasis 16 cells (`pi4_third` folds: ID 5-fold by cell, LCO 10 groups, data `pinn4soh-pool-farkit`), WMG LG M50 18 cells
  (`pi11_third` folds: ID 5-fold by cell, LCO 7 sample conditions with strict holdout, extraction `rawcurves/wmg_extract_kit.py --labels`).
  Baseline predictions (current, hist, stitch, stitch-ir, kscalar) and pi4-dlc / pi2-com are the SAVED rows of
  `results/pi4_third/predictions.csv` and `results/pi11_third/predictions.csv`; the winner's held-out rows are merged on
  (split, fold, cell, j) and y must match exactly (max |diff| reported, must be 0).
- DEV baselines and pi4-dlc reference: saved `results/shrink/kit_confirm/predictions.csv` (pi4-dlc = `ridge+com`) and
  `results/shrink/evtol/predictions.csv`. Best baselines fixed: KIT ID hist, LTO stitch-ir, LRO stitch-ir (published dev choice);
  eVTOL = the BASE estimator with the smallest geometric mean per split in the saved file (published: ID stitch-ir, LCO stitch).
- Metric (unchanged): per-sample prediction -> per-cell RMSE (SOH x 100) -> per-condition mean -> ratio to the best baseline per
  condition -> geometric mean over conditions; 95 % CI by condition bootstrap (10,000, seed 0); pooled RMSE over all test rows.

## 2. Families and configurations (8 families, 17 configurations; fixed now, none added later)
Notation: F_dl = the 22 pi4-dlc inputs (`pi3.F_DL`), T = [x_thr, x_hours] (usage), F_inv = F_dl (no usage columns), "com" = the
frozen pi4-dlc committee (RidgeCV anchor + mean of GP / 5-seed MLP / GB residual learners, `pi3.fit_predict(.., 'com', True)`),
"clip" = test inputs clipped to the training range (always on). Early reference of a cell = median over its first 5 regular charges
(label-free, as the existing `_rel` features). y0_c = BOL label of a TRAINING cell (cu.csv check-up j = 0, same units as y);
ybar0 = mean of y0_c over the fold's training cells. Test-cell labels never enter any statistic.
- A INV-MONO (protocol-invariant inputs only + monotone learner). A1: ridge on F_inv + HistGB residual with monotone constraint
  (+1 on every Q2 column incl. `_rel`, 0 elsewhere; 150 it, lr 0.05, leaf 20, l2 1). A2: monotone HistGB directly on F_inv (same
  constraints, 300 it, lr 0.05, leaf 20, l2 1). No T, no committee.
- B SELF-NORM (target relative to the cell's own BOL; prediction = ybar0 x fhat). Inputs F_rel = Q2_v_h / early(Q2_v) for
  v in {cd0x, cd0v, cdax, c0v, k1, k3, k10}, span_h / early(span), dlogR30_h, invT (dimensionless / self-referenced only).
  Target of training rows f = y / y0_c. B1: fhat = median(Q2_cd0x_h_rel, Q2_k3_h_rel, Q2_cdax_h_rel) (no fit). B2: fhat = ridge(F_rel).
  B3: fhat = com(F_rel).
- C ROBUST-SHRINK (shrink the learned correction toward 0 by domain distance instead of rejecting). d_norm of a test row = its 5th
  nearest-neighbour distance to the training rows (standardised clipped F_dl + T, training median imputation) divided by the
  median of the training rows' leave-own-cell-out 5th-NN distance; s = 1 if d_norm <= 1 else 1 / d_norm^2. C1: Huber anchor
  (sklearn HuberRegressor, epsilon 1.35, alpha 1e-3, standardised inputs) + s x mean(GP, MLP, GB) residual of the Huber anchor.
  C2: ridge anchor + s x (the pi4-dlc committee residual), i.e. pi4-dlc with distance-shrunk correction.
- D RELAX (relaxation features, Zhu 2022 Nat Commun motivation). R = [relax_post_h, relax_post_h - early(relax_post),
  dpost_h, dpost_h - early(dpost), dpre_h, relax_pre (last), b_post (last) - early(b_post), relax_post30 (last)]. D1: com on F_dl + T + R.
  D2: com on F_inv + R (no usage columns).
- E TR-ANCHOR (temperature / resistance normalised multiplicative anchor, low capacity, no usage). y = Q2a x (b0 + b1 dinvT +
  b2 dlogR30_h + b3 (relax_post_h - early) + b4 (s_lo_h - mean)), weighted least squares with per-cell weight 1/n_cell and ridge
  1e-3 on b1..b4, dinvT = invT - training mean. E1: Q2a = Q2_cd0x_h. E2: Q2a = Q2_k3_h.
- F DIST-STACK (weights learned across DEV datasets). p = w x pi4-dlc + (1 - w) x base, logit w = alpha + beta x log(d_norm),
  (alpha, beta) minimise the dataset-balanced, cell-weighted squared error over the DEV out-of-fold test rows (KIT ID/LTO/LRO,
  eVTOL ID/LCO; each dataset weight 1/2, each cell 1/n_rows within dataset). DEV score of F uses cross-dataset fitting only
  (parameters fitted on KIT rows score eVTOL and vice versa); the frozen held-out parameters are fitted on both. F1: base =
  stitch-ir. F2: base = (stitch-ir + hist) / 2.
- G CAUSAL-MONO (trajectory consistency, label-free post-processing of a cell's own past predictions). For a test cell with
  predictions p_1..p_J in time order, the output at j = the value at j of the non-increasing isotonic regression of p_1..p_j
  (only past and current samples of that cell). G1: on pi4-dlc. G2: on stitch-ir.
- H BOL-OFFSET (additive self-calibration toward the training BOL level, no test label). p = pi4-dlc(x) + kappa x (ybar0 -
  pi4-dlc(x_BOL)), x_BOL = the same fold's features of a pseudo-sample of the test cell at its 5th regular charge (k = 4; usage
  columns at that charge). H1 kappa = 1. H2 kappa = 0.5.
- References (not eligible): pi4-dlc (saved, and refit as D0 for the reproduction check and as the input of F, G, H, C2).

## 3. DEV score and winner rule (one number)
- Ratios on DEV vs the fixed best baselines (§1). U_KIT = sqrt(r_LTO x r_LRO), U_eV = r_LCO, I_KIT, I_eV = ID ratios.
- J = sqrt(U_KIT x U_eV) x max(1, max(I_KIT, I_eV) / 1.05).
- WINNER = argmin J over the 17 configurations of §2; ties (J within 0.005) go to the configuration listed first in §2.
  The winner is run on the held-out whatever its DEV value; the DEV J of pi4-dlc is reported (computed from the saved predictions)
  and "beats pi4-dlc on DEV" is reported. LODO (KIT -> eVTOL, eVTOL -> KIT; unseen rows vs the target's in-dataset best baseline)
  is reported for every family that can run there (A-E, G1, H), NOT used in J.
- Freeze: the winner's configuration JSON and the SHA-256 of pi12.py (and pi12_eval.py, pi12_check.py) are written to §6 BEFORE the
  held-out kernel is pushed. The held-out kernel runs once. A crash from a pure code error may be fixed (logged) without changing the
  configuration.

## 4. Held-out gate (pooled Farasis + WMG; applied as written)
- Per dataset, best baseline per split = the BASE estimator (current, hist, stitch, stitch-ir, kscalar) with the smallest geometric
  mean per-condition RMSE in that split (as pi4_third / pi11_third).
- Pooled ratio R = geometric mean over the 17 LCO conditions (10 Farasis + 7 WMG) of (winner per-condition RMSE / per-condition
  RMSE of that dataset's LCO best baseline). CI: 10,000 bootstrap resamples, seed 0 (`numpy.random.default_rng(0)`), stratified by
  dataset (Farasis conditions resampled within Farasis, then WMG within WMG, in that order per draw), percentile 2.5 / 97.5.
- GATE: (i) R <= 0.85 AND CI upper < 1; (ii) LCO pooled RMSE <= that of the LCO best baseline in BOTH datasets; (iii) ID ratio
  (geometric mean over conditions, vs the ID best baseline) <= 1.05 in BOTH datasets. PASS only if (i)-(iii) all hold.
- IMPROVEMENT CLAIM: the winner is a new improvement only if it PASSES the gate AND its R is lower than pi4-dlc's R (§5).
- Also reported (not gated): per-dataset LCO ratios and CIs, sign counts, pi2-com.

## 5. Reference values of the gate for the existing estimators (computed AFTER this file's §0-§4 were fixed, from the saved
predictions only; POST HOC; to be filled by `pcdvn/pi12_check.py --mode ref` before any pi12 fit)
Computed 2026-11-14 15:33 +07 (`results/pi12/ref/ref_gate.json`, `ratios.csv`, `pooled_rmse.csv`); per-dataset values reproduce
the published pi4_third / pi11_third numbers exactly. POST HOC recomputation on saved predictions; no fit.
| estimator | R (17 LCO cond.) | 95 % CI (stratified) | better | Farasis LCO / WMG LCO | pooled LCO vs best (F / W) | ID ratio (F / W) | gate |
|---|---|---|---|---|---|---|---|
| pi4-dlc | 0.919 | [0.712, 1.242] | 11/17 | 0.934 / 0.898 | 2.512 vs 2.760 / 2.751 vs 2.966 (PASS) | 0.953 / 1.145 (FAIL) | FAIL (R, ID) |
| pi2-com | 0.851 | [0.623, 1.198] | 9/17 | 0.795 / 0.939 | 2.693 vs 2.760 / 2.741 vs 2.966 (PASS) | 0.943 / 1.020 (PASS) | FAIL (R > 0.85 by 0.001, CI) |
Best baselines: Farasis LCO hist, ID stitch-ir; WMG LCO stitch-ir, ID stitch. Benchmark to beat for an improvement claim: R < 0.919
(pi4-dlc) together with a gate PASS.

## 6. Log (append only)
- 2026-11-14 15:27 +07: §0-§4 fixed. Nothing computed.
- 2026-11-14 15:33 +07: §5 reference values computed (above), before any pi12 code was run.
- 2026-11-14 15:50 +07: `pcdvn/pi12.py` written; local smoke only (30 KIT cells, 1-2 folds, eVTOL 1 fold, LODO on the 30-cell
  subset; never scored, numbers not used). Implementation detail fixed before any DEV run (consistent with "clip always on" in §2):
  in E the anchor Q2a of a test row is also clipped to the training range (the smoke showed Q2_k3_h outliers); NaN Q2a -> Q2_cd0x,
  then the training mean label. B1 falls back to the training median of f when all three rel ratios are NaN. F / G are applied
  offline (`pi12_eval.py`) to the D0 (= pi4-dlc refit) / saved stitch-ir rows; in the held-out the same post-processing is applied
  to the D0 refit of the held-out kernel. G on WMG LCO uses the scored rows of the fold (held-out condition only).
  DEV kernels: pinn4soh-pi12-deva (D0, A1, A2, B1, B2, C2, E1, E2, H1, H2), -devb (B3), -devc (C1), -devd (D1, D2); tasks
  kit (12 folds), evtol (18 folds), lodo (kit->evtol, evtol->kit). Farasis / WMG not attached to any DEV kernel.
- 2026-11-14 15:38 +07: code dataset updated; DEV kernels deva / devb / devc / devd pushed (pi12.py sha256 at push printed by the
  kernels).
- 2026-11-14 15:45 +07: `pcdvn/pi12_eval.py` written. Pipeline tests (disclosed): (1) DEV path on FAKE fitted columns (saved
  pi4-dlc + noise, random d_norm) -- as a side effect it printed the real DEV ratios of the post-processing configurations G1 / G2
  (applied to the saved pi4-dlc / stitch-ir rows) and of F with random d_norm; nothing in §2-§3 was changed afterwards. (2) HELD-OUT
  path: a first test with winner "G1" computed G1 on the saved held-out rows into a temp file but crashed (code bug: duplicated
  method name) BEFORE any ratio / RMSE was computed or printed; the file was deleted unread. The bug was fixed and the path was
  re-tested with winner = an exact copy of the saved pi4-dlc ("D0" column = saved pi4-dlc): eval and `pi12_check.py` both reproduce
  the §5 pi4-dlc values (R 0.9190 [0.7115, 1.2418]), i.e. no new held-out information.
- 2026-11-14 16:17 +07 DEV RESULT AND FREEZE (before any held-out fit). All four DEV kernels complete (deva 22.2 min, devb 6.7,
  devc 20.9, devd 34.6; all printed pi12.py sha256 e5c18f557c096699dcf6b7c559ab13e3879666896d44dddb5c0a7e24ed1fbcba, eVTOL labels REAL).
  Reproduction: D0 = saved pi4-dlc, max |diff| 1.4e-13 (KIT 3198 rows) / 1.1e-13 (eVTOL 840 rows). Single evaluation
  `pcdvn/pi12_eval.py dev` (log results/pi12/dev/eval.log; dev_table.csv, ratios.csv, lodo_table.csv, winner.json).
  DEV table (ratio vs best baseline: KIT ID / LTO / LRO, eVTOL ID / LCO; J):
  pi4-dlc 0.645 / 0.732 / 0.440, 1.248 / 0.772, J 0.787 | A1 1.109 / 1.012 / 0.754, 1.812 / 1.212, J 1.776 | A2 1.078 / 0.938 / 0.617,
  2.123 / 1.432, J 2.110 | B1 2.263 / 1.221 / 0.756, 4.906 / 3.039, J 7.982 | B2 2.114 / 1.289 / 0.825, 2.599 / 1.474, J 3.052 |
  B3 1.152 / 0.913 / 0.615, 2.049 / 1.460, J 2.041 | C1 1.155 / 1.012 / 0.597, 1.340 / 0.851, J 1.038 | C2 1.107 / 1.032 / 0.598,
  1.342 / 0.862, J 1.052 | D1 0.631 / 0.788 / 0.441, 1.477 / 0.875, J 1.010 | D2 0.854 / 0.871 / 0.616, 1.455 / 1.011, J 1.193 |
  E1 2.805 / 1.788 / 1.197, 2.272 / 1.458, J 3.901 | E2 5.292 / 2.853 / 2.012, 6.131 / 3.825, J 17.678 | F1 0.758 / 0.799 / 0.661,
  1.248 / 0.772, J 0.891 | F2 0.687 / 0.810 / 0.682, 1.248 / 0.772, J 0.900 | G1 0.636 / 0.721 / 0.437, 1.232 / 0.767, J 0.770 |
  G2 1.066 / 0.997 / 1.001, 0.999 / 0.999, J 1.014 | H1 1.506 / 1.037 / 0.673, 2.685 / 1.673, J 3.023 | H2 0.944 / 0.815 / 0.520,
  1.638 / 0.947, J 1.224. Stacking (F) cross-dataset parameters: KIT-fitted (alpha, beta) F1 (369, -199) is a hard switch, eVTOL-fitted
  (0.59, -1.71); F scores on eVTOL equal pi4-dlc (w = 1). LODO (reported only): every configuration 2.3-34x the target's in-dataset
  best baseline (D0 unseen 4.66 eVTOL / 2.58 KIT; best D1 3.75 on eVTOL, E1 2.29 on KIT); no configuration transfers across DEV datasets.
  WINNER by the §3 rule: **G1** (J 0.770; unique, next F1 0.891), beats pi4-dlc on DEV (0.770 < 0.787) by a small margin; it is
  pi4-dlc plus causal isotonic smoothing. Only G1 and the reference beat J = 0.8; every new fitted family (A-E, H) is worse than
  pi4-dlc on DEV, most of them much worse (also in-dataset ID).
  FROZEN: research_notes/paper1/pi12_frozen.json (copy results/pi12/frozen.json) sha256 dea4a546846f6cb90da10972c9ad75ba15178ca686199c5015bfb3d6fb4baa74; fitted cfgs on the held-out = D0 only,
  G1 applied by pi12_eval.py heldout. Code sha256: pcdvn/pi12.py 1953494cde5fb83ee1ccedd0643911e017cc0a13c13ddcfe6460db5c932b1bd8
  (differs from the DEV-run hash only by the --datasets option of the heldout command, added 15:56 before any DEV result was
  read; fit code unchanged), pcdvn/pi12_eval.py 12eb4550f1dcbbfec634bcfd23daa2ae76c8cfbe8f2182a3882e11f6626d4b0a,
  pcdvn/pi12_check.py 6d52f1dd18334a0cb77e1aed2788e906090fa5ca4deeb3b86c68bc104f84c616.
  Plan: one dry run on WMG with SYNTHETIC labels only (kernel pinn4soh-pi12-dry, --datasets wmg, extraction without --labels), then
  ONE held-out kernel pinn4soh-pi12-ho (WMG extraction --labels + Farasis farkit; pi12.py heldout), evaluated once.
- 2026-11-14 16:26 +0700: dry run pinn4soh-pi12-dry COMPLETE (WMG SYNTHETIC labels only; pi12.py sha256 1953494c... = frozen; 133 samples, 18 cells, 12 folds as pi11; nothing scored). Held-out kernel pinn4soh-pi12-ho pushed ONCE now (WMG extraction --labels + Farasis farkit; pi12.py heldout --frozen research_notes/paper1/pi12_frozen.json).
- 2026-11-14 16:30 +07: held-out kernel pinn4soh-pi12-ho COMPLETE (pushed once; 1.3 min fit; WMG labels REAL, 18 cells, 133 samples,
  12 folds; Farasis REAL, 16 cells, 293 samples, 15 folds; printed pi12.py sha256 = frozen 1953494c...; frozen config G1). Evaluated
  ONCE with `pi12_eval.py heldout` (results/pi12/heldout_eval.log, eval_gate.json, heldout_pred.csv); independent recompute
  `pi12_check.py --mode heldout` (results/pi12/check.log, verdict.json, ratios.csv, pooled_rmse.csv). No code or setting changed.

## 7. Result (held-out Farasis + WMG pooled, single run; POST HOC on already-used labels; gate of §4 applied as written)
Reproduction: D0 refit = saved pi4-dlc, max |diff| 6.7e-16 (Farasis 586 rows) / 4.4e-16 (WMG 266 rows); held-out rows match the
saved rows (y max |diff| 0). `pi12_check.py` AGREES with `pi12_eval.py` to all printed digits (R, CI, per-dataset ratios, pooled).
| estimator | R (17 LCO cond.) | 95 % CI (stratified, 10,000, seed 0) | better | Farasis LCO / WMG LCO | pooled LCO vs best (F / W) | ID ratio (F / W) | gate |
|---|---|---|---|---|---|---|---|
| **pi12 = G1 (winner)** | **0.911** | [0.698, 1.251] | 12/17 | 0.922 (8/10) / 0.895 (4/7) | 2.470 vs 2.760 / 2.750 vs 2.966 (PASS) | 0.945 / **1.067** (FAIL) | **FAIL** (R > 0.85, CI upper > 1, WMG ID > 1.05) |
| pi4-dlc (reference) | 0.919 | [0.712, 1.242] | 11/17 | 0.934 / 0.898 | 2.512 / 2.751 (PASS) | 0.953 / 1.145 | FAIL |
| pi2-com (reference) | 0.851 | [0.623, 1.198] | 9/17 | 0.795 / 0.939 | 2.693 / 2.741 (PASS) | 0.943 / 1.020 | FAIL |
Pooled ID RMSE G1: Farasis 2.011 vs 2.277 (stitch-ir), WMG 1.323 vs 1.326 (stitch). Best baselines: Farasis LCO hist / ID stitch-ir,
WMG LCO stitch-ir / ID stitch.
**VERDICT: FAIL. No improvement claim** (the claim needs a gate PASS; R of G1 0.911 is only marginally below pi4-dlc's 0.919).
Reading (descriptive, not a test): causal isotonic smoothing of pi4-dlc changes it little and consistently in the right direction on all
four datasets (DEV J 0.787 -> 0.770; held-out R 0.919 -> 0.911, WMG ID 1.145 -> 1.067, Farasis LCO 0.934 -> 0.922), but it does not
create the cross-condition advantage the gate asks for. None of the 8 families (16 fitted / post-processed configurations besides G1)
beat pi4-dlc even on DEV; protocol-invariant inputs (A), BOL self-normalisation (B, H), distance-shrunk corrections (C), relaxation
features (D), low-capacity T / R-normalised anchors (E) and dev-learned distance stacking (F) were all worse than pi4-dlc in-dataset,
and every configuration failed LODO between KIT and eVTOL by a factor 2-34 vs the target's in-dataset best baseline. With the
17-condition pooled held-out, the CI half-width of R is about 0.25-0.35, so a true ratio near 0.9 cannot pass a "CI upper < 1" gate.
