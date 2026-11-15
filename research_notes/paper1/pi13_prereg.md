# Pre-registration PI13: large bake-off of refinements AROUND pi4-dlc / G1 on DEV (KIT + eVTOL); two frozen candidates scored ONCE on Farasis + WMG pooled

Fixed 2026-11-14 22:21 +07 (15:21 UTC), BEFORE any pi13 computation on any label (no pi13 code has been run; no pi13 fit,
prediction or score exists). Session: start 2026-11-14 22:15 +07; no new Kaggle push after 2026-11-15 06:30 +07; final report before
2026-11-15 08:00 +07. Code (new files only): `pcdvn/pi13.py` (component fits per fold; Kaggle), `pcdvn/pi13_eval.py` (offline
combinators, DEV table of every configuration, selection, held-out gate), `pcdvn/pi13_check.py` (independent recompute of the
held-out gate from the saved predictions, numpy / pandas only). Results `results/pi13/` (dev/ with the full table of every
configuration; verdict.json, ratios.csv, pooled_rmse.csv, check.log for the held-out). Kaggle slugs `pinn4soh-pi13-*`, raw outputs
`rawdata/kaggle_out/pi13_*`. Frozen imports (hash-asserted, never edited): pi3.py, kshift.py, kit_stitch.py, kshift_eval.py,
pi2_confirm.py (`shrink.FROZEN`) and pi12.py (sha256 1953494c..., the frozen pi12 held-out version; its feature builder `feats`,
loaders `load` / `resolve`, `dnorm` and `causal_iso` are reused unchanged so that the V00 / c0 / M1 core reproduces pi4-dlc).

## 0. Honest disclosure
- POST HOC. Farasis and WMG labels were already used by pi4_third, pi11_third, the pooling / shrink stages and pi12. In the series of
  frozen-winner held-out tests this is at least the FOURTH look at these labels. The held-out result is a pre-specified consistency
  test on already-seen labels, not a clean confirmation, and is reported as such.
- What is already known about the held-out (pi12 §5 / §7): pi4-dlc R 0.919 [0.712, 1.242], Farasis LCO 0.934 / WMG LCO 0.898,
  ID 0.953 / 1.145; G1 R 0.911 [0.698, 1.251], ID 0.945 / 1.067; pi2-com R 0.851 [0.623, 1.198], Farasis LCO 0.795, ID 0.943 / 1.020.
  The S axis below (blends with pi2-com / stitch-ir) was suggested by the task with this knowledge (pi2-com is better than pi4-dlc on
  Farasis LCO and WMG ID on the held-out); selection itself uses DEV only, but this is a researcher-degree-of-freedom risk and is
  disclosed. No held-out per-condition result was reopened to design the grid.
- Winner's curse: about 1,400 configurations are scored on the same DEV conditions (KIT LTO 4 + LRO 3, eVTOL LCO 13, plus ID).
  The DEV J of the top-1 is optimistically biased; the DEV J gap between the top-1 and pi4-dlc (0.787) / G1 (0.770) is reported and
  should be read with that bias in mind. The top-5 ensemble is the pre-declared hedge.
- Power: with 17 pooled LCO conditions the CI half-width of R is ~0.25-0.35 (pi12); a true ratio near ~0.7 is needed to pass
  "CI upper < 1". The gate is applied as written regardless.
- Not repeated (failed in pi6-pi12): raw pooling, importance weighting / CORAL / per-condition standardisation, semi-empirical
  ageing laws, per-cell offset from previous labels, BOL self-normalised targets (B, H), protocol-invariant monotone learners (A),
  Huber anchors (C1), relaxation features (D), T/R anchors (E), learned distance stacking (F), local GP, bagging, inner-CV
  lambda-shrink toward a baseline. Every configuration below keeps the pi4-dlc structure (ridge anchor on dimensionless F_dl
  features + residual committee, test inputs clipped) and varies one or more of its knobs, plus causal per-cell post-processing.
- Pipeline tests (smoke, dry run) use SYNTHETIC labels only; no real DEV or held-out ratio is printed before the DEV bake-off
  run (§3) and the single held-out run (§4) respectively.

## 1. Data, folds, baselines, metric (identical to pi12 §1)
- DEV: KIT 177 cells, confirm folds (ID 5, LTO 4, LRO 3; 12 folds); eVTOL 22 cells (ID 5, LCO 13; 18 folds). Reference OCV per fold
  from the fold's training cells. Farasis / WMG are never loaded by any DEV kernel. No LODO in this stage.
- HELD-OUT: Farasis 16 cells (pi4_third folds; data `pinn4soh-pool-farkit`), WMG 18 cells (pi11_third folds, strict LCO holdout;
  extraction `rawcurves/wmg_extract_kit.py --labels`). Baselines, pi4-dlc and pi2-com are the SAVED rows of
  `results/pi4_third/predictions.csv` and `results/pi11_third/predictions.csv`; candidate rows merged on (split, fold, cell, j) with
  y equal (max |diff| must be 0).
- DEV saved rows: `results/shrink/kit_confirm/predictions.csv`, `results/shrink/evtol/predictions.csv` (baselines, pi4-dlc =
  `ridge+com`); pi2-com DEV rows from `results/pi3/kit_confirm/predictions.csv`, `results/pi3/evtol/predictions.csv` (same rows,
  y identical, checked). Best DEV baselines fixed: KIT ID hist, LTO stitch-ir, LRO stitch-ir; eVTOL ID stitch-ir, LCO stitch.
- Metric: per-sample -> per-cell RMSE (SOH x 100) -> per-condition mean (split, cond_id, stratum) -> ratio to the best baseline ->
  geometric mean over conditions.

## 2. Configuration space (fixed now; nothing added later)
A configuration is (V, C, M, K, S, P). Components are fitted per fold on the training cells; the test rows' prediction is built
offline from the saved components (`pi13_eval.py`).

V - fitted variant (13; inputs = columns of the pi12 wide feature table; T = [x_thr, x_hours]; anchor = ridge on `kshift.prep`ed
inputs; residual learners fit the anchor's training residual r):
| V | inputs | anchor | target of residual learners |
|---|---|---|---|
| V00 | F_dl (22) + T | RidgeCV(logspace(-3,3,13)) | r = y - ridge (pi4-dlc) |
| V01 | F_dl | RidgeCV | additive |
| V02 | F_dl minus Q2_LAST (8 last-charge Q2) + T | RidgeCV | additive |
| V03 | F_dl minus Q2_H (7 history-median Q2) + T | RidgeCV | additive |
| V04 | F_dl minus the 3 `_rel` columns + T | RidgeCV | additive |
| V05 | F_dl minus {span, span_h} + T | RidgeCV | additive |
| V06 | F_dl minus {dlogR30_h, invT} + T | RidgeCV | additive |
| V07 | F_dl + x_thr | RidgeCV | additive |
| V08 | F_dl + x_hours | RidgeCV | additive |
| V09 | F_dl + log1p(T) | RidgeCV | additive |
| V10 | F_dl + T | Ridge(alpha = 100) | additive |
| V11 | F_dl + T | Ridge(alpha = 1000) | additive |
| V12 | F_dl + T | RidgeCV | log-ratio: r = log(y / ridge_train); prediction = ridge x exp(correction) |

Residual learners per variant (all on the same r): gp = `kshift.gp_resid` (seed 0, nmax 1200); mlpA = mean of `kshift.mlp_resid`
MLPs with seeds 0-4 (= the pi4-dlc MLP); mlpB = the same MLP with seeds 5-9; gb = `kshift.gb_reg`; et = ExtraTrees (300 trees,
min_samples_leaf 5, max_features 0.5, seed 0) on prep'ed inputs; knn = 10-NN mean on prep'ed inputs. Fold statistics saved:
rq95 / rq80 = 95th / 80th percentile of |r| on the training rows; d_norm = pi12 5th-NN distance ratio (on the variant's inputs, c0
clip); rate95 = 95th percentile over consecutive training samples of max(0, -dy) / dthr (thr = cumulative throughput).

C - test-input clipping (training statistics of each column; anchor and learners see the same clipped inputs; training rows unclipped):
c0 = [min, max] (pi4-dlc); q2 = [2 %, 98 %] quantiles; q5 = [5 %, 95 %]; th = soft clip: inside [min, max] unchanged, outside
bound + s tanh((x - bound) / s), s = 0.1 (max - min).

M - committee aggregate of the residual learners (mean unless noted):
M1 = mean(gp, mlpA, gb) (pi4-dlc); M2 = mean(gp, (mlpA + mlpB) / 2, gb); M3 = median(gp, mlpA, gb); M4 = mean(gp, mlpA, gb, et);
M5 = mean(gp, mlpA, gb, et, knn); M6 = median(gp, mlpA, gb, et, knn); M7 = mean(gp, mlpA); M8 = mean(gp, gb); M9 = mean(mlpA, gb);
M10 = 0.5 gp + 0.25 mlpA + 0.25 gb; M11 = mean(gb, et).

K - correction magnitude (applied to the aggregate correction m): k0 none; k1 clip m to [-rq95, rq95]; k2 clip m to [-rq80, rq80];
k3 0.75 m.

core = ridge + K(m) (V12: ridge x exp(K(m))).

S - blend / domain shrink (pi2-com and stitch-ir = saved rows): s0 core; s1 0.5 core + 0.5 pi2-com; s2 distance shrink of the
correction toward the anchor: w = min(1, (2 / d_norm)^2), core_w = ridge + w K(m) (V12: ridge x exp(w K(m))); s3 distance shrink
toward stitch-ir: w core + (1 - w) stitch-ir, same w; s4 (core + pi2-com + stitch-ir) / 3.

P - causal per-cell post-processing (per (split, fold, cell), rows in j order, only the scored rows of that fold, as pi12 G; uses
only the cell's own current and past predictions and its throughput): p0 none; p1 causal non-increasing isotonic (= pi12 G1);
p2 causal EWMA alpha 0.5 (e_1 = p_1, e_j = 0.5 p_j + 0.5 e_{j-1}); p3 EWMA alpha 0.5 of the p1 outputs; p4 local-level Kalman
filter, Q / R = 0.1 (s_1 = p_1, P_1 = R = 1; P- = P + Q, K = P- / (P- + R), s += K (p_j - s), P = (1 - K) P-); p5 throughput rate
limit then p1: r_1 = p_1, r_j = max(p_j, r_{j-1} - rate95 x (thr_j - thr_{j-1})), then causal isotonic of r; p6 monotone with
tolerance: iso_j + clip(p_j - iso_j, -0.005, +0.005), iso = p1 output.

Grid (enumeration order = tie order):
- STAGE 1 (286): V (V00..V12) x M (M1..M11) x P (p0, p1), with C = c0, K = k0, S = s0. Order: V, then M, then P.
- STAGE 2 (1,120): cores = [best stage-1 core (V, M) other than (V00, M1), by the minimum over P of J, ties by stage-1 order;
  then (V00, M1)] x C (c0, q2, q5, th) x K (k0..k3) x S (s0..s4) x P (p0..p6). Order: core, C, K, S, P. Stage-2 configurations
  identical to a stage-1 configuration (c0, k0, s0, p0 / p1) are dropped (4), so 1,402 distinct configurations in total.
- (V00, c0, M1, k0, s0, p0) must reproduce the saved pi4-dlc (max |diff| reported; expected ~1e-13), and (V00, c0, M1, k0, s0, p1)
  reproduces G1.

## 3. DEV score and selection (one number, as pi12 §3)
- U_KIT = sqrt(r_LTO r_LRO), U_eV = r_LCO, I_KIT, I_eV = ID ratios vs the fixed best baselines;
  J = sqrt(U_KIT U_eV) x max(1, max(I_KIT, I_eV) / 1.05).
- Ranking: ascending J; ties (|dJ| <= 0.001) broken by the enumeration order of §2 (earlier = simpler).
- Candidate (a) TOP1 = rank 1. Candidate (b) E5 = mean of the final predictions of the configurations ranked 1-5 (fixed now,
  whatever their DEV J; the DEV J of E5 is reported, not used to choose).
- Reported: the full table of all 1,402 configurations (`results/pi13/dev/dev_table.csv`), the top-10, the J of pi4-dlc
  (0.787 in pi12) and G1 (0.770) recomputed here, and the J gap top-1 vs pi4-dlc / G1.
- Only TOP1 and E5 are scored on the held-out.
- Freeze: the configuration JSON of both candidates and the SHA-256 of pi13.py, pi13_eval.py, pi13_check.py are written to §6 and
  to `results/pi13/frozen.json` (copy `research_notes/paper1/pi13_frozen.json`) BEFORE the held-out kernel is pushed. One dry run
  with SYNTHETIC WMG labels, then the held-out kernel runs ONCE (both candidates, one kernel). A crash from a pure code error may be
  fixed (logged) without changing the configurations.

## 4. Held-out gate (identical to pi12 §4; applied as written to EACH candidate)
- Per dataset, best baseline per split = BASE estimator (current, hist, stitch, stitch-ir, kscalar) with the smallest geometric mean
  per-condition RMSE in that split.
- R = geometric mean over the 17 LCO conditions (10 Farasis + 7 WMG) of (candidate / that dataset's LCO best baseline). CI: 10,000
  bootstrap resamples, `numpy.random.default_rng(0)`, stratified by dataset (Farasis then WMG per draw), percentile 2.5 / 97.5.
- GATE: (i) R <= 0.85 AND CI upper < 1; (ii) LCO pooled RMSE <= LCO best baseline in BOTH datasets; (iii) ID ratio <= 1.05 in
  BOTH datasets. PASS only if (i)-(iii) all hold.
- IMPROVEMENT CLAIM for a candidate: PASS AND R < 0.911 (G1) AND R < 0.919 (pi4-dlc). Two candidates are tested; no multiplicity
  correction is applied, and the report states that two pre-declared candidates were scored.
- Also reported: per-dataset LCO ratios and sign counts, pooled RMSE, ID ratios, pi4-dlc / pi2-com reference rows, and G1
  recomputed (V00 c0 M1 k0 s0 p1 from the held-out kernel) for the reproduction check.

## 5. Reference values
pi4-dlc, pi2-com (pi12 §5) and G1 (pi12 §7): see §0. Not recomputed before the bake-off.

## 6. Log (append only)
- 2026-11-14 22:21 +07: §0-§5 fixed. Nothing computed.
- 2026-11-14 22:23 +07: `pcdvn/pi13.py` written. Local smoke with SYNTHETIC labels only (`--synthetic`: KIT 30 cells / eVTOL smoke
  set, 1 fold each; nothing scored). Check on synthetic labels: V00 / c0 ridge + mean(gp, mlpA, gb) equals
  `pi3.fit_predict(.., 'com', True)` exactly (max |diff| 0.0). pi13.py sha256 032faee180c7cc588af8056ffa2e4ceb3dc5a72849bc1854a01693c087a9eef7.
- 2026-11-14 22:27 +07: code dataset updated; DEV kernels pinn4soh-pi13-deva (V00, V01, V02), -devb (V03, V04, V05), -devc (V06,
  V07, V08), -devd (V09, V10), -deve (V11, V12) pushed; tasks kit (12 folds) + evtol (18 folds); Farasis / WMG not attached.
- 2026-11-14 22:35 +07: `pcdvn/pi13_eval.py` and `pcdvn/pi13_check.py` written. Pipeline tests with FAKE components (random) and
  SYNTHETIC labels only (`pi13_eval.py fake` + `--synthetic`; no real ratio computed or printed): 1,402 configurations enumerated
  (286 + 1,116; 4 stage-2 duplicates dropped); the fast ratio code equals `pi12_eval.ds_table` (max |diff| 5e-15 on synthetic
  labels); the vectorised causal isotonic equals `pi12.causal_iso` (max |diff| 3e-15); the independent combinators of
  `pi13_check.py` (explicit PAVA) equal `pi13_eval.predict` on 1,496 configurations covering every level (max |diff| 2e-15); the
  held-out path (frozen file -> candidates -> pi12 gate -> check) runs end to end on synthetic labels.
- 2026-11-14 23:27 +07 DEV RESULT AND FREEZE (before any held-out fit). All five DEV kernels COMPLETE (deva 47.2 min, devb 49.6,
  devc 58.3, devd 43.3, deve 41.2; all printed pi13.py sha256 032faee1... and pi12.py 1953494c..., eVTOL labels REAL; 4,038 rows
  each). Single evaluation `pcdvn/pi13_eval.py dev` (results/pi13/dev/eval.log, dev_table.csv with all 1,402 configurations,
  dev_refs.csv, selection.json). Reproduction: V00 / c0 / M1 / p0 = saved pi4-dlc (max |diff| 1.1e-16 KIT, 2.2e-16 eVTOL); the fast
  causal isotonic = pi12.causal_iso (max |diff| 3.2e-15); recomputed J pi4-dlc 0.7867, G1 0.7697 (= pi12).
  Stage-2 cores (rule of §2): (V04, M10) [best stage-1 core, J 0.6647] and (V00, M1).
  Top-10 by J (KIT ID / LTO / LRO, eVTOL ID / LCO; J):
  1 V04|c0|M10|k0|s3|p1 0.651 / 0.701 / 0.507, 1.077 / 0.696, J 0.6608 | 2 V04|q2|M10|k0|s3|p1 0.706 / 0.715 / 0.515, 1.045 / 0.726,
  J 0.6636 | 3 V04|c0|M10|k0|s0|p1 0.657 / 0.713 / 0.441, 1.122 / 0.689, J 0.6647 | 4 V04|c0|M10|k0|s3|p0 J 0.6649 |
  5 V04|c0|M10|k0|s3|p6 J 0.6646 | 6 V04|q2|M10|k0|s3|p0 J 0.6672 | 7 V04|q2|M10|k0|s3|p6 J 0.6666 | 8 V04|th|M10|k0|s3|p1 J 0.6664 |
  9 V04|c0|M10|k0|s0|p6 J 0.6680 | 10 V04|th|M10|k0|s3|p0 J 0.6692 (ranks follow the greedy tie rule of §3, |dJ| <= 0.001 ->
  earlier enumeration). E5 (mean of ranks 1-5) DEV: 0.626 / 0.695 / 0.496, 1.071 / 0.694, J 0.6509.
  Axis minima: V04 (no `_rel` columns) 0.665 best variant in stage 1, V10 0.688, V09 0.700, V02 0.737, V00 0.762; M10 / M8 best
  committees; C c0 ~ q2 ~ th < q5; K k0 best (caps / shrink worse); S s3 ~ s0 best, pi2-com blends (s1 0.897, s4 0.837) worse;
  P p1 ~ p6 ~ p0, EWMA / Kalman (p2-p4) very poor (J 2.5-6.2, lag over sparse check-ups). 126 configurations beat pi4-dlc's J and
  101 beat G1's on DEV.
  Winner's-curse note: DEV J gap TOP1 - pi4-dlc = -0.126, TOP1 - G1 = -0.109; the gap is optimistic (best of 1,402).
  FROZEN: research_notes/paper1/pi13_frozen.json (copy results/pi13/frozen.json) sha256
  6efeb4a78acdcb3563a7914f853fa2680bdeeefba9770433422a527565dd337c. TOP1 = V04|c0|M10|k0|s3|p1 (F_dl without the 3 `_rel`
  columns + T, RidgeCV anchor, correction 0.5 gp + 0.25 mlpA + 0.25 gb, min/max clip, distance shrink toward stitch-ir
  w = min(1, (2 / d_norm)^2), causal isotonic). E5 = mean of the five configurations above (variant V04 only). Code sha256:
  pi13.py 032faee180c7cc588af8056ffa2e4ceb3dc5a72849bc1854a01693c087a9eef7, pi13_eval.py
  0f348cc342724008c4320aa677faadbac54aa0fcb5945ff153b4836f1ac49d88, pi13_check.py
  d6ea3a56216d5fdb8addd4affaaa6e915bf42ce945ad5724d703bc00c9ca45d7.
  Plan: code dataset update (frozen JSON), one dry run pinn4soh-pi13-dry (WMG SYNTHETIC labels, extraction without --labels), then
  ONE held-out kernel pinn4soh-pi13-ho (WMG --labels + Farasis farkit; variants V00 + V04), evaluated once.
- 2026-11-14 23:38 +07: dry run pinn4soh-pi13-dry COMPLETE (WMG SYNTHETIC labels only; printed pi13.py 032faee1..., frozen config
  6efeb4a7...; 18 cells, 133 samples, 12 folds, variants V00 + V04; nothing scored). Held-out kernel pinn4soh-pi13-ho pushed ONCE
  now (WMG extraction --labels + Farasis farkit; `pi13.py heldout --frozen research_notes/paper1/pi13_frozen.json`).
- 2026-11-14 23:48 +07: held-out kernel pinn4soh-pi13-ho COMPLETE (pushed once; 3.5 min; WMG labels REAL, 18 cells, 133 samples,
  12 folds; Farasis REAL, 16 cells, 293 samples, 15 folds; printed pi13.py 032faee1..., pi12.py 1953494c..., frozen config
  6efeb4a7...). Evaluated ONCE with `pi13_eval.py heldout` (results/pi13/heldout_eval.log, eval_gate.json, heldout_pred.csv);
  independent recompute `pi13_check.py` (results/pi13/check.log, verdict.json, ratios.csv, pooled_rmse.csv). No code or setting
  changed after the freeze. Procedural note: in the shell line that ran eval and check together, a stray `echo =====` (zsh `=`
  expansion) aborted the line after the evaluation had finished; the check was then run by itself on the same files (no rerun of
  the evaluation, no change).

## 7. Result (held-out Farasis + WMG pooled, single run; POST HOC on already-used labels, at least the fourth look)
Reproduction: V00 / c0 / M1 / p0 refit = saved pi4-dlc (max |diff| 3.3e-16 both datasets); G1 recomputed = pi12 G1 (R 0.9111);
held-out rows match the saved rows (y max |diff| 0). `pi13_check.py` (independent combinators with explicit PAVA, own gate code)
reproduces the candidates' predictions (max |diff| <= 1.8e-15) and AGREES with `pi13_eval.py` to all printed digits.
| estimator | R (17 LCO cond.) | 95 % CI (stratified, 10,000, seed 0) | better | Farasis LCO / WMG LCO | pooled LCO vs best (F / W) | ID ratio (F / W) | gate |
|---|---|---|---|---|---|---|---|
| **TOP1** V04\|c0\|M10\|k0\|s3\|p1 | **0.822** | [0.679, 0.994] | 10/17 | 0.914 (5/10) / 0.706 (5/7) | 2.455 vs 2.760 / 2.034 vs 2.966 (PASS) | 0.867 / 0.901 (PASS) | **PASS** |
| **E5** (mean of ranks 1-5) | **0.808** | [0.668, 0.985] | 12/17 | 0.887 (7/10) / 0.706 (5/7) | 2.343 vs 2.760 / 2.034 vs 2.966 (PASS) | 0.854 / 0.931 (PASS) | **PASS** |
| G1 (pi12, reference) | 0.911 | [0.698, 1.251] | 12/17 | 0.922 / 0.895 | 2.470 / 2.750 (PASS) | 0.945 / 1.067 | FAIL |
| pi4-dlc (reference) | 0.919 | [0.712, 1.242] | 11/17 | 0.934 / 0.898 | 2.512 / 2.751 (PASS) | 0.953 / 1.145 | FAIL |
| pi2-com (reference) | 0.851 | [0.623, 1.198] | 9/17 | 0.795 / 0.939 | 2.693 / 2.741 (PASS) | 0.943 / 1.020 | FAIL |
Pooled ID RMSE: TOP1 Farasis 2.033 vs 2.277 (stitch-ir), WMG 1.143 vs 1.326 (stitch); E5 1.951 / 1.181. Best baselines: Farasis LCO
hist / ID stitch-ir, WMG LCO stitch-ir / ID stitch.
**VERDICT: both pre-declared candidates PASS all three gate criteria, and both satisfy the improvement rule of §4 (R < 0.911 and
< 0.919).** Caveats that must accompany any use of this result: (1) POST HOC on labels already used at least three times before;
(2) the candidates are the best of 1,402 DEV configurations (DEV J 0.661 / 0.651 vs pi4-dlc 0.787), so some optimism is expected,
although the held-out step itself was a single pre-frozen run; (3) two candidates were scored without multiplicity correction;
(4) the TOP1 pass is marginal on the CI criterion (upper bound 0.994; E5 0.985), and the pooled gain is driven mainly by WMG LCO
(0.706 vs 0.898 for pi4-dlc) with Farasis LCO changing modestly (0.914 / 0.887 vs 0.934); (5) both candidates are the same
fitted variant (V04: pi4-dlc without the three `_rel` early-life ratio features, GP-weighted committee, distance shrink toward
stitch-ir, causal isotonic), so the two passes are not independent evidence. A clean confirmation would need a dataset not used
in this series.
