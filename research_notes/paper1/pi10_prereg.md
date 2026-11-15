# Pre-registration: pi10, label-free covariate-shift correction of the pi4-dlc committee (Stage PI10)

Fixed 2026-11-13 17:46 +07 (10:46 UTC), BEFORE any evaluation of this stage (no pi10 prediction exists; no pi10 fit has
been run or scored; only code is written after this file is saved, plus tiny local smoke runs that are never scored).
Session: start 2026-11-13 17:41 +07, no Kaggle push after 19:41 +07, hard stop 20:41 +07.
Code: `pcdvn/pi10.py` (`run` = fits on Kaggle, `eval` = offline evaluation and winner rule), `pcdvn/pi10_check.py`
(independent recompute, numpy / pandas only). Frozen imports (hashes asserted at run time, as `pool.py`): pi3.py,
kshift.py, kit_stitch.py, kshift_eval.py, pi2_confirm.py. `shrink.py` / `pool.py` are imported (loaders, fold specs, feature
builder, evaluation table) and not edited. Results `results/pi10/`. Kaggle slugs `pinn4soh-pi10-*`.

## 0. Question and honest disclosure
- Evidence so far (resid_analysis, pool, pool2, pi8 section 11): the learned correction of pi4-dlc (ridge + GP / MLP / GB
  committee on F_dl + throughput + hours, hard clip) is protocol specific (cross-dataset R2 of the residual <= 0.06), pooling
  datasets and removing protocol features did not help, an ageing law did not transfer, leave-one-dataset-out (LODO) ratios 2-5.
  Not yet tried: classical UNSUPERVISED DOMAIN ADAPTATION that uses the unlabeled INPUTS of the target (Lu et al. 2023 label-free
  adaptation for SOH; Rocha Azevedo 2023 normalisation update). An earlier stage (kshift) already contained one per-domain
  standardisation arm ("coral-gb", "coralf-ridge") on a different feature set and information regime; the present stage is the
  full, controlled version on the F_dl committee.
- TRANSDUCTIVE: every arm uses the unlabeled test-fold INPUTS (features of the rows of the held-out cells / condition(s) /
  dataset, computed exactly as for pi4-dlc). Test labels never enter any statistic, weight, classifier or fit. Disclosed as a
  limitation: a deployed model would need a batch of unlabeled target charges before prediction.
- All three datasets' labels were seen by earlier stages. This stage is a CONSISTENCY CHECK, not a clean confirmation. The only
  tuning is on the KIT dev half (`research_notes/paper1/kit_shift_split.csv`), section 4. Frozen arms run ONCE on all splits.

## 1. Data, folds, features, learner (all reused, unchanged)
- Within-dataset splits: KIT confirm (ID 5 folds, LTO 4, LRO 3), eVTOL (ID 5, LCO 13), Farasis groups 1,4,5,7,20,21,25,33,36,37
  (ID 5, LCO 10): 45 folds, identical to the published shrink / pi4-dlc / pool runs. Loaders, folds, label definitions, reference
  OCV: `pool.feats(ds, train_cells, test+train cells)` (= `pi3.physics` with the reference built from the fold's training cells,
  as pi4-dlc).
- Committee: `pi3.fit_predict(learner 'com', clip True)` (RidgeCV + mean of GP / 5-seed MLP / GB residual learners, test inputs
  clipped to the training range), hyper-parameters frozen. Inputs X = shrink.XCOLS = F_dl (22) + throughput + hours (24 columns).
  Every adaptation below transforms the 24 columns (or the training rows) BEFORE this unchanged learner; labels y are never
  transformed.
- Target T of a fold = the rows (features only) of the fold's test cells = the saved test rows of the fold.
- KEY TEST (LODO): for target dataset X in {KIT, eVTOL, Farasis}, training = all cells of the other two datasets, target T = all
  rows of X (features only, reference OCV built from the two training datasets' cells, as `pool.run_lodo`); evaluated on the saved
  test rows of every split of X (attached by (cell, j) as `pool_eval.py`).

## 2. Arms (4; none added later)
Let A = training feature matrix (rows of training cells; for LODO the pooled rows of both training datasets), B = target matrix.
`prep` = `kshift.prep` (training-statistics median imputation + standardisation).
- **D** = pi4-dlc as published (saved `ridge+com` / `pi4-dlc` column of results/shrink; not an arm for the winner rule). Also REFIT
  once in the same pipeline as `D0` (no adaptation) as a reproduction check of the whole fit path (training matrices, committee):
  D0 must equal the published column (max |diff| reported); for LODO `lodo0` must equal the saved `lodo` of results/pool/lodo.
- **W1 importance weighting.** Classifier: L2-regularised logistic regression (`class_weight='balanced'`, `max_iter` 2000) on
  `prep(A, B)` features, label 0 = training row, 1 = target row; density ratio r(x) = p(1|x) / p(0|x). r clipped to [1/c, c];
  per-cell weighting: w_i = clip(r_i) / n_cell(i) (a cell's total weight = the mean ratio of its rows, so a long cell does not
  dominate), renormalised to sum = N_train. The weighted training set is realised by SYSTEMATIC RESAMPLING of the rows (size
  N_train, one uniform offset from `default_rng(0)`; no sample_weight needed, same learner and hyper-parameters for ridge, GP, MLP,
  GB). Diagnostics logged per fold: effective sample size / N, classifier in-sample AUC (inputs only).
  Dev knobs (section 4): classifier (linear | RBF random Fourier features, 200 components, gamma = 1/24, seed 0), C, clip c.
- **C1 CORAL feature alignment.** In the `prep` space (columns with finite training median and std > 0; other columns unchanged;
  NaNs imputed by the training median only for the computation and restored afterwards): training features recoloured to the
  target, Z' = Z W + m_T, W = (C_A + eps I)^(-1/2) (C_B + eps I)^(1/2), m_T = target mean in that space, C = covariance, then mapped
  back to the original units; the target is untouched; the unchanged committee is fitted on A' and applied to B. Dev knob: eps.
- **N1 per-condition standardisation.** Every column of every training condition (rows of the training cells with the same
  condition label; LODO: dataset + condition) is centred and scaled with that condition's own mean / sd; every target condition
  (rows of the test cells with the same label; the test condition's rows only) with its own. Condition label = KIT `cond_id`;
  eVTOL / Farasis condition label of the published scoring (`cond`). sd floor = f x (sd over all rows of the same side: training
  or target; f dev knob); a condition with < 8 finite values in a column uses the all-rows mean / sd of that side for that column.
  Dev knob: f in {0.1, 0.3} or centring only (no scaling).
- D (reference), and `lodo0` / the saved pool-com LODO (results/pool/lodo; unseen ratios 2.21 / 3.17 / 2.10) for the LODO comparison.

## 3. Dev (KIT dev half only), freeze rule
Knob grid (<= 4 configs per arm, fixed now): W1a = linear, C 0.1, c 10; W1b = linear, C 0.01, c 10; W1c = linear, C 0.1, c 3;
W1d = RBF-RFF, C 0.1, c 10. C1a eps 1.0; C1b eps 0.3; C1c eps 0.1. N1a f 0.1; N1b f 0.3; N1c centring only.
All fitted on the KIT dev folds (ID 5, LTO 4, LRO 3 of `kshift.fold_specs('dev')`, 12 folds, 71-69 training cells). Baselines and the
published D come from `results/shrink/dev/predictions.csv`; best dev baselines fixed (ID hist, LTO stitch-ir, LRO stitch-ir).
Freeze rule per arm (one): among the configs with dev ID ratio <= 1.05 pick the lowest dev score sqrt(LTO ratio x LRO ratio);
if none has ID <= 1.05 pick the lowest dev ID ratio; ties (score within 0.01) go to the config listed first. The frozen config
per arm is written to section 6 (with the code sha256) BEFORE any confirm / eVTOL / Farasis / LODO fit is started. Dev features of
test rows are checked against `rawdata/kaggle_out/shr_dev_*/outer.csv`.

## 4. Evaluation (frozen arms, each ONCE; gates and bootstrap unchanged from KSH / POOL)
- Per-sample prediction -> per-cell RMSE (SOH x 100) -> per-condition mean -> geometric-mean ratio vs the best baseline of the
  split (KIT fixed from dev: ID hist, LTO stitch-ir, LRO stitch-ir; eVTOL, Farasis: the BASE estimator with the smallest geometric
  mean per split), 95 % CI by 10,000-resample condition bootstrap (seed 0), pooled RMSE (`shrink.table`).
- U_d (unseen ratio) = KIT sqrt(LTO x LRO), eVTOL LCO, Farasis LCO. I_d = ID ratio. Score = geometric mean over the three datasets
  of U_d.
- WINNER RULE (one, among W1, C1, N1 only): eligible = every dataset's ID ratio <= 1.05; winner = the eligible arm with the lowest
  score; if none is eligible the lowest-score arm is reported with the flag "no arm eligible" (level 2). D and D0 are scored but
  are not eligible.
- GATES of the winner, per dataset (unchanged): unseen ratio <= 0.85 with CI upper < 1 (KIT: LTO and LRO each); ID <= 1.05; pooled
  RMSE <= the best baseline's in every split. Overall PASS only if all three pass. Gates are also printed for the other arms.
- KEY TEST (LODO): every arm's LODO predictions scored with the same table (ID-style = ID rows vs the ID best baseline, unseen =
  LTO / LRO / LCO rows); reported next to pool-com LODO (saved) and per-dataset pi4-dlc (D). Descriptive success criteria (declared
  now): (i) an arm's LODO unseen ratio beats pool-com LODO (geometric-mean improvement factor reported); (ii) LODO unseen ratio <= 1
  (beats the in-dataset best baseline with no target label at all) for at least one dataset. No gate beyond these, level 2.
- Reproduction check: baselines and D must equal the published saved values (max |diff| ~ 0); D0 vs published and lodo0 vs saved
  lodo are reported.
- Independent check: `pi10_check.py` recomputes geometric-mean ratios, CIs and pooled ratios of the winner and all arms from the
  merged prediction files with numpy / pandas only.
- Reported also: per-stratum ratios (shrink.table strata), per-fold seconds, W1 effective sample size and domain-classifier AUC, the
  share of target rows clipped per arm.

## 5. Expected failure modes (written now)
- The shift is conditional (the residual itself is protocol specific, resid_analysis A), not only covariate shift: matching input
  marginals cannot repair a wrong conditional; ERM-like behaviour is expected (Gulrajani and Lopez-Paz 2021).
- W1: in the ID split the density ratio is about 1 (weights uninformative, cell-equalisation only); under LTO / LRO / LCO and LODO the
  classifier separates domains almost perfectly, the weights degenerate (low ESS) and clipping makes them uniform-ish.
- C1: with 12-300 target rows in 24 dimensions the target covariance is poorly estimated (eps regularises); recolouring may remove
  the very ageing variance the ridge uses.
- N1: within-condition standardisation removes the condition level (temperature, rate) and assumes every condition is observed over
  a comparable SOH range; a held-out condition with only part of its life in the test rows biases the standardisation.
- LODO: label definitions (capacity scale, discharge-test capacity) and protocols differ; alignment of inputs cannot fix label shift.

## 6. Log (append only)
- 2026-11-13 17:46 +07: this file fixed. Nothing run or scored.
- 2026-11-13 17:53 +07: code written and smoke-tested locally (no scoring; KIT 40-cell dev smoke, LODO smoke on 40 KIT cells + real eVTOL / Farasis, evaluation pipeline on fake predictions built from saved pi4-dlc). Code dataset updated; dev kernels pushed 17:53: pinn4soh-pi10-devW (W1a-d), -devC (C1a-c), -devN (N1a-c), KIT dev folds (12), `pcdvn/pi10.py` fits, `pcdvn/pi10_eval.py` evaluates (the code was split into pi10.py = fits and pi10_eval.py = offline evaluation before the first push; pi10.py is not edited after this point). Freeze rule and grids exactly as section 3.
- 2026-11-13 17:53 +07: pi10.py sha256 prefix 59a784c2a9081867. Reference kernel pinn4soh-pi10-finD (D0 refit on KIT confirm / eVTOL / Farasis folds + LODO `lodo0`, no adaptation, independent of dev) pushed 17:53.
- 2026-11-13 20:47 +07 (after the 20:41 hard stop; the session was interrupted by a network error / wait time): state. Kernels pinn4soh-pi10-devW / -devC / -devN / -finD all COMPLETE on Kaggle; devC / devN outputs downloaded to rawdata/kaggle_out/pi10_dev{C,N}, devW / finD not yet downloaded. NOTHING has been evaluated: no dev table, no freeze, no frozen-arm (W1 / C1 / N1) confirm / eVTOL / Farasis / LODO run, no label scored. The no-new-push deadline (19:41) has passed, so the frozen W1 / C1 / N1 runs were not launched. Stage INCOMPLETE; no verdict.
- EXTENSION (disclosed): after a network outage that consumed the budget, the coordinator extended the session at 20:49 +07: new hard stop 23:19 +07 (now + 2.5 h), no new Kaggle push after 22:19 +07 (now + 1.5 h). Nothing had been evaluated or frozen before the extension (see the 20:47 entry). Rules otherwise unchanged.
- 2026-11-13 20:50 +07 DEV RESULT AND FROZEN CONFIGURATION (written BEFORE any confirm / eVTOL / Farasis / LODO fit of W1 / C1 / N1; only D0 (finD) exists for those sets and is not scored yet). Dev kernels devW / devC / devN complete (48 / 36 / 36 fits, 12 KIT dev folds), dev test-row features equal the shr_dev outer.csv (3201 rows, max |diff| 0, NaN mismatch 0), labels identical. Dev ratios vs fixed dev baselines (ID / LTO / LRO / score = sqrt(LTO x LRO)), D = pi4-dlc 0.550 / 0.674 / 0.494 / 0.577: W1a 0.574 / 0.765 / 0.692 / 0.728; W1b 0.623 / 0.782 / 0.556 / 0.660; W1c 0.613 / 0.753 / 0.561 / 0.650; W1d 0.685 / 0.847 / 0.539 / 0.676; C1a 1.030 / 0.837 / 0.959 / 0.896; C1b 1.091 / 0.851 / 1.012 / 0.928; C1c 1.105 / 0.865 / 1.077 / 0.965; N1a 1.560 / 1.491 / 1.231 / 1.355; N1b 1.675 / 1.548 / 1.210 / 1.369; N1c 1.507 / 1.328 / 0.936 / 1.115. No dev config beats D on any split. Freeze rule (section 3) gives: W1 -> W1b (W1c has the lowest score 0.650, W1b is within 0.01 and listed first), C1 -> C1a (only eligible), N1 -> N1c (none eligible, lowest dev ID ratio). Files results/pi10/dev/{eval.log,frozen.json,dev_table.csv}. pi10.py sha256 prefix 59a784c2a9081867 (unchanged). Final kernels (each ONCE, tasks kit,evtol,far,lodo): pinn4soh-pi10-finW (W1b), -finC (C1a), -finN (N1c); finD (D0) already done.
- 2026-11-13 20:50 +07: final kernels pinn4soh-pi10-finW / -finC / -finN pushed (before the 22:19 push deadline).
- 2026-11-13 21:02 +07: finD (D0, no adaptation) reproduces the published pi4-dlc column on all 3 datasets (3198 / 840 / 586 rows) with max |diff| 0.0 and the saved pool-com LODO column (lodo0, 2133 / 420 / 293 rows) with max |diff| 0.0 (reproduction check only; no ratios computed).
- 2026-11-13 21:22 +07: finW (W1b), finC (C1a), finN (N1c) complete (each run once, 45 folds + 3 LODO); evaluation next (single run of pi10_eval.py final).
- 2026-11-13 21:21 +07 FINAL (frozen W1b / C1a / N1c plus D0, each run once; evaluated once with pi10_eval.py final, log results/pi10/eval.log; pi10_check.py agrees, max |diff| 1.8e-15, same winner). Reproduction: test-row features equal shrink dumps (max |diff| 0, NaN mismatch 0); D0 = published pi4-dlc and lodo0 = saved pool-com LODO, max |diff| 0.0; published ratios reproduced to 1.7e-15. Ratios vs best baseline (ID / unseen; CI upper in brackets), score = geomean over datasets of U_d, no arm eligible (level 2):
  W1 (W1b): KIT ID 0.753, LTO 0.783 [0.997], LRO 0.522 [0.660]; eVTOL ID 1.349, LCO 0.901 [1.262]; Farasis ID 1.130, LCO 1.158 [1.733]; score 0.874.
  C1 (C1a): KIT 1.517 / 0.877 / 0.929; eVTOL 3.162 / 2.713; Farasis 1.640 / 1.780; score 1.634.
  N1 (N1c): KIT 1.896 / 1.443 / 1.092; eVTOL 2.288 / 1.709; Farasis 1.267 / 1.009; score 1.294.
  D = pi4-dlc: KIT 0.645 / 0.732 / 0.440; eVTOL 1.248 / 0.772; Farasis 0.953 / 0.934; score 0.742.
  Winner W1 (level 2), gates FAIL on eVTOL and Farasis (ID, LCO, pooled RMSE) and KIT (pooled RMSE: ID 1.056, LTO 1.322); overall FAIL. W1 / D (RMSE ratio): KIT 1.17 / 1.07 / 1.19 (ID / LTO / LRO), eVTOL 1.08 / 1.17, Farasis 1.19 / 1.24: no adaptation improves on unadapted pi4-dlc; C1 and N1 are far worse (ESS of W1 0.18-0.58 within dataset, 0.04-0.26 in LODO; domain AUC 0.67-0.97 within dataset, >= 0.998 in LODO).
  KEY TEST (LODO, unseen ratio KIT / eVTOL / Farasis; pool-com LODO 2.21 / 3.17 / 2.10): W1 1.70 / 3.55 / 2.00 (score 2.29 vs 2.45; improvement over pool-com LODO 0.77 / 1.12 / 0.95); C1 3.89 / 7.32 / 3.50; N1 4.36 / 5.13 / 4.04. No LODO unseen ratio <= 1; criterion (i) met only marginally by W1 (KIT, Farasis), (ii) not met. pi10 NO-GO: label-free covariate-shift correction (weighting, CORAL, per-condition standardisation) does not improve pi4-dlc in-dataset or across datasets; weighting is neutral-to-worse, alignment is harmful. Consistency check on already-seen labels only.
