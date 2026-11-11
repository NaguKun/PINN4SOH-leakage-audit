# Pre-registration: does the leak result hold with the original per-dataset hyperparameters and fixed seeds?

Fixed 2026-11-10, before any run with the original hyperparameters (only a 2-epoch smoke test of the command line is allowed before this file is final).

## Question
Paper 1 (paper/main_v2.tex, Section 4 and Limitations (ii)) trained the original PINN with one shared configuration
(batch 256, alpha 0.7, beta 0.2, early stop 20, lr_F 1e-3) on all datasets, with unfixed seeds. A reviewer will ask whether the
reported leak (P0 = original whole-life per-battery normalization versus the leak-free P1 / P2) is an artefact of that choice.
This experiment repeats the PINN part of Table "protocol" with the per-dataset hyperparameters of the original scripts and fixed seeds.

## Design
- Model: the original PINN (black-box F), `run_benchmark.py --models mlp` (main_graybox.py --F_type mlp), same code, data, splits,
  P0 / P1 / P2 switches and 3-sigma outlier filter as the published runs. Only the hyperparameters and the seeds differ.
- Groups (11): XJTU 2C, 3C, R2.5, R3, RW, satellite; TJU-0, -1, -2; HUST; MIT.
- Protocols: P0 (cycle per_battery, features per_battery), P1 (cycle global, features per_battery), P2 (cycle global, features train).
- Seeds: 10 fixed seeds, 0..9 (`--seed_offset 0 --experiments 10`, run sequentially within one job per group and protocol; seed e is set for python, numpy and torch before data loading and model creation). The same seeds are used in all three protocols.
- Hyperparameters (flag `--orig_hp` of run_benchmark.py, table ORIG_HP; defaults of run_benchmark.py unchanged). Source: the argparse defaults of the
  original scripts main_XJTU.py, main_TJU.py, main_HUST.py, main_MIT.py of github.com/wang-fujin/PINN4SOH (unchanged in this clone since the upstream commits):

  | dataset | batch size | early stop | lr_F | alpha | beta |
  |---|---|---|---|---|---|
  | XJTU (all 6 batches) | 256 | 20 | 1e-3 | 0.7 | 0.2 |
  | TJU (all 3 batches) | 512 | 20 | 1e-3 | 1 | 0.05 |
  | HUST | 512 | 20 | 5e-4 | 0.5 | 0.2 |
  | MIT | 512 | 10 | 1e-3 | 1 | 0.02 |

  Common to all four scripts and to our harness: 200 epochs, warmup 30 epochs at lr 2e-3, base lr 1e-2, final lr 2e-4, F = 3 layers x 60 units,
  min-max normalization. The scripts' `u_layers_num` / `u_hidden_dim` (MIT) are not used by Model.py. XJTU's original values equal our shared
  configuration, so the XJTU rows differ from the published tables of Paper 1 only by seeds.
- Mean test RMSE over the 10 seeds per (group, protocol) = last [Test] line (best-validation model), as in the published runs.
- The cycle-index-only gradient-boosting probe does not depend on the PINN hyperparameters; its P0 `t only` RMSE is taken unchanged from
  results/benchmark/leakage_probe.csv (random_state 0, deterministic) and compared with the new PINN P0.

## Reference values (Paper 1, shared hyperparameters, unfixed seeds; mean RMSE x 1e3, from results/benchmark/all_runs.csv, model mlp)
P1/P0 and P2/P0 per group: XJTU-2C 1.022 / 1.143; 3C 1.088 / 0.881; R2.5 1.031 / 1.096; R3 0.959 / 1.307; RW 1.134 / 0.986; satellite 1.020 / 1.127;
TJU-0 0.892 / 0.505; TJU-1 0.609 / 0.524; TJU-2 1.178 / 1.569; HUST 2.002 / 2.018; MIT 1.0003 / 0.377. (The paper reports the P2/P0 range 0.38 to 2.02.)
Probe (t only, P0) beats the published PINN P0 in 6 of 11 groups (XJTU-2C, -R2.5, -R3, -RW, -satellite, TJU-2).

## Claim to check ("the leak result holds")
All of the following, evaluated on the 11 groups, with no tuning, no re-run, and no change of the rule after seeing results:

- H1 (primary, direction of the leak-free correction): the sign of log(P1/P0) of the new runs agrees with the sign of the reference P1/P0 above in at least 9 of 11 groups.
- H2 (primary, cycle-index probe): the t-only probe under P0 has RMSE <= the new PINN P0 mean RMSE in at least 5 of 11 groups.
- VERDICT: HOLDS if H1 and H2 both pass; PARTIAL if exactly one passes; DOES NOT HOLD if neither passes.

Secondary (reported, not part of the verdict):
- S1: sign agreement of log(P2/P0) with the reference, count of 11 (same threshold 9 would be the natural reading).
- S2: groups with a large reference effect (P2/P0 outside 0.67 to 1.5: HUST, MIT, TJU-0, TJU-1, TJU-2): sign must agree in all 5 and the new ratio must lie within a factor 1.5 of the reference ratio.
- S3: range of the new P2/P0 across groups against 0.38 to 2.02, and Spearman rank correlation of log(P2/P0) (new vs reference) over the 11 groups.
- S4: Mann-Whitney U (two-sided, 10 vs 10 seeds), Holm over the 11 groups, P1 vs P0 and P2 vs P0, number of significant groups (reference: 7 of 11 for P2 vs P0).
- S5: sensitivity of H1 to MIT: the reference P1/P0 of MIT (1.0003) is a practical tie whose sign is a coin flip; H1 is therefore also reported over the 10 other groups (9 of 11 is the threshold in the verdict; 8 of 10 would be the equivalent in the sensitivity check).
- S6: new P0 versus published P0 per group (effect of the hyperparameters and seeds on the baseline itself); probe-versus-PINN gap in each group.
- S7: probe P0 within 7% of the PINN counts as a "near match" and is listed separately (HUST in the paper).

## Execution
Kaggle CPU kernels (`bash kaggle/push.sh kernel pinn4soh-p0orig-<part> "[... --orig_hp --protocols P0 P1 P2 --models mlp ...]"`),
split by dataset; outputs downloaded to rawdata/kaggle_out/pinn4soh-p0orig-*, merged and analysed by `results analysis/p0_orighp.py` into results/p0_orighp.
The torch device is CPU, as in the published runs. No run is repeated or dropped; failed jobs are reported.
