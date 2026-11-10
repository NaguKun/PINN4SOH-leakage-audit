# Paper 1 re-analysis (review items 4, 8, 12, 13; 2026-11-10)

Regenerate tables: python -c "import runpy; runpy.run_path('paper/tables.py')['tables_v2']()"

A. Group-level stitching aggregation (paper/tables/v2_stitch_group.tex, results/v2/stitch_group.csv): geometric mean over 16 groups, wins, Holm-corrected sign tests, both memories.
- vs current and hist5: 0.43–0.77, 15–16/16 in every scenario.
- vs hist, latest memory: random 0.82, narrow 0.70, sparse 0.71, topup 0.87 (13/16, Holm p 0.13).
- vs hist, noisy: latest 0.94 [0.88, 1.00], 11/16, sign p 0.21; EMA 0.89, 13/16, Holm p 0.13.
- Contradicts the paper: under noise the gain over hist is not significant at group level; topup significance vs hist came from pooling batteries × seeds.

B. kscalar (Zheng/Lai-style scalar Kalman) baseline (paper/tables/v2_kscalar.tex): stitch / kscalar 0.54–0.77 (14–16/16); stitch-EMA 0.65–0.78 (14–16/16). kscalar never beats the 10-charge history average (hist/kscalar 0.77–0.92): a weak baseline. (The reviewer's 0.69 16/16 was kstitch, NO-GO overall.)

C. NASA v2 (pcdvn/stitch_nasa_v2.py): training-only grids per fold (+ transductive re-run), plain stitch, ΔQ/ΔOCV on the same rest pairs, matched hist/pair controls, mean predictor, per-cell values, sign/Wilcoxon. data/nasa_rw re-extracted to add rest pairs (existing arrays reported bit-identical; backup /tmp/nasa_rw_old_backup). Kaggle kernel pinn4soh-review-v2 (with D's BatteryLife part).

D. Proxy detrend (pcdvn/proxy_detrend.py, paper/tables/v2_proxy_detrend.tex), benchmark datasets; medians r(grid charge, SOH) / r(-cycle, SOH) / detrended r: HUST 0.93 / 0.97 / 0.02; MIT 0.89 / 0.87 / 0.16; TJU 1.00 / 0.99 / 0.87; XJTU 0.98 / 0.85 / 0.62. "Tracks SOH within every cell" does not hold as a specific claim for HUST and MIT (cycle index alone does as well). Detrended r depends strongly on the trend model (degree 1 vs 5).
