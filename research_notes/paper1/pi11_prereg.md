# Pre-registration PI11: second clean dataset for the frozen rest-anchored estimators (pi4-dlc primary, pi2-com secondary)

Written 2026-11-13 20:55 +07 (13:55 UTC) by the PI11 screening agent. NO label of any dataset below was read, computed or printed. Inputs only
(time, voltage, current, temperature; step / status strings). Feasibility bar = `pi4_third_prereg.md` §1 (F1-F5) with the size bar of the
task brief: >= 6 conditions each with >= 2 sample candidates AND >= 12 cells AND >= 150 sample candidates. The bar is not lowered.
Code: `rawcurves/feas2_scan.py` (standalone Kaggle kernels, internet; nothing executed on the Mac except my own synthetic-array unit check).

## 0. Verdict (final, 2026-11-13 22:20 +07)

**No candidate passes the bar. PI11 = no feasible second clean dataset in the public pool screened.**
- WMG first-life LG M50 (Mendeley rvhjw633df): F1 0.998, F2 0.999, F3 0.992, F5 18/18, 7 conditions, 18 cells, but 133 sample candidates < 150 (7-day window fixed in `pi4_third_prereg` §1; 10 d: 141, 14 d: 146, 30 d: 160, descriptive only) -> **FAIL (size bar)**, section 3b.
- BIT / Lu 2022: ageing charges are CC to 4.2 V with no CV (F2 = 0.000 on 1,365 ageing charges), see section 3c -> **FAIL F2**.
- NEXTBMS CALB 58 Ah: FAIL F1 / F2 (CC cycling, no rest after the charge). All other candidates: section 1.
The adapter / split / gate plan of section 4 is NOT activated (written for WMG, kept only as a template if the 150-candidate bar is ever relaxed by the PI; it must then be re-timestamped before any label).

## 1. Screened candidates

| # | Candidate (DOI / URL) | Cells / conditions | Rest / CV / check-up facts | Verdict |
|---|---|---|---|---|
| 1 | **NEXTBMS CALB L148N58A 58 Ah** (Zenodo 10.5281/zenodo.22301764) | 36 cyclic cells, 0/25/45 C + dynamic T, C-rate / DoD / SoC variants | SCANNED (kernel `pinn4soh-pi11-feas-nx`, 36 cells, 2e8 rows): cycling is "CC cycle" (CC to a voltage limit), a 15-min C/5 discharge is appended right after every charge, median rest after charge = 0 s, median rest before = 900 s. F1 (rests >= 240 s both sides) mean 0.065 (max 0.50, one DoD-10 % cell); F2 (CV-terminated) mean 0.052 (max 0.47: Cell_22, the only CCCV-charge cell). Monthly C/50 RPT exists. | **FAIL F1, F2** |
| 2 | **WMG LG M50 first life** (Mendeley 10.17632/rvhjw633df, CC BY 4.0; paper Data in Brief 112208, Energies 17:501) | 18 cells (cells 1-18), 25 C, 7 charge/discharge conditions: 0.5C_0.3C, 0.5C_1C, 0.7C_1C, 0.7C_0.3C, 0.5C_2C, 0.7C_1.5C, 0.7C_0.5C (cells 1-4 and 9-11 change condition mid-life) | Documented protocol: CC to 4.2 V, CV until < C/20 (0.25 A), **1 h rest, discharge to 2.5 V, 1 h rest**, repeat; 4-13 RPTs per cell (1C and C/10 charge-discharge cycles, 25 C) listed in the paper's Table 1: 156 RPT events with j >= 1 (per condition 20 / 18 / 15 / 44 / 14 / 10 / 35). Data are CSV, 1 RPT file each, LG M50 5 Ah. | **Scanned (§3b): F1 0.998, F2 0.999, F3 0.992, F5 18/18, 7 conditions, 18 cells, but only 133 candidates -> FAIL size bar** |
| 3 | BIT Lu et al. 2022 (Mendeley kw34hhw7xg; 77 18650 cells, fixed 1-3C or random charge currents, discharge 1-3C, ~120 cycles) | 77 cells; 7 fixed-rate conditions on 22 cells, 55 random-charge cells | SCANNED (kernel `pinn4soh-pi11-feas-bit2`, 145 xlsx, 1,701 charges): rests 300-1800 s both sides (F1 0.999), but ageing charges (`cycles*` files, 1,364) are CC to 4.2 V with end current = CC current (F2 0.000); only the first-20-cycle files (336 charges, 0.5C) are CC-CV (F2 0.997). Per-cycle labels, no RPT; file -> battery mapping not given. | **FAIL F2** |
| 4 | A123 LFP 18650, 20 cells (Wheeler, Sci Data 2025, doi 10.57745/OLBXKT) | 7 cases; cases 3 and 7 are CC-only (3.65 V, no CV) | CC-CV C/3 with C/10 cut-off in cases 1, 2, 4, 5, 6 only (15 cells, 5 conditions); 50 C; characterisation every 100 cycles | **FAIL size** after the label-free F2 restriction (5 < 6 conditions); LFP, one temperature |
| 5 | Virtual Vehicle Panasonic NCR18650B (Zenodo 7896429; 116 cells, 37 profiles) | many | Ageing profile = CC charge of dSoC then pulsed discharge; CV only inside the 3-weekly RTP | **FAIL F2/F1** (documentation) |
| 6 | Stroebl Samsung 50E multi-stage (Sci Data 2024; 279 cells, 71 scenarios) | many | Cycling kept within 20-80 % SOC "to avoid CV"; CC only | **FAIL F2** (documentation) |
| 7 | Samsung 50E 160 cells (Sci Data 2026-10) | 160 cells | Capacity only before / after ageing | **FAIL F5** (< 5 check-ups) |
| 8 | CALB (BatteryLife raw, Zenodo 17960956 / HF) | 29 cells, 5 temperatures | -10 C is CC only; 0/25/35/45 C multi-stage CC then CV 0.05C = 4 conditions; labels = per-cycle capacity | **FAIL size** (4 conditions) |
| 9 | Sandia SNL (Preger 2020) | 86 cells | 20-80 and 40-60 % cells are CC only; only 0-100 % cells CC-CV (taper to 0.05 A); raw time series not reachable this session (batteryarchive static CSV 404), rests unverifiable | **Not checkable / FAIL F2 for 2/3 of cells** |
| 10 | NASA PCoE (34 18650 cells) | ~8 variants | Charge / discharge records only, no logged rest samples (documented structure, not re-scanned) | **FAIL F1** |
| 11 | Degradation path indicators (Zenodo 15755725; 48 cells) | 48 | 70-cycle ageing + BOL / EOL check-ups only | **FAIL F5** |
| 12 | LG E71A pouch (Zenodo 19387650) | 5 cells | 5 cells | **FAIL size** |
| 13 | EVERLASTING / Vito-TUV (4TU 10.4121/13739296, 14377295) | ~36 18650 cells | 10-90 % SOC windows defined from fresh cells, not updated (CC window cycling) | FAIL F2 (documentation; D2.3 report unreachable) |
| 14 | SiCWell (TU Berlin; IEEE DataPort / DepositOnce 10.14279/depositonce-17597) | 60 pouch cells in series groups | driving-cycle-derived ripple profiles; access needs IEEE login | Not usable (protocol, access) |
| 15 | Small sets: AutoBASS coin cells, Heydarzadeh (8), Stanford second-life (6), Loughborough (6), Oxford 1 (8), forklift DIB (3), WMG-Qatar DIB 113403 (6), Samsung 21700 internal temp (6), Moy / second-life LFP (23, one charge) | < 12 usable cells | | **FAIL size** |
| 16 | From `pi4_third_prereg.md` §2: TBSI, Stanford dynamic (Geslin), SNU MJ1, Tongji rest-EV, Farasis (spent), Tongji (labels used) | | | as recorded there |
| 17 | Label-used (not clean): KIT, CMU eVTOL, Farasis, Tongji/TJU, XJTU, HUST, MATR, NASA RW, RWTH, BatteryLife-processed CALCE, HNEI, ISU-ILCC, MICH, SDU, Stanford, UL-PUR | | | excluded |

## 2. WMG: what was learnt from documentation only (no data values)

- Header of a data file (17 lines, metadata + variable names) was printed once: columns `Step, Status, Step Time, Prog Time, Cycle, Cycle Level,
  Procedure, Voltage, Current, AhAccu, AhPrev, WhAccu, Watt, LogTemp001`, Battery Name "LG M50", BaSyTec-style header with Start / End Time. `AhAccu`,
  `AhPrev`, `WhAccu` are capacity / energy columns and are never loaded (`usecols`).
- The Mendeley file listing (names, sizes) shows cycling files `cell N_cyc a to b ... .csv` and per-RPT files `CellNNN_RPT_<cond>_<k>cyc_25degC.csv`
  (k = ageing cycles before the RPT). Cycle numbers of the RPTs and the number of RPT events per cell were therefore seen (file names and the paper's
  Table 1, which is data documentation, not a capacity). No capacity, SoH or cycle-life value was seen.

## 3. WMG feasibility plan (to be applied to the kernel output, same bar, decided now)

- F1: share of regular (cycling-file, non-RPT) charges with rest >= 240 s before AND after >= 0.70. F2: CV-terminated (i_end <= 0.5 A = C/10 and v_end within
  0.03 V of the cell's median end voltage) >= 0.70. F3: at the 156 label-free candidates (RPT event j >= 1 with a regular charge <= 7 days before) share whose
  last regular charge has F1 and F2 and a finite R30 >= 0.70. F4: >= 6 conditions with >= 2 candidates, >= 12 cells, >= 150 candidates. F5: >= 15 cells
  (or all) with >= 3 full CC-CV charges from the discharged state in RPT files.
- Group restriction rule (label-free, inputs only, same for any dataset): conditions whose regular charges have F1 and F2 share < 0.70 are dropped as a
  whole; the remainder must meet F4. Condition of a candidate = (charge rate, discharge rate) of the cell's regular charges in the file block before the
  RPT, taken from the measured median CC current (not from file names). With 156 candidates the size bar has little slack: any dropped cell or condition
  makes WMG FAIL, and then the answer is "no clean dataset found".
- If the scan fails the bar: report PI11 as "no feasible second clean dataset in the public pool screened".

## 3b. WMG scan result (kernel `pinn4soh-pi11-feas-wmg2`, header-robust reader, all first-life CSVs parsed, 0 failures; `rawcurves/feas2_wmg_f.py`; `results/pi11_feas/wmg_feasibility.json`)

An earlier run (kernel `...-wmg`) lost ~22 files to header variants (header row at line 14 instead of 16, extra blank column); it gave 114 candidates and is superseded.
Final run: 18 cells, 5,836 regular (non-RPT, C-rate > 0.15) charges, no file left unparsed, so "with / without failing files" coincide.
- F1 (rest >= 240 s before and after, no logging gap): 0.998 (rests are 1,800-3,600 s, median 1,800 s both sides). F2 (CV-terminated, i_end <= C/10, v_end within 0.03 V of the cell's CV voltage): 0.999 (median end current 0.25 A = C/20).
- F3 (last regular charge before each candidate satisfies F1 and F2 and has finite R30): 0.992 of 133.
- F5: 18 / 18 cells have >= 3 full CC-CV charges from the discharged state in RPT files (11-31 per cell).
- F4: 18 cells, 7 conditions each with >= 2 candidates (0.5C_0.3C 16, 0.5C_1.0C 18, 0.5C_2.0C 14, 0.7C_0.3C 43, 0.7C_0.5C 19, 0.7C_1.0C 16, 0.7C_1.5C 7; condition = measured median charge / discharge rate of the last 10 regular cycles). First-life RPT events j >= 1: 165; those with a regular charge <= 7 days before: **133 (< 150)**. 32 events have no regular charge within 7 days (consecutive RPTs without cycling in between, idle gaps). Descriptive sensitivity (not adopted): window 10 d 141, 14 d 146, 30 d 160.
- Label-free group restriction (all conditions have F1 and F2 >= 0.70) removes nothing; the bar fails on candidates only. Verdict: **FAIL (size bar)**. The bar is not lowered; the section 4 plan below is therefore NOT activated.

## 3c. BIT / Lu 2022 (Mendeley kw34hhw7xg) scan result

Kernel `pinn4soh-pi11-feas-bit2` (all 145 xlsx, inputs only: time, current, voltage, temperature, cycle index; capacity / energy columns excluded by name; 4 files without any >= 900 s charge). 1,701 charges: F1 (rests >= 240 s both sides) 0.999; F2 (CV-terminated) 0.197 overall, but 0.000 for the 1,364 charges of the `cycles*` (ageing) files (median end current 4.79 A = the CC current, end at 4.2 V) and 0.997 for the 336 charges of the `first20cycle` files (0.5C CC-CV, end current 0.048 A). The regular ageing charges are therefore CC-only -> FAIL F2; 77-cell battery identity is not recoverable from file names. Verdict: FAIL.

## 4. WMG adapter notes and planned splits (template only; NOT activated, §0)

- New adapter `rawcurves/wmg_extract_kit.py` (not written): read cycling + RPT CSVs (columns as in §2, current sign checked per file), absolute time =
  header Start Time + Prog Time, files of one cell stitched in start-time order (duplicate / overlapping files excluded); output in the KIT / far_extract_kit
  format (npz per cell, cells.csv with cond_id = condition, cu.csv). Charges: `feas2_scan.segments` logic (merge gaps <= 30 s, >= 900 s); regular =
  outside RPT files; cond-2 reference charge = full CC-CV charge in an RPT file from the discharged state; C_nom = 5.0 Ah; charges / currents scaled to
  the 3.0-Ah-equivalent units as in `far_extract_kit.py`.
- Label (decided now, before any label is computed): discharged charge of the RPT **C/10 discharge** (median current 0.4-0.6 A, start within 0.15 V of the
  cell's CV voltage, end <= 2.6 V), to a common 2.6 V end; SOH = that charge / 5.0 Ah (fixed nominal capacity, not the cell's first RPT), as in the Farasis adapter. The 1C RPT discharge is not used as a label. If an RPT lacks a valid C/10 discharge it is dropped (label-free rule).
- Splits: LCO = leave-one-condition-out over the retained conditions (gated); ID = 5-fold by cell (`default_rng(0)` permutation). Condition changes inside
  cells 1-4, 9-11: each sample carries the condition of its own history window; a cell may appear in two conditions' test sets only in LCO of those conditions.
- Methods, baselines, metric and gate: copied unchanged from `pi4_third_prereg.md` §5 and §6: CONFIRMED (pi4-dlc) iff LCO geometric-mean ratio to the
  best in-run baseline <= 0.85 AND bootstrap CI (10,000, seed 0, over conditions) upper < 1 AND pooled LCO RMSE <= best baseline's pooled LCO RMSE AND ID ratio
  <= 1.05; PARTIAL-ID if the three LCO conditions hold but ID fails; NOT CONFIRMED otherwise; UNINFORMATIVE if extraction feasibility fails. Same gate
  reported for pi2-com. Run order: dry run with synthetic labels, then one label run.
- Expected failure modes: LG M50 is SiOx-graphite, 1 h rests (longer than KIT), only 18 cells and 2-4 per condition, CIs wide; a mid-life condition change
  is a confound; best baselines may already be strong.

## 5. Code needed

`rawcurves/wmg_extract_kit.py` (adapter), a WMG branch for `pcdvn/pi4_third.py feasibility` / driver (a thin copy, not an edit of the frozen files), a dry-run
and a label-run kernel. None exists.

## 6. Disclosures and log

- Seen beyond inputs: file names of Zenodo / Mendeley / Dataverse listings (cycle-number ranges of WMG RPTs, number of 100-cycle files of the A123 cells,
  i.e. cycle lifetimes of A123 cells 1a, 3a-style ranges and the WMG per-cell RPT counts); paper tables of conditions. No capacity, SoH or label column of
  any candidate was loaded; the NEXTBMS overview capacity CSV and OCPDis files were excluded from extraction by name.
- 2026-11-13 21:22 +07 (extension granted; hard stop 00:22, no push after 23:22): kernels `pinn4soh-pi11-feas-wmg2` (pushed 21:23) and `pinn4soh-pi11-feas-bit2` (21:24) run; both complete. No label computed.
- Timing violation (first round): the push retry loop continued through a network outage and pushed `pinn4soh-pi11-feas-wmg` and `pinn4soh-pi11-feas-bit` at
  20:45 +07, AFTER the 19:41 no-push cutoff (start 17:41; deadline 20:41). Only inputs are scanned; the two kernels are private and may be cancelled.
  The NEXTBMS kernel was pushed at 17:52 and completed (output in `results/pi11_feas/nx/`).
- Nothing was committed or pushed to git; no existing file was edited.

## 7. AMENDMENT A1 (written 2026-11-13 22:12 +07 (15:12 UTC), BEFORE any WMG label is computed; run authorised by the PI task brief)

- The size bar of §0 / §3b is NOT met: 133 sample candidates < 150. The test is nevertheless run, and every result is labelled **"underpowered by the pre-specified size bar"**.
- The bar (>= 6 conditions with >= 2 candidates AND >= 12 cells AND >= 150 candidates), the 7-day window, the F1-F5 definitions and the §4 / `pi4_third_prereg` §6 gate are NOT changed. No candidate-count or window relaxation (10 / 14 / 30 d) is adopted; the 7-day window is used for the samples.
- §4 is activated as written (adapter, label = RPT C/10 discharge capacity / 5.0 Ah, splits LCO over the 7 conditions + ID 5-fold by cell, frozen methods: PRIMARY pi4-dlc, SECONDARY pi2-com, baselines current / hist / stitch / stitch-ir / kscalar, thr and carry reported only; best baseline per split = lowest geometric mean in this run). The §4 "re-timestamp" requirement is satisfied by this entry.
- Verdict wording per `pi4_third_prereg` §6: CONFIRMED / PARTIAL-ID / NOT CONFIRMED (UNINFORMATIVE if the KIT-format feasibility check fails), always with the flag "underpowered by the pre-specified size bar" (133 < 150).
- Run order: dry run with SYNTHETIC labels (kernel `pinn4soh-pi11-dry`) -> label run ONCE (kernel `pinn4soh-pi11-run`, same code, frozen code hash logged first). A crash may be fixed (code only, no setting changed) and logged in §9.
- Unit convention: charges / currents scaled to the 3.0-Ah-equivalent convention as in `far_extract_kit.py`, C_nom = 5.0 Ah (M50, protocol 1C = 5.0 A; verified from inputs, see log §9).

## 8. Disclosures (cumulative, amendment A1 onward)

- No WMG capacity / SoH / cycle-life value has been computed or printed before the label run. Inputs only (times, voltages, currents, temperatures, segment structure) were printed in the diagnostics below; the RPT C/10 discharge capacity is computed only in the label run (`--labels`); the dry run writes a SYNTHETIC placeholder (`synthetic = 1`) and no test discharge curve.
- Unit check (inputs only): the RPT 1C charges from the discharged state of the scanned tables have a median CC current of 4.9998-4.9999 A (cell 1 and cell 5, 10 charges each) and the 1C discharges -4.9999 A, i.e. the protocol 1C = 5.0 A = C_nom; the adapter asserts |median RPT 1C charge current - 5.0 A| < 0.1 A per cell (value printed as `i_1c_rpt` in the extraction log). C/10 RPT discharge = 0.4999 A. Scale factor to the 3.0-Ah-equivalent convention = 0.6.
- Structure seen on the scan tables (inputs only, 177 of 178 RPT files): exactly one C/10 discharge from the full state (0.5 A, >= 1800 s, ends <= 2.6 V) per RPT file and the first full CC-CV charge from the discharged state after it is the C/10 charge (0.5 A); one RPT file (cell 18, 0 cycles, name ending `...degCPP.csv`) has none and is dropped by the label-free rule. RPT files `..._CT.csv` (cell 1: 475 and 505 cycles; 6,000 rows) contain no valid C/10 discharge and are dropped likewise.

## 9. Log (append only; times +07)

- 2026-11-13 22:09 start. 22:12 amendment A1 (§7) written; no label computed at that time or since.
- 22:18-22:23 first code state: `rawcurves/wmg_extract_kit.py`, `pcdvn/pi11_third.py` (thin copy of `pi4_third.py`; per-sample conditions; LCO with strict holdout: a cell that has any sample of the held-out condition is never in the training set of that fold, only samples of the held-out condition are scored; size gate = >= 6 conditions with >= 2 candidates AND >= 12 cells hard, candidate count < 150 -> flag `underpowered_by_prespecified_size_bar`; label-free drop of conditions with F1 and F2 share < 0.70 at the candidates or < 2 candidates, removes nothing in the scan), `rawcurves/wmg_synth_test.py` (synthetic WMG-format CSV simulator, no external data). Local smoke on SYNTHETIC cells only (14 cells, 84 tests): extraction, feasibility, all 12 folds (7 LCO + 5 ID), evaluation and gate ran end to end; `pcdvn/pi11_check.py` agreed with `pi11_third.py` (ratios, CIs, pooled RMSE, carry / mean / GB-baseline refit). No external data touched on the Mac.
- 22:22 dry run `pinn4soh-pi11-dry` v1 pushed; crashed in the extraction of cell 1 (assertion `RPT 1C charge current nan`): `far_extract_kit.charge_segments` drops the RPT 1C charges because the logged 1C charge starts with a 3-sample ramp at 1.25 A (raw), which ended the CC-phase search at s + 1 (`cc_end - s < 5`). Diagnostics kernel `pinn4soh-pi11-dbg` (cell 1 only, inputs only: run lengths, currents, voltages; no capacity) confirmed it (v1 at 22:26, v2 at 22:38). Code-only fix (no setting of the prereg or of the estimators): the adapter has its own copy of `charge_segments` identical to the far version except that the end of the CC phase is searched after the first 30 s of a charge. The 598 regular charges of cell 1 agreed in count with the scan (598).
- 22:45 dry run `pinn4soh-pi11-dry` v2 pushed (same code dataset update 22:41; `wmg_extract_kit.py` sha256 76754b4601ec8f00..., `pi11_third.py` 53e6a3569301a398..., `pi11_check.py` c4dd55b54cea182942e125ccd5bd7421...).
- 22:45 dry run v2 crashed at cell 6 (two Mendeley listing entries share one file name -> one temporary path, download race in the adapter's thread pool; cells 1-5 extracted, i_1c_rpt 4.9997-4.9999 A for all). Code-only fix: one temporary file per listing entry. 22:54 dry run v3 pushed; COMPLETE 23:04 (CPU, internet, synthetic labels `synthetic = 1`, no test discharge curve stored): 18 cells extracted, `i_1c_rpt` 4.9997-4.9999 A in all 18 cells (C_nom = 5.0 A confirmed from the inputs); feasibility on the KIT-format extraction PASSES the hard gates and reproduces the scan: F1 0.999, F2 0.999, F3 0.985, 133 candidates (per condition 0.5C_0.3C 16, 0.5C_1.0C 18, 0.5C_2.0C 14, 0.7C_0.3C 43, 0.7C_0.5C 19, 0.7C_1.0C 16, 0.7C_1.5C 7; 18 cells; 0 conditions dropped), F5 18/18 cells (5-15 reference charges per cell); candidates 133 < 150 -> UNDERPOWERED by the pre-specified size bar. All 12 folds (5 ID, 7 LCO) ran, verdict block printed "DRYRUN (synthetic labels)" (numbers meaningless). LCO fold sizes (test cells / training cells): 0.5C_0.3C 4/14, 0.5C_1.0C 3/15, 0.5C_2.0C 3/15, 0.7C_0.3C 5/13, 0.7C_0.5C 4/14, 0.7C_1.0C 3/15, 0.7C_1.5C 3/15. `pcdvn/pi11_check.py` on the dry-run predictions: agrees with `pi11_third.py` (ratios, CIs, pooled RMSE), carry = previous label (max diff 0), mean = training-sample mean label (max diff 3e-16).
- 2026-11-13 ~23:05 (timestamp corrected: logged before the 23:06 push) FROZEN CODE for the label run (sha256, identical to the hashes printed by the dry-run kernel): `rawcurves/wmg_extract_kit.py` 72ef5aeb5229f9068b4635aab609a6a5b3716b95d94eadc94f3f9439be50e003; `pcdvn/pi11_third.py` 53e6a3569301a398634c095a7a78f7bc99760c17db4816dacac154e64ec06677; `pcdvn/pi11_check.py` c4dd55b54cea182942e125ccd5bd7421849370cc9cef1318ac9bda45ee1a6a39; frozen estimator files as in `pi4_third_prereg.md` §0 (pi3.py 3cf6f8a4b22e6b75, kshift.py 7d90de0b8ae20569, kit_stitch.py 40b6ac9e38f0e7b9, kshift_eval.py 094fb7d6c41dd7f9, pi2_confirm.py f7fb56d868bdc745; verified by the driver at start). Code dataset version of 22:50 (unchanged since the dry run v3).
- 23:06 label run `pinn4soh-pi11-run` (kernel version 1, CPU, internet, `--labels`, same code and code dataset as dry run v3; extraction, `pi11_third.py`, `pi11_check.py --data`) pushed ONCE.
- 23:13 label run COMPLETE (about 7 min: extraction 18 cells with real labels, 133 samples, 12 folds, check). Kernel-printed hashes equal the frozen hashes above; `labels: REAL`. Raw log `rawdata/kaggle_out/pinn4soh-pi11-run/`, results `results/pi11_third/` (verdict.json, ratios.csv, conditions.csv per condition, cells_rmse.csv per cell and fold, gmean_rmse.csv, pooled_rmse.csv, predictions.csv, folds.json, feasibility.json, check.json). `pi11_check.py` (independent recompute of ratios, CIs, pooled RMSE, best baselines, gate; carry = previous label, mean = training-sample mean label, the five GB baselines refit on the five ID folds, max difference 1e-16) AGREES with `pi11_third.py`. No code or setting was changed between the dry run and the label run; the label run was pushed once.

## 10. Result (label run, single; gate of `pi4_third_prereg` §6 applied as written, no interpretation) -- UNDERPOWERED by the pre-specified size bar (133 < 150 candidates)

18 cells, 7 conditions, 133 samples (per condition 16 / 18 / 14 / 43 / 19 / 16 / 7 for 0.5C_0.3C / 0.5C_1.0C / 0.5C_2.0C / 0.7C_0.3C / 0.7C_0.5C / 0.7C_1.0C / 0.7C_1.5C). Feasibility on the KIT-format extraction: F1 0.999, F2 0.999, F3 0.985, F5 18/18, 133 candidates (size bar 150 NOT met: flag, amendment A1). Label = RPT C/10 discharge capacity (to 2.6 V) / 5.0 Ah, range 0.77-0.98 (133 samples).
Best baseline in this run (lowest geometric-mean per-condition RMSE): LCO = stitch-ir, ID = stitch.
Geometric-mean per-condition RMSE (SOH x 100), LCO / ID: current 2.563 / 0.972, hist 2.714 / 1.025, stitch 2.533 / 0.845, stitch-ir 2.504 / 0.951, kscalar 2.875 / 0.998, pi4-dlc 2.250 / 0.968, pi2-com 2.350 / 0.862 (thr 4.557 / 1.515 and carry 2.817 / 2.817, reported only).

| arm | split | ratio to best baseline | 95 % CI over conditions | better / n_cond | sign p | pooled RMSE | pooled RMSE best baseline |
|---|---|---|---|---|---|---|---|
| pi4-dlc (PRIMARY) | LCO | 0.898 | [0.632, 1.226] | 4/7 | 1.00 | 2.751 | 2.966 (stitch-ir) |
| pi4-dlc | ID | 1.145 | [0.838, 1.598] | 2/7 | 0.45 | 1.488 | 1.326 (stitch) |
| pi2-com (secondary) | LCO | 0.939 | [0.672, 1.304] | 3/7 | 1.00 | 2.741 | 2.966 |
| pi2-com | ID | 1.020 | [0.702, 1.621] | 4/7 | 1.00 | 0.984 | 1.326 |

Gate components pi4-dlc: LCO ratio <= 0.85 and CI upper < 1: FAIL (0.898; upper 1.226); pooled LCO <= best baseline: PASS (2.751 <= 2.966); ID ratio <= 1.05: FAIL (1.145). **VERDICT pi4-dlc: NOT CONFIRMED (underpowered by the pre-specified size bar).** pi2-com (secondary, same gate): LCO FAIL (0.939; upper 1.304), pooled PASS, ID PASS (1.020) -> NOT CONFIRMED (underpowered by the pre-specified size bar).
By charge-rate family (reported, not gated), LCO ratio of pi4-dlc: 0.5C 0.803 [0.379, 1.655], 0.7C 0.977 [0.765, 1.248]; pi2-com: 0.5C 0.774, 0.7C 1.085. Per condition / per cell / per fold: `results/pi11_third/conditions.csv`, `cells_rmse.csv`, `ratios.csv`.
Deviations from the pre-specified plan: none in method, gate, bar or window. Implementation choices fixed before the label run (dry-run logged above): LCO folds with strict holdout (every cell with a sample of the held-out condition is excluded from training, only the held-out condition's samples are scored); cond-2 reference charge = C/10 charge following the kept C/10 test; CC-end search of the copied `charge_segments` after 30 s (RPT 1C ramp).
