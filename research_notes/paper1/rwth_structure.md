# rwth-home (Figgener et al., Nature Energy 2024): structure facts for the stitching validation

Compiled 2026-11-10 from metadata only (no operational data downloaded to this machine): Zenodo API of record
12091223 (CC BY 4.0, published 2024-08-26), `Metadata_and_Code.zip` (31 kB: MATLAB loader, `Metadata_Systems.xlsx`,
`Capacity_Tests.xlsx`), the Astrolabe schema / source-audit files (`fielddata/loaders/rwth_home_SCHEMA.md`,
`scripts/checks/source_audit/deng_kul_rwth/out_rh/*`), two HTTP range reads of `Data_ID_17.zip` (central directory and
the first 300 kB of the first CSV), the Nature Energy article text (Figgener et al. 2024, d-nb.info copy) and the
follow-up arXiv:2411.08025. No capacity value was read or computed.

## Files

- 21 archives `Data_ID_01.zip` … `Data_ID_21.zip`, 0.33 GB (ID 18) to 2.15 GB (ID 07), 21.1 GB total, plus
  `Metadata_and_Code.zip`. md5 checksums are in the Zenodo API (`files[].checksum`). HTTP Range requests work
  (used for resumable downloads).
- Each archive holds `<NN>/YYYY_MM_System_ID_NN.csv`, one per month (1,269 files in total; 34–80 per system),
  deflate-compressed (method 8, not deflate64), ~125 MB uncompressed per full month (~10x compression; ~146 GB
  uncompressed in total). Stream the members out of the zip; never extract a whole archive.
- CSV: header `Time,P_in_W,V_in_V,I_in_A,T_Bat_in_C,T_Room_in_C,Interpolated`, comma-separated, time format
  `19-Mar-2019 16:57:21` (`%d-%b-%Y %H:%M:%S`), 1 s rows (8,089 consecutive 1 s steps in the first 8,092 rows of
  ID 17), voltage resolution 0.01 V (pack), current printed as e.g. `0`. Clock without daylight-saving shifts (UTC
  or a fixed offset). The authors set outliers to NaN and interpolated gaps up to 5 min (`Interpolated` = 1).
- Data gaps: most systems lack 2020-10, 2020-11 and 2021-02 to 2021-08 (transmission outage); further gaps per
  system in `rh_members.csv` (e.g. ID 09 2019-07…2019-12, ID 15 2019-08/09, ID 21 2019-04…06).

## Signals

- System level only: pack voltage `V_in_V`, current `I_in_A` (positive = charge), DC power, pack-housing temperature
  (PT100 on the housing, not a cell temperature, not comparable across products), room temperature.
  **No cell voltages, no BMS SOC, no BMS data at all.** Per-cell voltage = V / cells in series (metadata).
- Measured by research loggers at the battery DC poles (Gantner / Electrex, voltage 0.05 % or 0.25 %, shunt
  0.5 %), so the BMS self-supply and balancing appear as a small negative offset current (~ -30 mA).
- Operation: PV-coupled home storage; charging during the day at PV-dependent (strongly varying) current, discharge
  mostly at night at low current (a few hundred W). Rainflow DODs mostly < 20 %, with a second mode near 100 %; full
  cycles regular in spring and autumn, rare in winter, and in summer some systems are rarely discharged. ~200–250
  EFC per year. BMS software updates changed EOD/EOC voltages and derating during the measurement (e.g. the SLMO
  EOD lowered from ~3.4 to ~3.3 V per cell), which changes usable capacity without ageing.
- Rests: the current is printed as exactly 0 in idle periods (first rows of ID 17), so idle periods (battery empty
  at night, full in the afternoon, or standby) give current-free voltages before many charges; their number per
  system is only known after extraction (printed in the structure summary). Rests are current-free, not
  necessarily relaxed (an empty battery idles for hours; a charge that starts after a discharge has no rest).

## Systems (Metadata_Systems.xlsx)

| IDs | type (paper) | chemistry | pack Ah | cells series x parallel | inverter kW |
|---|---|---|---|---|---|
| 1–6 | SLMO | LMO/NMC blend | 15 | 40 x 1 | 2 |
| 7, 9 | MNMC | NMC | 180 | 13 x 96 | 3 |
| 8, 10 | MNMC | NMC | 188 | 13 x 96 | 3 |
| 11, 12 | MNMC | NMC | 171.6 / 228.8 | 14 x 60 / 14 x 80 | 2.5 |
| 13 | MNMC | NMC | 189 | 14 x 3 | 5 |
| 14, 16, 17, 18 | MLFP | LFP | 158 | 16 x 56 | 3.3 |
| 15 | MLFP | LFP | 195 | 16 x 70 | 3.3 |
| 19, 20 | MLFP | LFP | 200 | 14 x 2 | 3 |
| 21 | MLFP | LFP | 300 | 14 x 3 | 3.5 |

## Capacity tests (labels)

- `Capacity_Tests.xlsx` contains ONLY the start time (Excel serial date) and the system ID of 60 tests. **No
  capacity values are released.** The paper's Fig. 2 values are not in the deposit.
- Procedure (paper, "Field capacity tests for method validation"): the system was first fully charged and then
  fully discharged at full power ("to have a reproducible test scheme in the field"); SOH_C = usable (discharged)
  capacity / nominal capacity; some products discharge at constant current, others at constant power; the
  end-of-discharge behaviour differs by product and software version. Preparation, test and follow-up take ~2 days.
  The tests were measured by the same research loggers, so they are inside the released 1 s operational CSVs.
- Consequence: the label must be computed by us from the test window of the 1 s data (Ah of the full-power full
  discharge after the test's full charge). It is independent of the inputs in the sense required here: it comes
  from a different event (a forced full-power discharge in the test window) than the operational partial charges
  used as inputs, and the test window and its preparatory full charge are excluded from every input. It is NOT
  independent of the sensor: the same shunt measures label and inputs, so a shunt gain error cancels in the
  relative-to-first-test label and in the self-referenced estimators, and a drift of the gain between tests would
  enter both. The labels measure BMS-limited usable capacity at maximum C-rate; EOD/EOC changes from software
  updates and temperature at test time enter the label but not a fixed-voltage-window proxy (affects all
  estimators equally, not the stitch vs history comparison).
- Tests per system (start times converted from Excel serials; month files exist for every test month):

| ID | n | dates |
|---|---|---|
| 01 | 4 | 2017-06-14, 2018-03-06, 2019-07-01, 2022-10-30 |
| 02 | 4 | 2017-06-01, 2018-04-19, 2019-06-07, 2022-04-21 |
| 03 | 3 | 2017-06-08, 2018-03-09, 2019-08-29 |
| 04 | 2 | 2018-03-06, 2019-05-07 |
| 05 | 4 | 2017-06-13, 2018-03-14, 2019-06-04, 2022-04-11 |
| 06 | 5 | 2017-06-13, 2018-04-19, 2019-06-06, 2020-05-20, 2022-10-27 |
| 07 | 6 | 2017-06-14, 2018-02-23, 2019-08-15, 2020-04-29, 2021-10-09, 2022-04-11 |
| 08 | 4 | 2017-05-29, 2018-02-21, 2019-06-17, 2022-04-14 |
| 09 | 2 | 2017-06-19, 2018-04-17 |
| 10 | 4 | 2017-06-14, 2018-04-16, 2019-08-30, 2022-04-19 |
| 11 | 1 | 2019-05-24 |
| 12 | 2 | 2019-05-23, 2022-10-11 |
| 14 | 3 | 2017-06-02, 2018-02-19, 2019-05-09 |
| 15 | 4 | 2017-06-05, 2018-03-05, 2019-10-12 (2019-08/09 missing before it), 2022-11-13 |
| 17 | 4 | 2019-05-03, 2020-06-27, 2021-09-25, 2022-03-13 |
| 19 | 2 | 2018-02-20, 2019-05-09 |
| 20 | 3 | 2017-06-17, 2018-03-18, 2019-09-08 |
| 21 | 3 | 2017-05-31, 2018-02-19, 2019-07-04 (2019-04…06 missing before it) |

  IDs 13, 16, 18 have no test; ID 11 has one. 17 systems have >= 2 tests; with the first test of each system as the
  reference, there are **42 later tests** (29 in the 11 LMO/NMC systems 1–10, 12; 13 in the 6 LFP systems), of
  which ~2 will fail a "last charge within 7 days" filter (ID 15 2019-10, ID 21 2019-07).

## What this means for the design

- Few labels (<= 42 later tests, 1–5 per system) and three chemistries with different voltage ranges: no learned
  model (gradient boosting) can be trained leave-one-system-out on this. Estimators must be self-referenced
  (ratio to the same estimator at the system's first test) with zero or one fitted coefficient.
- Voltage axis: per-cell pack voltage. LFP (flat OCV) makes a voltage-indexed memory nearly uninformative; the
  method's mechanism needs a voltage-charge map with slope, so LMO/NMC is the natural primary set.
- Charges are PV-following with strongly varying current (the regime where the plain memory did not help on NASA
  RW9–12), so an IR-corrected axis (R from the voltage jump at charge start after a rest) is a necessary secondary.
- Runtime: download ~18 GB (17 systems) from Zenodo, inflate and parse ~120 GB of CSV; Kaggle CPU kernel with
  internet, one archive on disk at a time (+ one prefetched).
