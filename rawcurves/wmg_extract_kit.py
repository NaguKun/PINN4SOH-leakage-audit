'''
Stage PI11 data adapter (research_notes/paper1/pi11_prereg.md §4, amendment A1): WMG first-life LG M50 dataset
(Mendeley rvhjw633df, CC BY 4.0; 18 cells, 7 charge / discharge conditions, 25 degC; one CSV per cycling block and per RPT)
-> the KIT-format extraction read by pcdvn/kit_stitch.py, pcdvn/kshift.py and pcdvn/pi3.py
(<cell>.npz with the per-charge arrays of rawcurves/kit_extract_shift.py, cells.csv, cu.csv).

Same arithmetic as rawcurves/far_extract_kit.py (charge segmentation, rests, R30, grids; imported, not copied) with the
adapter choices fixed in the prereg before any label was computed:
  (a) currents / charges in 3.0-Ah-equivalent units (x 3.0 / C_nom, C_nom = 5.0 Ah, the M50 protocol 1C; verified from the
      inputs: the RPT 1C charges from the discharged state run at 5.0 A, printed as i_1c_rpt), so label = RPT capacity / 5.0;
  (a2) charge segmentation = far_extract_kit.charge_segments copied with one change: the end of the CC phase is searched after the first
      30 s of a charge (the RPT 1C charges start with a 3-sample ramp at 1.25 A that ended the CC phase at s + 1 and dropped them);
  (b) files of one cell are stitched in start-time order (feas2_scan.run_wmg logic: overlapping / duplicate files excluded);
      the current sign is fixed per file from the median current of the charge-status rows;
  (c) cond 1 = regular charge = outside every RPT file with C-rate > 0.15; test = the first RPT discharge of an RPT file that
      has median current 0.4-0.6 A (C/10; 0.24-0.36 in 3-Ah units), lasts >= 1800 s, starts within 0.15 V of the cell's CV
      voltage (median end voltage of the regular charges) and ends <= 2.6 V (RPT files without such a discharge are dropped);
      label = charge discharged until the voltage first reaches 2.6 V / 5.0 Ah; cond 2 = the first full CC-CV charge from the
      discharged state (start < 3.5 V, > 3600 s, ending within 0.03 V of the CV voltage) after a kept test inside the same RPT
      file, IR-compensated with the operating-point R30 (median of the 10 nearest regular charges);
  (d) condition of a test = (median CC charge rate of the last 10 regular charges, median discharge rate of the last 10
      regular discharges), both rounded to 0.1 C, taken before the test (same rule as rawcurves/feas2_wmg_f.py); stored in
      cu.csv column `cond`.

Without --labels NO capacity is computed: cu.csv gets a SYNTHETIC placeholder (flag synthetic = 1) and no test discharge
curve is stored. With --labels: cap = integral |I| dt of the test discharge (3-Ah-equivalent Ah).

  python rawcurves/wmg_extract_kit.py --dest /kaggle/tmp/wmgkit [--labels] [--cells 1,2] [--local DIR]
'''
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import far_extract_kit as FK                                          # noqa: E402
from kit_extract import GRID, whole                                   # noqa: E402
from kit_extract_shift import PRE_T, POST_T, ON_T, CV_T, at          # noqa: E402
from far_extract_kit import MERGE_GAP, PRE_MAX_S, GAP, POST_TOL       # noqa: E402
from feas2_scan import wmg_files, wmg_read, fetch                     # noqa: E402

NOM_C = 5.0                 # LG M50 nominal capacity (Ah) = protocol 1C current (A)
NOM = 3.0                   # 3-Ah-equivalent unit of the frozen code
SC = NOM / NOM_C
FK.V_LABEL_END = 2.6        # label end voltage (prereg §4); far_extract_kit.test_curve reads this module global
RATE_MIN = 0.15             # regular charge / discharge: C-rate > 0.15 (feasibility rule)
CELL_MAX_DL = 4


def charge_segments(t, v, i, temp):
    '''rawcurves/far_extract_kit.charge_segments (copied, identical arithmetic) except for the CC-end search (see PI11 change).'''
    on = i > 0.05
    idx = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    runs = []
    for s, e in zip(idx[::2], idx[1::2]):
        if runs and t[s] - t[runs[-1][1] - 1] <= MERGE_GAP and np.all(np.abs(i[runs[-1][1]:s]) < 0.02):
            runs[-1][1] = e
        else:
            runs.append([s, e])
    out = []
    n = len(t)
    for s, e in runs:
        if t[e - 1] - t[s] < 900:
            continue
        dt = t[s:e] - t[s]
        early = (dt >= 30) & (dt <= 300)
        icc = float(np.median(i[s:e][early])) if early.sum() >= 2 else float(np.median(i[s + 1:s + 4]))
        if icc <= 0.05:                  # a merged train of short pulses (median current below the on-threshold), not a charge
            continue
        k0 = s + 1 + int(np.searchsorted(dt[1:], 30.0))          # PI11 change: the CC end is searched after the first 30 s (the RPT 1C
        cc_end = k0 + int(np.argmax(np.r_[i[k0:e] < 0.95 * icc, True]))   # charge starts with a ~3-s ramp at 1.25 A that ended the CC phase at s + 1)
        if cc_end - s < 5:
            continue
        n_rest = 0
        while s - n_rest - 1 >= 0 and abs(i[s - n_rest - 1]) < 0.02 and t[s - 1] - t[s - n_rest - 1] <= PRE_MAX_S:
            n_rest += 1
        rest = n_rest >= 1 and t[s - 1] - t[s - n_rest] >= 0
        v_rest = float(v[s - 1]) if rest else np.nan
        k30 = s + int(np.searchsorted(t[s:e] - t[s], 30.0))
        r30 = (float(v[k30]) - v_rest) / icc if rest and k30 < cc_end else np.nan
        q = np.r_[0, np.cumsum(0.5 * (i[s + 1:e] + i[s:e - 1]) * np.diff(t[s:e]))] / 3600.0
        vc, qc = np.maximum.accumulate(v[s:cc_end]), q[:cc_end - s]

        def onto(vv):
            ok = (GRID >= vv[0]) & (GRID <= vv[-1])
            return np.where(ok, np.interp(GRID, vv, qc), np.nan).astype(np.float32)
        d = {'t0': t[s], 't1': t[e - 1], 'i_cc': icc,
             'rest_s': float(t[s - 1] - t[s - n_rest]) if n_rest else 0.0, 'temp': float(np.nanmean(temp[s:e])),
             'v_rest': v_rest, 'v_start': float(v[s]), 'v_cc_end': float(v[cc_end - 1]), 'r30': r30,
             'q_total': float(q[-1]), 'q_cc': float(qc[-1]), 'dur': t[e - 1] - t[s], 'q_raw': onto(vc),
             'q_irc': onto(vc - icc * r30) if np.isfinite(r30) else np.full(len(GRID), np.nan, np.float32),
             'q_ircw': whole(v[s:e] - i[s:e] * r30, q) if np.isfinite(r30) else np.full(len(GRID), np.nan,
                                                                                          np.float32)}
        d['v_end'], d['i_end'] = float(v[e - 1]), float(i[e - 1])
        d['t_cc_s'] = float(t[cc_end - 1] - t[s])
        if n_rest:
            pt = t[s - n_rest:s] - t[s - n_rest]
            pv = v[s - n_rest:s]
            for T in PRE_T:
                d[f'pre_v{T}'] = at(pt, pv, T)
        else:
            for T in PRE_T:
                d[f'pre_v{T}'] = np.nan
        m = 0
        while e + m < n and abs(i[e + m]) < 0.02 and t[e + m] - t[e - 1] <= 7200:
            m += 1
        d['post_s'] = float(t[e + m - 1] - t[e - 1]) if m else 0.0
        qt = t[e:e + m] - t[e - 1]
        qv = v[e:e + m]
        for T in POST_T:
            d[f'post_v{T}'] = at(qt, qv, T)
            if not np.isfinite(d[f'post_v{T}']) and m:
                k = int(np.argmin(np.abs(qt - T)))
                d[f'post_v{T}'] = float(qv[k]) if abs(qt[k] - T) <= POST_TOL else np.nan
        d['post_vlast'] = float(qv[-1]) if m else np.nan
        d['post_tlast'] = float(qt[-1]) if m else np.nan
        ot = t[s:cc_end] - t[s]
        for T in ON_T:
            d[f'on_v{T}'] = at(ot, v[s:cc_end], T)
        ct = t[cc_end - 1:e] - t[cc_end - 1]
        for T in CV_T:
            d[f'cv_i{T}'] = at(ct, i[cc_end - 1:e], T)
        d['t_start'] = float(temp[s])
        d['t_max'] = float(np.nanmax(temp[s:e]))
        d['gap'] = bool((np.diff(t[s:e]) > GAP).any())
        d['_se'] = (s, e)
        out.append(d)
    return out


def load_cell(g, work, local):
    '''Stitched series of one cell: t (s, absolute), raw current (A, sign fixed per file), V, T, rpt block marker (file ordinal
    for RPT files, NaN for cycling files). Overlapping files (start before the previous end - 60 s) are excluded.'''
    rows = [r for _, r in g.iterrows()]

    def get(k):                                           # one temporary file per listing entry (the listing has repeated names)
        if local:
            return os.path.join(local, rows[k]['name'])
        return fetch(rows[k]['url'], os.path.join(work, f'{rows[k]["cell"]}_{k}.csv'))
    with ThreadPoolExecutor(CELL_MAX_DL) as ex:
        paths = list(ex.map(get, range(len(rows))))
    parts = []
    for r, p in zip(rows, paths):
        try:
            meta, start, d = wmg_read(p)
        except Exception as e:                                        # noqa: BLE001
            print(f'  ERROR {r["name"]}: {e}', flush=True)
            start, d = pd.NaT, None
        if not local:
            os.remove(p)
        if d is None or pd.isna(start) or not len(d):
            print(f'  skip {r["name"]}', flush=True)
            continue
        st = d['Status'].astype(str).str.upper()
        cha = d.loc[st.str.startswith('CHA'), 'Current']
        sgn = -1.0 if (len(cha) and float(cha.median()) < 0) else 1.0
        t = start.timestamp() + np.maximum.accumulate(d['Prog Time'].values)
        parts.append({'name': r['name'], 'rpt': bool(r['rpt']), 'start': start.timestamp(), 'end': float(t[-1]), 't': t,
                      'i': d['Current'].values * sgn, 'v': d['Voltage'].values, 'T': d['LogTemp001'].values})
    parts.sort(key=lambda x: x['start'])
    keep, prev_end, n_over = [], -1e18, 0
    for p in parts:
        if p['start'] < prev_end - 60:
            n_over += 1
            continue
        keep.append(p)
        prev_end = p['end']
    t = np.concatenate([p['t'] for p in keep])
    i = np.concatenate([p['i'] for p in keep])
    v = np.concatenate([p['v'] for p in keep])
    T = np.concatenate([p['T'] for p in keep]).astype(float)
    rpt = np.concatenate([np.full(len(p['t']), float(k) if p['rpt'] else np.nan) for k, p in enumerate(keep)])
    o = np.argsort(t, kind='stable')
    return t[o], i[o], v[o], T[o], rpt[o], {'n_files': len(parts), 'n_overlap': n_over, 'n_rpt_files': int(sum(p['rpt'] for p in keep))}


def condition(t0, seg_cond1, dis_reg):
    '''(median charge rate of the last 10 regular charges, median discharge rate of the last 10 regular discharges) before t0.'''
    ch = [s for s in seg_cond1 if s['t1'] < t0][-10:]
    dh = [x for x in dis_reg if x['t0'] < t0][-10:]
    if not ch:
        return 'none'
    c = round(float(np.median([s['i_cc'] for s in ch])) / NOM * 10) / 10
    d = round(float(np.median([x['im'] for x in dh])) / NOM * 10) / 10 if dh else float('nan')
    return f'{c:.1f}C_{d:.1f}C'


def extract(cell, g, work, labels, local):
    t, i_raw, v, T, rpt, finfo = load_cell(g, work, local)
    t = t - t.min()
    i = i_raw * SC
    segs = charge_segments(t, v, i, T)
    dis = FK.discharges(t, v, i, rpt)
    for s in segs:
        a, b = s['_se']
        s['in_rpt'] = bool(np.isfinite(rpt[a:b]).any())
        s['block'] = float(np.nanmax(rpt[a:b])) if s['in_rpt'] else np.nan
    reg_ok = [s for s in segs if not s['in_rpt'] and s['i_cc'] / NOM > RATE_MIN and not s['gap']]
    v_cv = float(np.nanmedian([s['v_end'] for s in reg_ok])) if reg_ok else np.nan
    i_1c = [s['i_cc'] / SC for s in segs if s['in_rpt'] and s['v_start'] < 3.5 and s['i_cc'] / SC > 2.5]
    i_1c_rpt = float(np.median(i_1c)) if i_1c else np.nan
    cand = [k for k, x in enumerate(dis) if np.isfinite(x['rpt']) and 0.4 * SC <= x['im'] <= 0.6 * SC and x['dur'] >= 1800
            and x['v0'] >= v_cv - 0.15]
    valid = np.zeros(len(dis), bool)
    for k in cand:
        valid[k] = dis[k]['vend'] <= FK.V_LABEL_END
    tests, seen = [], set()
    for k in np.flatnonzero(valid):                       # first valid test of every RPT file
        if dis[k]['rpt'] in seen:
            continue
        seen.add(dis[k]['rpt'])
        tests.append(k)
    for s in segs:
        s['cond'] = 0
        if s['gap']:
            continue
        if not s['in_rpt']:
            s['cond'] = 1 if s['i_cc'] / NOM > RATE_MIN else 0
    for k in tests:                                       # cond 2: first full charge from the discharged state after the test
        f = [s for s in segs if s['in_rpt'] and s['block'] == dis[k]['rpt'] and not s['gap'] and s['t0'] >= dis[k]['t1']
             and s['v_start'] < 3.5 and s['dur'] > 3600]
        if f and abs(f[0]['v_end'] - v_cv) <= 0.03:
            f[0]['cond'] = 2
    reg = [s for s in segs if s['cond'] == 1 and np.isfinite(s['r30'])]
    rt0 = np.array([s['t0'] for s in reg])
    rr = np.array([s['r30'] for s in reg])
    for s in segs:
        s['r30_own'] = s['r30']
        if s['cond'] != 2 or not len(reg):
            continue
        near = np.argsort(np.abs(rt0 - s['t0']), kind='stable')[:10]
        R = float(np.median(rr[near]))
        a, b = s['_se']
        q = np.r_[0, np.cumsum(0.5 * (i[a + 1:b] + i[a:b - 1]) * np.diff(t[a:b]))] / 3600.0
        s['r30'] = R
        s['q_ircw'] = whole(v[a:b] - i[a:b] * R, q)
    res = {k: np.array([s[k] for s in segs], float) for k in FK.KEYS + ['r30_own']}
    for k in ('q_raw', 'q_irc', 'q_ircw'):
        res[k] = np.array([s[k] for s in segs]).reshape(-1, len(GRID))
    res['grid'] = GRID
    cs1 = sorted([s for s in segs if s['cond'] == 1], key=lambda s: s['t1'])
    dreg = sorted([x for x in dis if not np.isfinite(x['rpt']) and x['im'] / NOM > RATE_MIN], key=lambda x: x['t0'])
    cu = [{'t': dis[k]['t0'], 'rpt': dis[k]['rpt'], 'cond': condition(dis[k]['t0'], cs1, dreg)} for k in tests]
    if labels:
        tc = [FK.test_curve(t, v, i, dis[k]['a'], dis[k]['b']) for k in tests]
        for row, (q, _, _, _) in zip(cu, tc):
            row['cap'] = q
        res['cud_t1'] = np.array([dis[k]['t1'] for k in tests], float)
        res['cud_q'] = np.array([x[3] for x in tc], float)
        res['cud_i'] = np.array([x[1] for x in tc], float)
        res['cud_qd'] = np.array([x[2] for x in tc]).reshape(-1, len(GRID))
    reg_t = np.array([s['temp'] for s in segs if s['cond'] == 1])
    rc = [s['i_cc'] / NOM for s in cs1]
    rd = [x['im'] / NOM for x in dreg]
    info = {'c_nom': NOM_C, 'i_1c_rpt': i_1c_rpt, 'v_cv': v_cv, 'n_charges': len(segs), 'n_regular': int((res['cond'] == 1).sum()),
            'n_cu_chg': int((res['cond'] == 2).sum()), 'n_tests_valid': int(valid.sum()), 'n_tests_kept': len(tests),
            'n_rpt_c10_candidates': len(cand), 'n_gap_charges': int(sum(s['gap'] for s in segs)),
            'temp_reg': float(np.nanmedian(reg_t)) if len(reg_t) else np.nan,
            'chg_rate_med': round(float(np.median(rc)), 1) if rc else np.nan,
            'dischg_rate_med': round(float(np.median(rd)), 1) if rd else np.nan, **finfo}
    return res, cu, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', default='/kaggle/tmp/wmgkit')
    ap.add_argument('--work', default='/kaggle/tmp/wmgraw')
    ap.add_argument('--labels', action='store_true')
    ap.add_argument('--cells', default='', help='smoke test: comma list of cell numbers')
    ap.add_argument('--local', default='', help='smoke test: directory with the CSV files (synthetic data); no download')
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    if a.local:
        import re
        fl = pd.DataFrame([{'cell': int(re.match(r'(?i)^cell\s*0*(\d+)', n).group(1)), 'name': n,
                            'rpt': bool(re.search(r'(?i)_RPTx?_', n)), 'url': ''} for n in sorted(os.listdir(a.local))
                           if n.lower().endswith('.csv')])
    else:
        fl = wmg_files()
    keep_c = {int(x) for x in a.cells.split(',') if x}
    cells, cus = [], []
    for ci, g in fl.groupby('cell'):
        if keep_c and ci not in keep_c:
            continue
        t0 = time.time()
        res, cu, info = extract(int(ci), g, a.work, a.labels, a.local)
        c = f'W{int(ci):02d}'
        np.savez_compressed(os.path.join(a.dest, f'{c}.npz'), **res)
        assert abs(info['i_1c_rpt'] - NOM_C) < 0.1, f'{c}: RPT 1C charge current {info["i_1c_rpt"]} != C_nom {NOM_C}'
        cells.append({'cell': c, 'age_type': 2, 'temp': int(5 * round(info['temp_reg'] / 5)) if np.isfinite(info['temp_reg']) else 25,
                      'chg_rate': info['chg_rate_med'], 'dischg_rate': info['dischg_rate_med'], 'profile': 0, 'v_min': 0.0,
                      'v_max': round(info['v_cv'], 2), 'offset_s': 0.0, 'cell_no': int(ci), **info})
        if not a.labels:                                  # synthetic placeholder: NOT a capacity
            ts = np.array([x['t'] for x in cu])
            span = max(ts.max() - ts.min(), 1.0) if len(ts) else 1.0
            for x in cu:
                x['cap'] = 3.0 * (1.0 - 0.2 * (x['t'] - ts.min()) / span)
                x['synthetic'] = 1
        cus += [{'cell': c, **x} for x in cu]
        print(f'{c}: {info} ({time.time() - t0:.0f} s)', flush=True)
    pd.DataFrame(cells).to_csv(os.path.join(a.dest, 'cells.csv'), index=False)
    cu = pd.DataFrame(cus)
    if 'synthetic' not in cu:
        cu['synthetic'] = 0
    cu.to_csv(os.path.join(a.dest, 'cu.csv'), index=False)
    print(f'{len(cells)} cells, {len(cu)} kept tests, labels: {"REAL" if a.labels else "SYNTHETIC placeholder"}', flush=True)


if __name__ == '__main__':
    main()
