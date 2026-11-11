'''
CMU eVTOL (Bills et al., Sci Data 2023; DOI 10.1184/R1/14226830): operational charges and capacity-test positions per
cell, for the stitching confirmation of paper 1 (research_notes/paper1/evtol_stitch_prereg.md).

Label-free by default: for the C/5 capacity-test discharges only their START TIME is stored (no duration, no charge,
no end voltage), and charges adjacent to a test are stored only as excluded time stamps (no charge amount). With
--labels the test discharges' capacity (integral of |I| dt, Ah), end voltage, median current and the maximum voltage
of the preceding charge are added (analysis stage only, after the pre-registration).

Segmentation (fixed before any output was seen):
  - rows: I > +50 mA charge, I < -50 mA discharge, else rest; runs of equal state, split at time gaps > 600 s;
    a rest run shorter than 30 s between two runs of the same sign is absorbed (CC->CV or mission phase changes).
  - significant run: |integral I dt| >= 0.05 Ah.
  - test discharge: significant discharge with median |I| in [0.3, 0.9] A (C/5 = 0.6 A) lasting >= 1800 s.
    mission discharge: significant discharge with median |I| >= 1.5 A. Other significant discharges: 'other'.
  - charge kinds: a significant charge is OPERATIONAL if the nearest significant discharge before it is a mission
    and the nearest significant discharge after it (if any) is not a test; else excluded (adjacent to a test, first
    charge, or after an 'other' discharge).
  - usable: operational with CC part >= 0.05 V wide (v_cc_end - v_first) and CC charge >= 0.05 Ah.
  - CC part: rows up to the first one at >= max voltage - 3 mV. Trace stored on the running-max voltage envelope,
    thinned to the first point of every new 1 mV level (strictly increasing voltage), with cumulative charge (Ah).
  - rest before a charge: the run immediately before it if it is a rest; v_rest = its last voltage.

Per cell <cell>.npz:
  ch_t0, ch_t1, ch_i (median CC current, A), ch_vfirst, ch_vrest, ch_rest_s, ch_vccend, ch_vmax, ch_qcc, ch_qtot,
  ch_temp (mean surface temperature during the charge), ch_usable   -- operational charges only
  idx, v, q           -- concatenated CC traces of the operational charges (idx = charge number)
  ex_t0, ex_t1, ex_why  -- excluded significant charges (time stamps only; why: 1 adjacent to a test, 2 other)
  test_t0             -- start time of every detected test discharge
  n_mission, n_other  -- counts
  [--labels] test_cap_ah, test_vend, test_imed, test_prev_vmax
  python rawcurves/evtol_extract.py --src /kaggle/input --dest /kaggle/tmp/evtol [--labels]
'''
import argparse
import glob
import os
import numpy as np
import pandas as pd

I_ON = 0.05          # A
GAP = 600.0          # s
REST_MERGE = 30.0    # s
Q_SIG = 0.05         # Ah


def runs(t, i):
    state = np.where(i > I_ON, 1, np.where(i < -I_ON, -1, 0))
    br = np.flatnonzero((np.diff(state) != 0) | (np.diff(t) > GAP)) + 1
    a, b = np.r_[0, br], np.r_[br, len(t)]
    st = state[a]
    # absorb short rests between two runs of the same sign (no time gap)
    merged = []
    k = 0
    while k < len(a):
        if merged and st[k] == 0 and k + 1 < len(a) and st[k + 1] == merged[-1][2] and merged[-1][2] != 0 \
                and t[b[k] - 1] - t[a[k]] < REST_MERGE and t[a[k]] - t[merged[-1][1] - 1] <= GAP \
                and t[a[k + 1]] - t[b[k] - 1] <= GAP:
            merged[-1][1] = b[k + 1]
            k += 2
            continue
        if merged and st[k] == merged[-1][2] and st[k] != 0 and t[a[k]] - t[merged[-1][1] - 1] <= GAP:
            merged[-1][1] = b[k]
        else:
            merged.append([a[k], b[k], st[k]])
        k += 1
    return merged


def integ(t, i):
    if len(t) < 2:
        return 0.0
    return float(np.sum(0.5 * (i[1:] + i[:-1]) * np.diff(t)) / 3600)


def cumq(t, i):
    return np.r_[0.0, np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t)) / 3600]


def envelope_trace(v, q):
    env = np.maximum.accumulate(v)
    lev = np.floor(env * 1000 + 1e-9)
    keep = np.r_[0, np.flatnonzero(np.diff(lev) > 0) + 1]       # first point of every new 1 mV level
    return env[keep], q[keep]


def extract(path, labels):
    d = pd.read_csv(path, usecols=['time_s', 'Ecell_V', 'I_mA', 'Temperature__C'])
    d = d.dropna(subset=['time_s', 'Ecell_V', 'I_mA'])
    d = d.sort_values('time_s', kind='stable')
    t = d.time_s.values.astype(float)
    v = d.Ecell_V.values.astype(float)
    i = d.I_mA.values.astype(float) / 1000
    T = d.Temperature__C.values.astype(float)
    R = runs(t, i)
    seg = []
    for a, b, s in R:
        q = integ(t[a:b], i[a:b])
        kind = 'rest'
        if s != 0 and abs(q) >= Q_SIG:
            if s > 0:
                kind = 'charge'
            else:
                im = float(np.median(np.abs(i[a:b])))
                dur = t[b - 1] - t[a]
                kind = 'test' if (0.3 <= im <= 0.9 and dur >= 1800) else ('mission' if im >= 1.5 else 'other')
        elif s != 0:
            kind = 'minor'
        seg.append((a, b, kind))
    kinds = np.array([k for _, _, k in seg])
    dis = np.flatnonzero(np.isin(kinds, ['test', 'mission', 'other']))
    out = {k: [] for k in ['ch_t0', 'ch_t1', 'ch_i', 'ch_vfirst', 'ch_vrest', 'ch_rest_s', 'ch_vccend', 'ch_vmax',
                           'ch_qcc', 'ch_qtot', 'ch_temp', 'ch_usable', 'ex_t0', 'ex_t1', 'ex_why']}
    vs, qs, idx = [], [], []
    for n, (a, b, kind) in enumerate(seg):
        if kind != 'charge':
            continue
        before, after = dis[dis < n], dis[dis > n]
        prev = kinds[before[-1]] if len(before) else 'none'
        nxt = kinds[after[0]] if len(after) else 'none'
        if prev != 'mission' or nxt == 'test':
            out['ex_t0'].append(t[a]); out['ex_t1'].append(t[b - 1])
            out['ex_why'].append(1 if (prev == 'test' or nxt == 'test') else 2)
            continue
        tt, vv, ii = t[a:b], v[a:b], i[a:b]
        qq = cumq(tt, ii)
        vmax = vv.max()
        e = int(np.argmax(vv >= vmax - 0.003)) + 1
        ev, eq = envelope_trace(vv[:e], qq[:e])
        sa, sb, sk = seg[n - 1] if n > 0 else (0, 0, '')
        rest_ok = sk == 'rest' and n > 0 and t[a] - t[sb - 1] <= GAP
        usable = (ev[-1] - vv[0] >= 0.05) and (qq[e - 1] >= 0.05)
        k = len(out['ch_t0'])
        out['ch_t0'].append(tt[0]); out['ch_t1'].append(tt[-1])
        out['ch_i'].append(float(np.median(ii[:e])))
        out['ch_vfirst'].append(vv[0])
        out['ch_vrest'].append(v[sb - 1] if rest_ok else np.nan)
        out['ch_rest_s'].append(t[sb - 1] - t[sa] if rest_ok else np.nan)
        out['ch_vccend'].append(ev[-1]); out['ch_vmax'].append(vmax)
        out['ch_qcc'].append(qq[e - 1]); out['ch_qtot'].append(qq[-1])
        out['ch_temp'].append(float(np.nanmean(T[a:b])) if np.isfinite(T[a:b]).any() else np.nan)
        out['ch_usable'].append(bool(usable))
        vs.append(ev); qs.append(eq); idx.append(np.full(len(ev), k))
    res = {k: np.array(x, dtype=float) for k, x in out.items()}
    res['ch_usable'] = res['ch_usable'].astype(bool)
    res['idx'] = np.concatenate(idx).astype(np.int32) if idx else np.zeros(0, np.int32)
    res['v'] = np.concatenate(vs).astype(np.float32) if vs else np.zeros(0, np.float32)
    res['q'] = np.concatenate(qs).astype(np.float32) if qs else np.zeros(0, np.float32)
    tests = [n for n, (_, _, k) in enumerate(seg) if k == 'test']
    res['test_t0'] = np.array([t[seg[n][0]] for n in tests], dtype=float)
    res['n_mission'] = np.array(int((kinds == 'mission').sum()))
    res['n_other'] = np.array(int((kinds == 'other').sum()))
    if labels:
        cap, vend, imed, pvmax = [], [], [], []
        for n in tests:
            a, b, _ = seg[n]
            cap.append(-integ(t[a:b], i[a:b])); vend.append(v[b - 1]); imed.append(float(np.median(np.abs(i[a:b]))))
            ch = [m for m in range(n - 1, -1, -1) if seg[m][2] in ('charge', 'test', 'mission', 'other')]
            pvmax.append(v[seg[ch[0]][0]:seg[ch[0]][1]].max() if ch and seg[ch[0]][2] == 'charge' else np.nan)
        res['test_cap_ah'] = np.array(cap); res['test_vend'] = np.array(vend)
        res['test_imed'] = np.array(imed); res['test_prev_vmax'] = np.array(pvmax)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/kaggle/input')
    ap.add_argument('--dest', default='/kaggle/tmp/evtol')   # not '--out': the kernel template zips --out dirs
    ap.add_argument('--labels', action='store_true')
    ap.add_argument('--cells', default='')
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    files = sorted(f for f in glob.glob(os.path.join(a.src, '**', 'VAH*.csv'), recursive=True)
                   if 'impedance' not in f)
    if a.cells:
        files = [f for f in files if os.path.basename(f)[:-4] in a.cells.split(',')]
    for f in files:
        c = os.path.basename(f)[:-4]
        if os.path.getsize(f) == 0:
            print(f'{c}: empty file, skipped', flush=True)
            continue
        r = extract(f, a.labels)
        np.savez_compressed(os.path.join(a.dest, f'{c}.npz'), **r)
        print(f'{c}: {os.path.getsize(f) / 1e6:.0f} MB, operational charges {len(r["ch_t0"])} '
              f'(usable {int(r["ch_usable"].sum())}), excluded {len(r["ex_t0"])} '
              f'(adjacent to a test {int((r["ex_why"] == 1).sum())}), tests detected {len(r["test_t0"])}, '
              f'missions {int(r["n_mission"])}, other discharges {int(r["n_other"])}', flush=True)


if __name__ == '__main__':
    main()
