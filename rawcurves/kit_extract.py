'''
Extract operational charges and check-up capacities from the KIT aging dataset (Luh & Blank 2024; fetched by
rawcurves/kit_fetch.py and attached as a kernel source).

Labels: check-up (CU) capacity = |delta_q_dischg_Ah| of the EOCV2 rows with cyc_condition == 2 (CHECKUP_RT) and
cyc_charged == 0 (1/3 C, 2.5-4.2 V, 25 degC). The derived columns cap_aged_est_Ah, soh_cap and soc_est are computed by
the cycler from the CU capacity and are NOT used as inputs.
Inputs: the compact aging log (LOG_AGE, raw voltage, current, cell temperature; 30 s for cyclic, 2 s for profile
cells), read sequentially from the solid 7z (py7zr close() hook; one decompressed file on disk at a time). Every
charge segment (current > 0.05 A for >= 15 min) gives: start/end time (unix, aligned to the EOC clock), CC current,
mean temperature, rest voltage before the charge, R30 = (V 30 s into the charge - rest V) / I_cc, and the CC-phase
charge on a 10 mV voltage grid for the raw voltage and for the IR-corrected voltage V - I_cc * R30.
Calendar cells (no operational charges) are skipped.

  python rawcurves/kit_extract.py --out results/kit
'''
import argparse
import glob
import os
import re
import subprocess
import sys
import time
import zipfile
import numpy as np
import pandas as pd

GRID = np.round(np.arange(2.60, 4.19 + 1e-9, 0.01), 3)   # widened from 3.40-4.15 for the stitching validation (§27)


def eoc_tables(root):
    cells, cus = [], []
    with zipfile.ZipFile(os.path.join(root, 'cell_eocv2.zip')) as z:
        for n in sorted(x for x in z.namelist() if x.endswith('.csv')):
            cell = re.search(r'(P\d{3}_\d)', n).group(1)
            d = pd.read_csv(z.open(n), sep=';')
            op = d[d.cyc_condition == 1]
            r = op.iloc[0] if len(op) else d.iloc[0]
            cells.append({'cell': cell, 'age_type': int(r.age_type), 'temp': int(r.age_temp), 'chg_rate': r.age_chg_rate,
                          'dischg_rate': r.age_dischg_rate, 'profile': int(r.age_profile),
                          'v_max': op.v_max_target_V.mode().iloc[0] if len(op) else np.nan,
                          'v_min': op.v_min_target_V.mode().iloc[0] if len(op) else np.nan,
                          'n_eoc_chg': int(((d.cyc_condition == 1) & (d.cyc_charged == 1)).sum())})
            cu = d[(d.cyc_condition == 2) & (d.cyc_charged == 0)]
            for _, c in cu.iterrows():
                cus.append({'cell': cell, 't': c.timestamp_s, 'cap': -c.delta_q_dischg_Ah, 'efc_q': c.total_q_chg_sum_Ah})
            chg = d[d.cyc_charged == 1]
            cells[-1]['_eoc_chg'] = (chg.timestamp_s.values, chg.cyc_condition.values)
    return cells, pd.DataFrame(cus)


def whole(vc, q):
    '''Charge on the grid of the IR-corrected voltage over the whole charge (CC and CV; NaN outside).'''
    vc = np.maximum.accumulate(vc)
    ok = (GRID >= vc[0]) & (GRID <= vc[-1])
    return np.where(ok, np.interp(GRID, vc, q), np.nan).astype(np.float32)


def segments(t, v, i, temp):
    on = i > 0.05
    idx = np.flatnonzero(np.diff(np.r_[0, on.astype(np.int8), 0]))
    out = []
    for s, e in zip(idx[::2], idx[1::2]):
        if t[e - 1] - t[s] < 900:
            continue
        # CC current from 30 s to 5 min into the charge (the first window mean may be partly at rest); the CC phase
        # ends at the first later sample below 95 % of it
        dt = t[s:e] - t[s]
        early = (dt >= 30) & (dt <= 300)
        icc = float(np.median(i[s:e][early])) if early.sum() >= 2 else float(np.median(i[s + 1:s + 4]))
        cc_end = s + 1 + int(np.argmax(np.r_[i[s + 1:e] < 0.95 * icc, True]))
        if cc_end - s < 5:
            continue
        n_rest = 0
        while s - n_rest - 1 >= 0 and abs(i[s - n_rest - 1]) < 0.02 and n_rest < 200:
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
        out.append({'t0': t[s], 't1': t[e - 1], 'i_cc': icc, 'rest_s': float(t[s - 1] - t[s - n_rest]) if n_rest else 0.0, 'temp': float(temp[s:e].mean()), 'v_rest': v_rest,
                    'v_start': float(v[s]), 'v_cc_end': float(v[cc_end - 1]), 'r30': r30, 'q_total': float(q[-1]),
                    'q_cc': float(qc[-1]), 'dur': t[e - 1] - t[s], 'q_raw': onto(vc),
                    'q_irc': onto(vc - icc * r30) if np.isfinite(r30) else np.full(len(GRID), np.nan, np.float32),
                    'q_ircw': whole(v[s:e] - i[s:e] * r30, q) if np.isfinite(r30) else np.full(len(GRID), np.nan, np.float32)})
    return out


def nearest_cond(t1, et, ec, tol=300):
    '''EOC cycling condition of the run ending nearest to each charge end (-1 if none within tol seconds).'''
    if len(et) == 0:
        return np.full(len(t1), -1)
    o = np.argsort(et)
    et, ec = et[o], ec[o]
    j = np.clip(np.searchsorted(et, t1), 1, len(et) - 1) if len(et) > 1 else np.zeros(len(t1), int)
    j = np.where((len(et) > 1) & (np.abs(et[j - 1] - t1) < np.abs(et[j] - t1)), j - 1, j)
    return np.where(np.abs(et[j] - t1) < tol, ec[j], -1)


def align(seg_t1, eoc_t):
    '''Offset between the LOG_AGE clock and the EOC clock from charge end times (mode of pairwise differences).'''
    if len(seg_t1) == 0 or len(eoc_t) == 0:
        return np.nan, 0.0
    a, b = np.asarray(seg_t1[:200]), np.asarray(eoc_t[:200])
    d = np.round((b[None, :] - a[:, None]) / 60.0).ravel()
    vals, cnt = np.unique(d, return_counts=True)
    off = vals[np.argmax(cnt)] * 60.0
    hit = np.mean([np.min(np.abs(b - (x + off))) < 300 for x in seg_t1[:200]])
    return off, float(hit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/kit')
    ap.add_argument('--limit', type=int, default=0, help='stop after this many processed cells (smoke test)')
    args = ap.parse_args()
    subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', 'py7zr>=1.1'])
    import py7zr
    from py7zr import io as pio
    os.makedirs(args.out, exist_ok=True)
    root = os.path.dirname(glob.glob('/kaggle/input/**/cell_log_age.7z', recursive=True)[0])
    cells, cu = eoc_tables(root)
    info = {c['cell']: c for c in cells}
    cu.to_csv(os.path.join(args.out, 'cu.csv'), index=False)
    print(f'{len(cells)} cells, {len(cu)} check-ups', flush=True)
    tmp = '/kaggle/tmp/kit_la'
    os.makedirs(tmp, exist_ok=True)
    done, t0 = [], time.time()

    class Stop(Exception):
        pass

    def write_cells():
        pd.DataFrame([{k: v for k, v in c.items() if not k.startswith('_')} for c in cells]).merge(
            pd.DataFrame(done), on='cell', how='left').to_csv(os.path.join(args.out, 'cells.csv'), index=False)

    class Writer(pio.Py7zIO):
        def __init__(self, name):
            self.name, self.n = name, 0
            m = re.search(r'(P\d{3}_\d)', name)
            self.cell = m.group(1) if m else None
            self.keep = self.cell in info and info[self.cell]['age_type'] in (2, 3)
            self.path = os.path.join(tmp, os.path.basename(name))
            self.f = open(self.path, 'wb') if self.keep else None

        def write(self, b):
            if self.f:
                self.f.write(b)
            self.n += len(b)
            return len(b)

        def read(self, size=None):
            return b''

        def seek(self, offset, whence=0):
            return 0

        def flush(self):
            if self.f:
                self.f.flush()

        def size(self):
            return self.n

        def close(self):
            if not self.f:
                return
            self.f.close()
            self.f = None
            try:
                self.process()
            except Stop:
                raise
            except Exception as e:      # one bad file must not stop the run
                print(f'FAILED {self.cell}: {e!r}', flush=True)
                done.append({'cell': self.cell, 'error': repr(e)[:200]})
            if os.path.exists(self.path):
                os.remove(self.path)
            write_cells()
            if args.limit and len(done) >= args.limit:
                raise Stop

        def process(self):
            d = pd.read_csv(self.path, sep=';', usecols=['timestamp_s', 'v_raw_V', 'i_raw_A', 't_cell_degC'],
                            dtype={'v_raw_V': np.float32, 'i_raw_A': np.float32, 't_cell_degC': np.float32})
            os.remove(self.path)
            d = d.dropna()
            segs = segments(d.timestamp_s.values, d.v_raw_V.values.astype(float), d.i_raw_A.values.astype(float),
                            d.t_cell_degC.values.astype(float))
            c = info[self.cell]
            et, ec = c['_eoc_chg']
            off, hit = align(np.array([s['t1'] for s in segs]), et[ec == 1])
            scal = pd.DataFrame([{k: v for k, v in s.items() if k not in ('q_raw', 'q_irc', 'q_ircw')} for s in segs])
            if len(scal):
                scal['t0'] += off
                scal['t1'] += off
                # EOC condition of each charge (1 regular operation, 2 check-up, 0 other; -1 unmatched): check-up
                # charges must not be used as inputs for the check-up label
                scal['cond'] = nearest_cond(scal.t1.values, et, ec)
            keys = ['t0', 't1', 'i_cc', 'rest_s', 'temp', 'v_rest', 'v_start', 'v_cc_end', 'r30', 'q_total', 'q_cc', 'dur',
                    'cond']
            np.savez_compressed(os.path.join(args.out, f'{self.cell}.npz'), grid=GRID,
                                q_raw=np.array([s['q_raw'] for s in segs]).reshape(-1, len(GRID)),
                                q_irc=np.array([s['q_irc'] for s in segs]).reshape(-1, len(GRID)),
                                q_ircw=np.array([s['q_ircw'] for s in segs]).reshape(-1, len(GRID)),
                                **{k: scal[k].values if k in scal else np.zeros(0) for k in keys})
            done.append({'cell': self.cell, 'n_rows': len(d), 'n_charges': len(segs),
                         'offset_s': off, 'align_hit': hit,
                         'n_regular': int((scal.cond == 1).sum()) if len(scal) else 0,
                         'n_checkup_chg': int((scal.cond == 2).sum()) if len(scal) else 0,
                         'r30_med_mOhm': float(np.nanmedian(scal.r30) * 1000) if len(scal) else np.nan,
                         'r30_finite': float(np.isfinite(scal.r30[scal.cond == 1]).mean()) if len(scal) else np.nan,
                         'rest_s_med': float(np.median(scal.rest_s[scal.cond == 1])) if len(scal) else np.nan})
            print(f'[{len(done)}] {self.cell} {os.path.basename(self.name)}: {len(d)} rows, {len(segs)} charges '
                  f'(EOC {c["n_eoc_chg"]}; matched regular {done[-1]["n_regular"]}, CU {done[-1]["n_checkup_chg"]}), offset {off:.0f} s, aligned {hit:.2f}, R30 {done[-1]["r30_med_mOhm"]:.1f} '
                  f'mOhm (finite {done[-1]["r30_finite"]:.2f}, rest {done[-1]["rest_s_med"]:.0f} s), {time.time() - t0:.0f} s',
                  flush=True)

    class Factory(pio.WriterFactory):
        def create(self, filename):
            return Writer(filename)

    try:
        with py7zr.SevenZipFile(os.path.join(root, 'cell_log_age.7z')) as z:
            z.extractall(factory=Factory())
    except Stop:
        print('stopped after --limit cells')
    write_cells()
    offs = pd.DataFrame(done).get('offset_s', pd.Series(dtype=float)).dropna()
    print('clock offsets (s):', offs.value_counts().head(5).to_dict(), flush=True)
    print(f'done: {len(done)} cells in {(time.time() - t0) / 60:.0f} min', flush=True)


if __name__ == '__main__':
    main()
