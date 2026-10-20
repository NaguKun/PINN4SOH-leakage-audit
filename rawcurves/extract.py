'''
Extract per-cycle charging curves from the raw XJTU and TJU data (run inside a Kaggle kernel).

For each cycle: the constant-current (CC) part of the charge, from the start of charging until the voltage first reaches
its maximum, gives the charged capacity Q as a function of voltage V. Q(V) is interpolated on a fixed voltage grid that
the cycles of the group cover (one grid per XJTU batch and per TJU dataset), taken relative to its value at the lowest
grid voltage (so it does not depend on where the charge started), and divided by the nominal capacity. The label is the discharge capacity of the same
cycle divided by the nominal capacity (SOH). Only data of the cycle itself is used, so the representation is causal.

Output: <out>/<dataset>/<battery>.npz with
  qv     (n_cycles, G)  Q(V) / nominal on the voltage grid
  soh    (n_cycles,)    discharge capacity / nominal
  cycle  (n_cycles,)    cycle number in the raw file
  qc     (n_cycles,)    total charged capacity / nominal (CC + CV)
  tcc    (n_cycles,)    duration of the CC charge in minutes
and <out>/<dataset>/meta.json with the grid and per-battery counts.
'''
import glob
import io
import json
import os
import sys
import zipfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

G = 128                      # voltage grid points
OUT = sys.argv[1] if len(sys.argv) > 1 else '/kaggle/working/curves'


def cc_segment(t_min, v, i, merge_rests=False):
    '''
    Charging samples (I > 0) from the start of the charge until V first reaches its maximum (CC phase).
    merge_rests: take all charging samples before the first discharge, so that multi-step charge protocols with
    short rests between steps (MIT/Severson) are not cut at the first rest.
    '''
    dv = np.gradient(v)
    if np.mean(i[dv > 0]) < 0:              # some cyclers record charging current as negative
        i = -i
    ch = i > 0.02 * np.abs(i).max()
    if ch.sum() < 10:
        return None
    idx = np.flatnonzero(ch)
    if merge_rests:
        dis = np.flatnonzero(i < -0.02 * np.abs(i).max())
        first_dis = dis[dis > idx[0]][0] if (dis > idx[0]).any() else len(i)
        idx = idx[idx < first_dis]
    else:                                     # first contiguous charging block
        br = np.flatnonzero(np.diff(idx) > 1)
        idx = idx[:br[0] + 1] if len(br) else idx
    tt, vv, ii = t_min[idx], v[idx], i[idx]
    q = np.concatenate([[0], np.cumsum(0.5 * (ii[1:] + ii[:-1]) * np.diff(tt) / 60.0)])   # Ah (I in A, t in min)
    qc_total = q[-1]
    k = int(np.argmax(vv >= vv.max() - 0.005))   # end of CC: first time V comes within 5 mV of its maximum
    vv, q, tt = vv[:k + 1], q[:k + 1], tt[:k + 1]
    if len(vv) < 10:
        return None
    vv = np.maximum.accumulate(vv)           # small voltage noise must not break monotonicity
    vv, keep = np.unique(vv, return_index=True)
    return {'v': vv, 'q': q[keep], 'qc': qc_total, 'tcc': tt[-1] - tt[0], 'v0': vv[0], 'v1': vv[-1]}


# ------------------------------------------------------------------------------------------------- XJTU
def xjtu_battery(path):
    import scipy.io
    m = scipy.io.loadmat(path, simplify_cells=True)
    data, summ = m['data'], m['summary']
    dcap = np.asarray(summ['discharge_capacity_Ah'], float)
    segs, soh, cyc = [], [], []
    for c, cyc_d in enumerate(data):
        t = np.asarray(cyc_d['relative_time_min'], float)
        v = np.asarray(cyc_d['voltage_V'], float)
        i = np.asarray(cyc_d['current_A'], float)
        s = cc_segment(t, v, i)
        if s is None or c >= len(dcap):
            continue
        segs.append(s); soh.append(dcap[c] / 2.0); cyc.append(c + 1)
    return os.path.basename(path)[:-4], segs, np.array(soh), np.array(cyc)


# -------------------------------------------------------------------------------------------------- TJU
TJU_NOMINAL = {'Dataset_1_NCA_battery': 3.5, 'Dataset_2_NCM_battery': 3.5, 'Dataset_3_NCM_NCA_battery': 2.5}


def tju_battery(args):
    zpath, name = args
    with zipfile.ZipFile(zpath) as z:
        d = pd.read_csv(io.BytesIO(z.read(name)))
    nominal = TJU_NOMINAL[name.split('/')[0]]
    segs, soh, cyc = [], [], []
    for c, g in d.groupby('cycle number', sort=True):
        t = g['time/s'].values / 60.0
        i = g['<I>/mA'].values / 1000.0
        s = cc_segment(t, g['Ecell/V'].values, i)
        qd = g['Q discharge/mA.h'].values
        if s is None or qd.max() <= 0:
            continue
        segs.append(s); soh.append(qd.max() / 1000.0 / nominal); cyc.append(int(c))
    return os.path.basename(name)[:-4], segs, np.array(soh), np.array(cyc), nominal


def download(url, dst, size, attempts=20):
    '''Download with resume (HTTP Range); Zenodo connections sometimes drop mid-transfer.'''
    for _ in range(attempts):
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        if have >= size:
            return
        req = urllib.request.Request(url, headers={'Range': f'bytes={have}-'})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dst, 'ab') as out:
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk:
                        break
                    out.write(chunk)
        except Exception as e:
            print('download interrupted at', os.path.getsize(dst), 'bytes:', repr(e)[:120], flush=True)
    if os.path.getsize(dst) < size:
        raise RuntimeError(f'download failed: {dst}')


# --------------------------------------------------------------------------------------------- assembly
def grid_for(all_segs):
    '''Grid covered by most cycles of every battery: from the largest per-battery median start voltage to the smallest
    per-battery median CC end voltage (a dataset-wide percentile would drop batteries with a different charge protocol).'''
    lo = max(np.median([s['v0'] for s in segs]) for segs in all_segs if segs) + 0.005
    hi = min(np.median([s['v1'] for s in segs]) for segs in all_segs if segs) - 0.005
    return np.linspace(lo, hi, G)


def write_dataset(ds, batteries, nominal_of):
    out = os.path.join(OUT, ds)
    os.makedirs(out, exist_ok=True)
    grid = grid_for([b[1] for b in batteries])
    meta = {'grid': [float(grid[0]), float(grid[-1]), G], 'batteries': {}}
    for name, segs, soh, cyc in batteries:
        nominal = nominal_of(name)
        rows, keep = [], []
        for j, s in enumerate(segs):
            if s['v0'] > grid[0] or s['v1'] < grid[-1]:
                continue                      # this cycle does not cover the grid
            q = np.interp(grid, s['v'], s['q'])
            rows.append((q - q[0]) / nominal)
            keep.append(j)
        keep = np.array(keep, int)
        np.savez_compressed(os.path.join(out, name + '.npz'), qv=np.array(rows, np.float32), soh=soh[keep].astype(np.float32),
                            cycle=cyc[keep], qc=np.array([segs[j]['qc'] / nominal for j in keep], np.float32),
                            tcc=np.array([segs[j]['tcc'] for j in keep], np.float32), v_grid=grid.astype(np.float32))
        meta['batteries'][name] = {'cycles_raw': int(len(segs)), 'cycles_kept': int(len(keep)),
                                   'soh_first': float(soh[keep][0]) if len(keep) else None,
                                   'soh_last': float(soh[keep][-1]) if len(keep) else None}
    with open(os.path.join(out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print(ds, 'grid', meta['grid'], 'batteries', len(batteries),
          'cycles kept', sum(b['cycles_kept'] for b in meta['batteries'].values()), flush=True)


def main():
    workers = os.cpu_count()
    # XJTU from the attached Kaggle dataset
    paths = sorted(glob.glob('/kaggle/input/**/XJTU battery dataset/Batch-*/*.mat', recursive=True))
    print('XJTU files', len(paths), flush=True)
    with ProcessPoolExecutor(workers) as ex:
        xj = list(ex.map(xjtu_battery, paths))
    for batch in sorted({b[0].split('_battery')[0] for b in xj}):
        write_dataset(f'XJTU/{batch}', [b for b in xj if b[0].split('_battery')[0] == batch], lambda name: 2.0)

    # TJU from Zenodo
    os.makedirs('/kaggle/working/tju_zip', exist_ok=True)
    rec = json.loads(urllib.request.urlopen('https://zenodo.org/api/records/6405084', timeout=60).read())
    tj = []
    for f in rec['files']:
        if not f['key'].startswith('Dataset_'):
            continue
        dst = '/kaggle/working/tju_zip/' + f['key']
        download(f['links']['self'], dst, f['size'])
        names = [n for n in zipfile.ZipFile(dst).namelist() if n.endswith('.csv')]
        print(f['key'], len(names), 'batteries', flush=True)
        with ProcessPoolExecutor(workers) as ex:
            tj += [(f['key'][:-4], r) for r in ex.map(tju_battery, [(dst, n) for n in names])]
        os.remove(dst)
        rows = [(r[0], r[1], r[2], r[3]) for k, r in tj if k == f['key'][:-4]]
        write_dataset('TJU/' + f['key'][:-4], rows, lambda name, n=TJU_NOMINAL[f['key'][:-4]]: n)


if __name__ == '__main__':
    main()
