'''
Extract per-cycle CC-charge Q(V) curves from the BatteryLife processed collection (Zenodo record 19688272,
CC-BY-4.0; one pickle per cell with per-cycle current / voltage / charge and discharge capacity / time), inside a
Kaggle kernel with internet. Datasets are downloaded one at a time, processed and deleted.

Per cell: only cells cycled over the full SOC range (SOC_interval [0, 1]) are kept; for each cycle the CC part of the
charge (rests between charge steps merged, see extract.cc_segment) gives Q(V), interpolated on a per-dataset voltage
grid and taken relative to its lower end; label = maximum discharge capacity of the cycle / nominal capacity.
The per-dataset grid runs from the 90th percentile of the cells' median CC start voltage to the 10th percentile of
their median CC end voltage, so that a few atypical cells do not narrow it; cycles that do not cover it are dropped.
Output: <out>/<DATASET>/<cell>.npz (qv, soh, cycle, qc, tcc, v_grid) and <out>/<DATASET>/meta.json.
'''
import glob
import json
import os
import pickle
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from extract import cc_segment, G, download

RECORD = 'https://zenodo.org/api/records/19688272'
OUT = sys.argv[1] if len(sys.argv) > 1 else '/kaggle/working/bl_curves'
TMP = '/kaggle/tmp_bl'
SKIP = ('Na', 'Zn', 'NA-ion', 'ZN-ion')


def cell_segments(path):
    with open(path, 'rb') as f:
        d = pickle.load(f)
    soc = d.get('SOC_interval') or [0, 1]
    nominal = d.get('nominal_capacity_in_Ah')
    if not nominal or abs(soc[0]) > 1e-6 or abs(soc[1] - 1) > 1e-6:
        return None
    segs, soh, cyc = [], [], []
    for c in d['cycle_data']:
        I = np.asarray(c['current_in_A'], float)
        V = np.asarray(c['voltage_in_V'], float)
        t = np.asarray(c['time_in_s'], float) / 60.0
        qd = np.asarray(c['discharge_capacity_in_Ah'], float)
        if len(I) < 20 or not np.isfinite(qd).any() or np.nanmax(qd) <= 0:
            continue
        try:
            s = cc_segment(t, V, I, merge_rests=True)
        except Exception:
            s = None
        if s is None:
            continue
        segs.append(s); soh.append(np.nanmax(qd) / nominal); cyc.append(int(c.get('cycle_number', len(cyc) + 1)))
    meta = {k: d.get(k) for k in ('cell_id', 'cathode_material', 'anode_material', 'form_factor', 'nominal_capacity_in_Ah',
                                  'max_voltage_limit_in_V', 'min_voltage_limit_in_V')}
    meta['charge_protocol'] = str(d.get('charge_protocol'))[:300]
    return os.path.basename(path)[:-4], segs, np.array(soh), np.array(cyc), nominal, meta


def write(ds, cells):
    cells = [c for c in cells if c is not None and len(c[1]) >= 10]
    if not cells:
        print(ds, 'no usable cells', flush=True)
        return
    med0 = [np.median([s['v0'] for s in c[1]]) for c in cells]
    med1 = [np.median([s['v1'] for s in c[1]]) for c in cells]
    lo, hi = np.percentile(med0, 90) + 0.005, np.percentile(med1, 10) - 0.005
    if hi - lo < 0.2:
        print(ds, f'grid too narrow ({lo:.3f}-{hi:.3f}), skipped', flush=True)
        return
    grid = np.linspace(lo, hi, G)
    out = os.path.join(OUT, ds)
    os.makedirs(out, exist_ok=True)
    meta = {'grid': [float(lo), float(hi), G], 'cells': {}}
    for name, segs, soh, cyc, nominal, m in cells:
        keep = [j for j, s in enumerate(segs) if s['v0'] <= grid[0] and s['v1'] >= grid[-1]]
        if len(keep) < 10:
            continue
        rows = []
        for j in keep:
            q = np.interp(grid, segs[j]['v'], segs[j]['q'])
            rows.append((q - q[0]) / nominal)
        keep = np.array(keep)
        np.savez_compressed(os.path.join(out, name + '.npz'), qv=np.array(rows, np.float32), soh=soh[keep].astype(np.float32),
                            cycle=cyc[keep], qc=np.array([segs[j]['qc'] / nominal for j in keep], np.float32),
                            tcc=np.array([segs[j]['tcc'] for j in keep], np.float32), v_grid=grid.astype(np.float32))
        meta['cells'][name] = {**m, 'cycles_raw': int(len(segs)), 'cycles_kept': int(len(keep))}
    with open(os.path.join(out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1, default=str)
    print(ds, f'grid {lo:.3f}-{hi:.3f} V, cells {len(meta["cells"])}, cycles',
          sum(c['cycles_kept'] for c in meta['cells'].values()), flush=True)


def main():
    rec = json.loads(urllib.request.urlopen(RECORD, timeout=60).read())
    files = sorted(rec['files'], key=lambda f: f['size'])
    print([(f['key'], round(f['size'] / 1e9, 2)) for f in files], flush=True)
    os.makedirs(TMP, exist_ok=True)
    for f in files:
        key = f['key']
        if not key.endswith('.zip') or any(key.startswith(s) for s in SKIP):
            continue
        ds = key[:-4]
        dst = os.path.join(TMP, key)
        try:
            download(f['links']['self'], dst, f['size'])
            with zipfile.ZipFile(dst) as z:
                z.extractall(os.path.join(TMP, ds))
        except Exception as e:
            print(ds, 'download/unzip failed:', repr(e)[:200], flush=True)
            shutil.rmtree(os.path.join(TMP, ds), ignore_errors=True)
            if os.path.exists(dst):
                os.remove(dst)
            continue
        os.remove(dst)
        pkls = sorted(glob.glob(os.path.join(TMP, ds, '**', '*.pkl'), recursive=True))
        print(ds, len(pkls), 'cell files', flush=True)
        with ProcessPoolExecutor(os.cpu_count()) as ex:
            cells = list(ex.map(cell_segments, pkls))
        write(ds, cells)
        shutil.rmtree(os.path.join(TMP, ds), ignore_errors=True)


if __name__ == '__main__':
    main()
