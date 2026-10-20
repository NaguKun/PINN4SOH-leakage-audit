'''
Extract per-cycle CC-charge Q(V) curves from the raw HUST (.pkl per cell) and MIT/Severson (.mat batch files) data,
inside a Kaggle kernel with both datasets attached. Same representation and output format as rawcurves/extract.py.

HUST: obj[cell]['data'][cycle] is a DataFrame (Status, Current (mA), Voltage (V), Capacity (mAh), Time (s));
      label = obj[cell]['dq'][cycle] (discharge capacity, mAh) / 1100.
MIT:  batch['cycles'][cell] holds per-cycle I (A), V (V), t (min); label = summary QDischarge (Ah) / 1.1.
      Cells are written as <batch>_cell-<j> (j = position in the .mat file); they are matched to the preprocessed
      file names afterwards by comparing capacity sequences (rawcurves/match_mit.py), because the preprocessed
      MIT files drop some cells and the numbering is not documented.
'''
import glob
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from extract import cc_segment, write_dataset

OUT = sys.argv[1] if len(sys.argv) > 1 else '/kaggle/working/curves'


def hust_cell(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    name = list(obj)[0]
    d = obj[name]
    segs, soh, cyc = [], [], []
    for c in sorted(d['data']):
        df = d['data'][c]
        s = cc_segment(df['Time (s)'].values / 60.0, df['Voltage (V)'].values, df['Current (mA)'].values / 1000.0)
        if s is None or c not in d['dq']:
            continue
        segs.append(s); soh.append(float(d['dq'][c]) / 1100.0); cyc.append(int(c))
    return name, segs, np.array(soh), np.array(cyc)


def mit_cell(args):
    import h5py
    path, j = args
    batch = os.path.basename(path)[:10]
    with h5py.File(path, 'r') as f:
        b = f['batch']
        cycles = f[b['cycles'][j, 0]]
        qd = np.array(f[b['summary'][j, 0]]['QDischarge']).ravel()
        n = cycles['I'].shape[0]
        segs, soh, cyc = [], [], []
        for c in range(n):
            I = np.array(f[cycles['I'][c, 0]]).ravel()
            V = np.array(f[cycles['V'][c, 0]]).ravel()
            t = np.array(f[cycles['t'][c, 0]]).ravel()
            if len(I) < 20 or c >= len(qd) or not np.isfinite(qd[c]) or qd[c] <= 0:
                continue
            s = cc_segment(t, V, I, merge_rests=True)
            if s is None:
                continue
            segs.append(s); soh.append(qd[c] / 1.1); cyc.append(c + 1)
    return f'{batch}_cell-{j + 1}', segs, np.array(soh), np.array(cyc)


def main():
    workers = os.cpu_count()
    if os.environ.get('SKIP_HUST') != '1':
        hp = sorted(glob.glob('/kaggle/input/**/our_data/*.pkl', recursive=True))
        print('HUST cells', len(hp), flush=True)
        with ProcessPoolExecutor(workers) as ex:
            hu = list(ex.map(hust_cell, hp))
        write_dataset('HUST', hu, lambda name: 1.1)      # charged capacity in Ah / 1.1 Ah nominal (labels already SOH)
    mp = sorted(glob.glob('/kaggle/input/**/*batchdata*.mat', recursive=True))
    import h5py
    jobs = []
    for p in mp:
        with h5py.File(p, 'r') as f:
            jobs += [(p, j) for j in range(f['batch']['summary'].shape[0])]
    print('MIT cells', len(jobs), flush=True)
    with ProcessPoolExecutor(workers) as ex:
        mi = list(ex.map(mit_cell, jobs))
    write_dataset('MIT', mi, lambda name: 1.1)


if __name__ == '__main__':
    main()
