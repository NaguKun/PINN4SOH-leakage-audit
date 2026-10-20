'''
Label proxy across datasets: for every cell, the Pearson correlation over cycles between the charge accumulated over
the dataset's voltage grid (full CC curve on the grid) and the SOH label, after the label sanity filter. One row per
dataset with the number of cells and cycles and the median / quartiles of the within-cell correlation.
  python pcdvn/proxy_corr.py data/curves /tmp/bl_curves results/proxy_corr.csv
'''
import glob
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from stitch import label_filter

SKIP = ('zn', 'na-')


def cells(root):
    for f in sorted(glob.glob(os.path.join(root, '**', '*.npz'), recursive=True)):
        rel = os.path.relpath(f, root).split(os.sep)
        yield rel[0], f


def main(ours, bl, out):
    rows = []
    for root, tag in ((ours, ''), (bl, 'BatteryLife ')):
        for ds, f in cells(root):
            if any(s in ds.lower() for s in SKIP) or (tag and ds in ('HUST', 'MATR', 'Tongji')):
                continue                       # BatteryLife copies of HUST, MIT (MATR) and TJU (Tongji) are not repeated
            d = np.load(f)
            soh = d['soh'].astype(float)
            ok = label_filter(soh)
            if ok.sum() < 20 or np.std(soh[ok]) < 1e-3:
                continue
            q = (d['qv'][ok, -1] - d['qv'][ok, 0]).astype(float)
            rows.append({'dataset': tag + ds, 'cycles': int(ok.sum()), 'r': np.corrcoef(q, soh[ok])[0, 1]})
    df = pd.DataFrame(rows)
    s = df.groupby('dataset').agg(cells=('r', 'size'), cycles=('cycles', 'sum'), r_median=('r', 'median'),
                                  r_q25=('r', lambda x: x.quantile(0.25)), r_q75=('r', lambda x: x.quantile(0.75)))
    s.to_csv(out)
    print(s.round(3).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:4])
