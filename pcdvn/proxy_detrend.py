'''
Comparators for the label-proxy correlation of pcdvn/proxy_corr.py (review item 12): same cells, same label filter and
same proxy (charge over the dataset's voltage grid, full CC curve), and per cell
  r_q      Pearson r between the grid charge and SOH (the existing statistic)
  r_cyc    Pearson r between minus the cycle index and SOH (any monotone fade correlates with time)
  r_diff   r between first differences of the grid charge and of SOH (cycle-to-cycle changes)
  r_res    r between the residuals of the grid charge and of SOH from a per-cell cubic polynomial in the cycle index
           (what is left after removing a smooth ageing trend from both)
One row per dataset: number of cells and cycles, median and quartiles of each statistic over cells.
  python pcdvn/proxy_detrend.py data/curves /tmp/bl_curves results/proxy_detrend
  python pcdvn/proxy_detrend.py --curves data/curves --bl_root /kaggle/tmp/bl_curves --out results/proxy_detrend
A missing BatteryLife root is skipped (benchmark datasets only).
'''
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stitch import label_filter
from proxy_corr import SKIP, cells

DEG = 3


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan


def detrend(x, c):
    z = (c - c.mean()) / (c.std() + 1e-12)
    return x - np.polyval(np.polyfit(z, x, DEG), z)


def main(ours, bl, out):
    os.makedirs(out, exist_ok=True)
    rows = []
    for root, tag in ((ours, ''), (bl, 'BatteryLife ')):
        if not os.path.isdir(root):
            print('skipped (not found):', root)
            continue
        for ds, f in cells(root):
            if any(s in ds.lower() for s in SKIP) or (tag and ds in ('HUST', 'MATR', 'Tongji')):
                continue
            d = np.load(f)
            soh = d['soh'].astype(float)
            ok = label_filter(soh)
            if ok.sum() < 20 or np.std(soh[ok]) < 1e-3:
                continue
            q = (d['qv'][ok, -1] - d['qv'][ok, 0]).astype(float)
            y = soh[ok]
            c = d['cycle'][ok].astype(float) if 'cycle' in d.files else np.arange(ok.sum(), dtype=float)
            rows.append({'dataset': tag + ds, 'cell': os.path.basename(f)[:-4], 'cycles': int(ok.sum()),
                         'r_q': corr(q, y), 'r_cyc': corr(-c, y), 'r_diff': corr(np.diff(q), np.diff(y)),
                         'r_res': corr(detrend(q, c), detrend(y, c))})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'per_cell.csv'), index=False)
    agg = {'cells': ('r_q', 'size'), 'cycles': ('cycles', 'sum')}
    for k in ('r_q', 'r_cyc', 'r_diff', 'r_res'):
        agg[k + '_median'] = (k, 'median')
        agg[k + '_q25'] = (k, lambda x: x.quantile(0.25))
        agg[k + '_q75'] = (k, lambda x: x.quantile(0.75))
    agg['frac_q_gt_cyc'] = ('gain', 'mean')
    df['gain'] = df.r_q > df.r_cyc
    s = df.groupby('dataset').agg(**agg)
    s.to_csv(os.path.join(out, 'summary.csv'))
    pd.set_option('display.width', 250)
    print(s[[c for c in s if c.endswith('median') or c in ('cells', 'frac_q_gt_cyc')]].round(3).to_string())


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('pos', nargs='*', help='curves bl_root out (positional form)')
    ap.add_argument('--curves', default='data/curves')
    ap.add_argument('--bl_root', default='/kaggle/tmp/bl_curves')
    ap.add_argument('--out', default='results/proxy_detrend')
    a = ap.parse_args()
    main(*(a.pos + [a.curves, a.bl_root, a.out][len(a.pos):]))
