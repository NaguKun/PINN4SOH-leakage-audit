'''
Rest-anchored stitching on the NASA randomized-usage cells: increments of the near-equilibrium charge curve from the
voltage at the end of the rests before and after each random-walk step (rawcurves/extract_nasa_rw.py, "rest pairs").

Each step between two rests moves the cell from one near-OCV point to another and transfers a known charge, whatever
its current. At each reference capacity test, the pairs of the previous `window` steps (causal) are deconvolved into a
charge density per OCV bin, x_j >= 0, by non-negative least squares on sum_j overlap(i, j) x_j = |dq_i| with a small
second-difference smoothness penalty. Its integral over the grid is a stitched near-OCV charge, a proxy that does not
depend on the charging current. Charges and discharges are both used.

Estimators (gradient boosting, leave one cell out, as in pcdvn/stitch_nasa.py, whose estimators are re-run here):
  ocv        thr + last charge + rest-anchored density (binned) + its integral + fit residual
  ocv+R      ocv + running resistance estimate
  ocv-lin    linear map of the integral alone
  python pcdvn/stitch_nasa_ocv.py --data data/nasa_rw --out results/stitch_nasa_ocv
'''
import glob
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(__file__))
import stitch_nasa as sn

STEP = 0.01
NB_OCV = 8
WINDOW = 1000
SMOOTH = 0.05


def ocv_grid(files):
    '''Label-free OCV grid of a group: 5th to 95th percentile of the rest voltages.'''
    v = np.concatenate([np.r_[dict(np.load(f))['pair_v0'], dict(np.load(f))['pair_v1']] for f in files])
    lo, hi = np.percentile(v, 5), np.percentile(v, 95)
    return np.round(np.arange(lo, hi + 1e-9, STEP), 4)


def density(v0, v1, dq, grid):
    '''NNLS deconvolution of pair charges into a charge density per grid bin (Ah/V) and the relative residual.'''
    a, b = np.minimum(v0, v1), np.maximum(v0, v1)
    keep = (b - a) >= 0.005
    a, b, y = a[keep], b[keep], np.abs(dq[keep])
    if len(y) < 30:
        return None, np.nan
    lo, hi = grid[:-1], grid[1:]
    A = np.clip(np.minimum(b[:, None], hi[None]) - np.maximum(a[:, None], lo[None]), 0, None)
    covered = A.sum(0) > 0
    A = A[:, covered]
    n = A.shape[1]
    D = np.diff(np.eye(n), 2, axis=0) * SMOOTH * np.sqrt(len(y)) * STEP
    x_c, _ = nnls(np.vstack([A, D]), np.r_[y, np.zeros(len(D))], maxiter=50 * n)
    x = np.full(len(grid) - 1, np.nan)
    x[covered] = x_c
    res = np.sqrt(np.mean((A @ x_c - y) ** 2)) / max(np.mean(y), 1e-9)
    return x, res


def ocv_features(d, t_ref, grid):
    m = d['pair_t'] < t_ref
    idx = np.flatnonzero(m)[-WINDOW:]
    x, res = density(d['pair_v0'][idx], d['pair_v1'][idx], d['pair_dq'][idx], grid) if len(idx) else (None, np.nan)
    if x is None:
        return np.full(NB_OCV + 2, np.nan)
    e = np.linspace(0, len(x), NB_OCV + 1).round().astype(int)
    xb = [np.nanmean(x[a:b]) if np.isfinite(x[a:b]).any() else np.nan for a, b in zip(e[:-1], e[1:])]
    total = np.nansum(x) * STEP if np.isfinite(x).mean() > 0.9 else np.nan
    return np.r_[xb, total, res]


def main(root, out):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(root, 'RW*.npz')))
    wf = [f for f in files if os.path.basename(f)[:-4] in sn.WALK]
    tf = [f for f in files if os.path.basename(f)[:-4] not in sn.WALK]
    gw, order = sn.group_grids(wf, True)
    keep = [i for i, g in enumerate(gw) if g is not None]
    sn.LEVELS = [order[i] for i in keep]
    gw = [gw[i] for i in keep]
    gt, _ = sn.group_grids(tf, False)
    giw, git = sn.ir_grid(wf), sn.ir_grid(tf)
    ow, ot = ocv_grid(wf), ocv_grid(tf)
    print('OCV grids: walk', ow[0], ow[-1], '| topup', ot[0], ot[-1], flush=True)
    for name, fl, walk, grids, gir, gocv in (('walk', wf, True, gw, giw, ow), ('topup', tf, False, gt, git, ot)):
        rows = []
        for f in fl:
            d = dict(np.load(f))
            rs = sn.cell_rows(f, walk, grids, gir)
            for row, t_ref in zip(rs, [t for t in d['ref_t']][-len(rs):]):
                row['ocv'] = ocv_features(d, t_ref, gocv)
            rows += rs
            print(name, os.path.basename(f), 'pairs', len(d['pair_t']), 'refs', len(rs), flush=True)
        evaluate(rows, out, name)


def evaluate(rows, out, group):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from scipy.stats import wilcoxon
    df = pd.DataFrame(rows)
    X = {'thr': lambda s: np.c_[s.thr, s.hours],
         'current': lambda s: np.c_[s.thr, s.hours, np.stack(s['last'])],
         'hist': lambda s: np.c_[s.thr, s.hours, np.stack(s['last']), np.stack(s['hist'])],
         'stitch': lambda s: np.c_[s.thr, s.hours, np.stack(s['last']), np.stack(s['mem'])],
         'stitch-ir': lambda s: np.c_[s.thr, s.hours, np.stack(s['last']), np.stack(s['mem_ir'])],
         'current+R': lambda s: np.c_[s.thr, s.hours, np.stack(s['last']), s.R],
         'ocv': lambda s: np.c_[s.thr, s.hours, np.stack(s['last']), np.stack(s['ocv'])],
         'ocv+R': lambda s: np.c_[s.thr, s.hours, np.stack(s['last']), np.stack(s['ocv']), s.R]}
    res = []
    for c in sorted(df.cell.unique()):
        tr, te = df[df.cell != c], df[df.cell == c]
        p = {}
        for m, f in X.items():
            xtr, xte = f(tr).astype(float), f(te).astype(float)
            keep = [j for j in range(xtr.shape[1]) if len(np.unique(xtr[np.isfinite(xtr[:, j]), j])) > 1]
            gb = HistGradientBoostingRegressor(max_iter=200, min_samples_leaf=5, random_state=0)
            p[m] = gb.fit(xtr[:, keep], tr.soh).predict(xte[:, keep])
        tot_tr = np.stack(tr['ocv'])[:, NB_OCV]
        tot_te = np.stack(te['ocv'])[:, NB_OCV]
        ok = np.isfinite(tot_tr)
        if ok.sum() > 10:
            a, b = np.polyfit(tot_tr[ok], tr.soh[ok], 1)
            p['ocv-lin'] = np.where(np.isfinite(tot_te), a * tot_te + b, np.nan)
        for m, v in p.items():
            e = v - te.soh.values
            res.append({'group': group, 'cell': c, 'method': m, 'n_ref': len(te),
                        'coverage': float(np.isfinite(e).mean()), 'RMSE': float(np.sqrt(np.nanmean(e ** 2)))})
    r = pd.DataFrame(res)
    r.to_csv(os.path.join(out, f'{group}.csv'), index=False)
    t = r.pivot_table(index='cell', columns='method', values='RMSE') * 100
    print(f'\n=== {group}: RMSE x100 per held-out cell')
    print(t.round(2).to_string())
    print('mean:', t.mean().round(2).to_dict())
    for a, ref in [('ocv', 'current'), ('ocv', 'hist'), ('ocv', 'stitch-ir'), ('ocv+R', 'current+R'),
                   ('stitch-ir', 'current'), ('stitch-ir', 'hist')]:
        if a in t and ref in t:
            pv = wilcoxon(t[a], t[ref]).pvalue if len(t) > 5 else float('nan')
            print(f'{a} vs {ref}: better in {(t[a] < t[ref]).sum()}/{len(t)} cells, ratio of means '
                  f'{t[a].mean() / t[ref].mean():.2f}, Wilcoxon p={pv:.2g}', flush=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/nasa_rw')
    ap.add_argument('--out', default='results/stitch_nasa_ocv')
    a = ap.parse_args()
    main(a.data, a.out)
