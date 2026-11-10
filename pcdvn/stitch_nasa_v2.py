'''
NASA Randomized Battery Usage, stitching on real partial charges: re-analysis for the paper-1 review (items 1, 3, 5, 13).
pcdvn/stitch_nasa.py and pcdvn/stitch_nasa_ocv.py are not modified; their feature code (cell_rows, ocv_features, grids)
and gradient-boosting settings are imported and reused unchanged, so every difference is attributable to the points below.

  (i)   Fold-wise grids ("fold" mode, the main result). Every label-free preprocessing step that the original scripts did
        once per group from ALL its cells (charge grids per current level, IR-corrected grid, OCV grid of the rest
        voltages, and the OCV-SOC map below) is recomputed inside each leave-one-cell-out fold from the training cells
        only. The original transductive setting ("group" mode: the same from all cells of the group) is re-run in the
        same job, so the effect of the grid alone is visible on the same sklearn version.
  (ii)  The plain stitched memory ('stitch') is reported next to the IR-corrected ('stitch-ir') and rest-anchored ('ocv')
        estimators.
  (iii) Information-matched controls for the rest-anchored estimator, which uses the WINDOW = 1000 most recent rest
        pairs (charge and discharge steps between two rests):
          dqdocv      classic coulomb counting between rests mapped through an OCV curve (Delta Q / Delta OCV,
                      cf. Plett 2011): s(V) is the normalised cumulative charge of the training cells' OCV curve on the
                      OCV grid (NNLS density of each training cell's FIRST 1000 rest pairs, i.e. an early-life,
                      label-free OCV-SOC map, averaged over training cells); for the same pairs as 'ocv', with both rest
                      voltages on the grid and |s(v1) - s(v0)| >= DS_MIN, the capacity over the grid is the least-squares
                      slope through the origin C = sum(dq ds) / sum(ds^2) (>= 30 pairs, else missing). GB on
                      thr + last charge + C.
          dqdocv-lin  linear map of C alone (the classic method with a 2-coefficient calibration), cf. 'ocv-lin'
          hist-w      'hist' given the same time window as 'ocv': mean features of all charges since the oldest of the
                      1000 pairs (at least the previous 10, as in 'hist'; the last charge excluded, as in 'hist')
          pairstat    thr + last charge + plain aggregates of the same 1000 pairs, charge and discharge steps separately:
                      count, mean |dq|, mean |dV_rest|, sum |dq| / sum |dV_rest|, mean rest voltage, mean |I|
          hist-w+pairs  hist-w and pairstat together: every input 'ocv' sees, without the rest-anchored deconvolution
  (iv)  'mean' predicts the mean SOH of the training cells; label SD per group (pooled and within cell) is reported.
  (v)   Per-cell RMSE for every method is written (<group>_<mode>.csv; the walk group has 4 cells).
  (vi)  Paired tests over held-out cells for fixed comparisons: wins, ratio of means, two-sided sign test (binomial,
        ties dropped) and Wilcoxon signed-rank (exact for small n; with 4 cells the smallest attainable p is 0.125).

Outputs (results/stitch_nasa_v2): {walk,topup}_{fold,group}.csv (per cell x method RMSE), *_pred.csv, *_tests.csv,
labels.csv (label SD and mean-predictor RMSE per group), grids.txt (grid ranges per fold).
Requires the rest pairs (pair_* arrays) of rawcurves/extract_nasa_rw.py.
  python pcdvn/stitch_nasa_v2.py data/nasa_rw results/stitch_nasa_v2
  python pcdvn/stitch_nasa_v2.py --data data/nasa_rw --out results/stitch_nasa_v2 [--cells RW26,RW28] [--modes fold]
'''
import argparse
import glob
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stitch_nasa as sn
import stitch_nasa_ocv as so

DS_MIN = 0.02
NB_OCV = so.NB_OCV
ALL_LEVELS = list(sn.LEVELS)
COMPARE = [('ocv', 'current'), ('ocv', 'hist'), ('ocv', 'hist-w'), ('ocv', 'hist-w+pairs'), ('ocv', 'pairstat'),
           ('ocv', 'dqdocv'), ('ocv', 'stitch'), ('ocv', 'stitch-ir'), ('ocv-lin', 'dqdocv-lin'),
           ('ocv+R', 'current+R'), ('stitch', 'current'), ('stitch', 'hist'), ('stitch-ir', 'current'),
           ('stitch-ir', 'hist'), ('dqdocv', 'current'), ('dqdocv', 'hist-w+pairs'), ('current', 'thr'),
           ('thr', 'mean')]


def prep(files, walk):
    '''All label-free preprocessing from `files` only: charge grids (+ their current levels), IR grid, OCV grid, OCV map.'''
    sn.LEVELS = list(ALL_LEVELS)               # group_grids orders the levels from the module-level list
    if walk:
        g, order = sn.group_grids(files, True)
        keep = [i for i, x in enumerate(g) if x is not None]
        levels, grids = [order[i] for i in keep], [g[i] for i in keep]
    else:
        grids, levels = sn.group_grids(files, False)[0], list(sn.LEVELS)
    gocv = so.ocv_grid(files)
    return {'walk': walk, 'levels': levels, 'grids': grids, 'grid_ir': sn.ir_grid(files), 'grid_ocv': gocv,
            'smap': ocv_map(files, gocv)}


def ocv_map(files, grid):
    '''Early-life OCV-SOC map on the OCV grid: normalised cumulative NNLS density of each cell's first WINDOW rest
    pairs, averaged over cells (cells covering < 90% of the grid are skipped).'''
    curves = []
    for f in files:
        d = np.load(f)
        n = min(so.WINDOW, len(d['pair_t']))
        x, _ = so.density(d['pair_v0'][:n], d['pair_v1'][:n], d['pair_dq'][:n], grid) if n else (None, np.nan)
        if x is None or np.isfinite(x).mean() < 0.9:
            continue
        q = np.r_[0.0, np.cumsum(np.nan_to_num(x))]
        if q[-1] > 0:
            curves.append(q / q[-1])
    return np.mean(curves, 0) if curves else None


def charge_feats(d, grid0):
    '''The per-charge feature vector of stitch_nasa.cell_rows ("last"), for every charge.'''
    starts = np.r_[0, np.flatnonzero(np.diff(d['idx'])) + 1, len(d['idx'])]
    e = sn.edges(grid0)
    out = []
    for k in range(len(d['step_t'])):
        a, b = starts[k], starts[k + 1]
        inc = sn.increments(d['v'][a:b].astype(float), d['q'][a:b].astype(float), grid0)
        out.append(np.r_[sn.bins(inc, e), d['step_i'][k], d['step_v0'][k], d['step_v1'][k], d['step_q'][k]])
    return np.array(out)


def rest_feats(d, t_ref, p, last_all):
    '''hist-w, pairstat and the Delta Q / Delta OCV capacity C from the same pairs as so.ocv_features.'''
    idx = np.flatnonzero(d['pair_t'] < t_ref)[-so.WINDOW:]
    v0, v1, dq, cur = d['pair_v0'][idx], d['pair_v1'][idx], d['pair_dq'][idx], np.abs(d['pair_i'][idx])
    # hist-w: charges since the oldest pair of the window (excluding the last charge; at least the previous 10)
    k = np.flatnonzero(d['step_t'] < t_ref)[:-1]
    t_w = d['pair_t'][idx[0]] if len(idx) else np.inf
    sel = k[d['step_t'][k] >= t_w]
    if len(sel) < 10:
        sel = k[-10:]
    hw = np.nanmean(last_all[sel], axis=0) if len(sel) else np.full(last_all.shape[1], np.nan)
    # pairstat
    dv = np.abs(v1 - v0)
    ps = [len(idx)]
    for m in (dq > 0, dq < 0):
        mm = m & (dv >= 0.005)
        ps += [m.sum(), np.abs(dq[m]).mean() if m.any() else np.nan, dv[m].mean() if m.any() else np.nan,
               np.abs(dq[mm]).sum() / dv[mm].sum() if mm.any() else np.nan,
               (0.5 * (v0 + v1))[m].mean() if m.any() else np.nan, cur[m].mean() if m.any() else np.nan]
    # Delta Q / Delta OCV through the training cells' OCV-SOC map
    C = np.nan
    g, s = p['grid_ocv'], p['smap']
    if s is not None and len(idx):
        inside = (np.minimum(v0, v1) >= g[0]) & (np.maximum(v0, v1) <= g[-1])
        ds = np.interp(v1, g, s) - np.interp(v0, g, s)
        ok = inside & (np.abs(ds) >= DS_MIN)
        if ok.sum() >= 30:
            C = float(np.sum(dq[ok] * ds[ok]) / np.sum(ds[ok] ** 2))
    return {'histw': hw, 'pairs': np.array(ps, dtype=float), 'C': C}


def group_rows(files, p):
    '''stitch_nasa / stitch_nasa_ocv features of every cell with the preprocessing `p`, plus the new controls.'''
    sn.LEVELS = p['levels']
    rows = []
    for f in files:
        d = dict(np.load(f))
        rs = sn.cell_rows(f, p['walk'], p['grids'], p['grid_ir'])
        last_all = charge_feats(d, p['grids'][0])
        for row, t_ref in zip(rs, d['ref_t'][-len(rs):] if rs else []):
            row['ocv'] = so.ocv_features(d, t_ref, p['grid_ocv'])
            row['t_ref'] = t_ref
            row.update(rest_feats(d, t_ref, p, last_all))
        rows += rs
    return pd.DataFrame(rows)


def st(s, k):
    return np.stack(s[k])


X = {'thr': lambda s: np.c_[s.thr, s.hours],
     'R': lambda s: np.c_[s.thr, s.hours, s.R],
     'current': lambda s: np.c_[s.thr, s.hours, st(s, 'last')],
     'current+R': lambda s: np.c_[s.thr, s.hours, st(s, 'last'), s.R],
     'hist': lambda s: np.c_[s.thr, s.hours, st(s, 'last'), st(s, 'hist')],
     'stitch': lambda s: np.c_[s.thr, s.hours, st(s, 'last'), st(s, 'mem')],
     'stitch-ir': lambda s: np.c_[s.thr, s.hours, st(s, 'last'), st(s, 'mem_ir')],
     'stitch-ir+R': lambda s: np.c_[s.thr, s.hours, st(s, 'last'), st(s, 'mem_ir'), s.R],
     'ocv': lambda s: np.c_[s.thr, s.hours, st(s, 'last'), st(s, 'ocv')],
     'ocv+R': lambda s: np.c_[s.thr, s.hours, st(s, 'last'), st(s, 'ocv'), s.R],
     'hist-w': lambda s: np.c_[s.thr, s.hours, st(s, 'last'), st(s, 'histw')],
     'pairstat': lambda s: np.c_[s.thr, s.hours, st(s, 'last'), st(s, 'pairs')],
     'hist-w+pairs': lambda s: np.c_[s.thr, s.hours, st(s, 'last'), st(s, 'histw'), st(s, 'pairs')],
     'dqdocv': lambda s: np.c_[s.thr, s.hours, st(s, 'last'), s.C]}


def linfit(xtr, ytr, xte):
    ok = np.isfinite(xtr)
    if ok.sum() <= 10:
        return np.full(len(xte), np.nan)
    a, b = np.polyfit(xtr[ok], ytr[ok], 1)
    return np.where(np.isfinite(xte), a * xte + b, np.nan)


def fit_predict(tr, te):
    '''The gradient-boosting settings and the linear maps of the original scripts, for one fold.'''
    from sklearn.ensemble import HistGradientBoostingRegressor
    p = {}
    for m, f in X.items():
        xtr, xte = f(tr).astype(float), f(te).astype(float)
        keep = [j for j in range(xtr.shape[1]) if len(np.unique(xtr[np.isfinite(xtr[:, j]), j])) > 1]
        gb = HistGradientBoostingRegressor(max_iter=200, min_samples_leaf=5, random_state=0)
        p[m] = gb.fit(xtr[:, keep], tr.soh).predict(xte[:, keep])
    p['stitch-lin'] = linfit(tr.total.values.astype(float), tr.soh.values, te.total.values.astype(float))
    p['ocv-lin'] = linfit(st(tr, 'ocv')[:, NB_OCV], tr.soh.values, st(te, 'ocv')[:, NB_OCV])
    p['dqdocv-lin'] = linfit(tr.C.values.astype(float), tr.soh.values, te.C.values.astype(float))
    p['mean'] = np.full(len(te), tr.soh.mean())
    return p


def paired(t, a, ref):
    from scipy.stats import binomtest, wilcoxon
    ok = t[a].notna() & t[ref].notna()
    x, y = t.loc[ok, a], t.loc[ok, ref]
    d = x - y
    n, wins = int((d != 0).sum()), int((d < 0).sum())
    p_sign = binomtest(wins, n, 0.5).pvalue if n else np.nan
    try:
        p_w = wilcoxon(x, y).pvalue if n >= 4 else np.nan
    except ValueError:
        p_w = np.nan
    return {'a': a, 'ref': ref, 'n': int(ok.sum()), 'wins': wins, 'ratio': float(x.mean() / y.mean()),
            'p_sign': float(p_sign), 'p_wilcoxon': float(p_w)}


def run(name, files, walk, mode, out, log):
    cells = [os.path.basename(f)[:-4] for f in files]
    res, preds = [], []
    p_all = prep(files, walk) if mode == 'group' else None
    rows_all = group_rows(files, p_all) if mode == 'group' else None
    for c in cells:
        t0 = time.time()
        if mode == 'fold':
            p = prep([f for f, n in zip(files, cells) if n != c], walk)
            rows = group_rows(files, p)
        else:
            p, rows = p_all, rows_all
        log.write(f"{name} {mode} held-out {c}: levels {p['levels']} grids "
                  f"{[(round(g[0], 3), round(g[-1], 3)) for g in p['grids']]} IR ({p['grid_ir'][0]:.3f}, "
                  f"{p['grid_ir'][-1]:.3f}) OCV ({p['grid_ocv'][0]:.3f}, {p['grid_ocv'][-1]:.3f}) "
                  f"map {'ok' if p['smap'] is not None else 'missing'}\n")
        tr, te = rows[rows.cell != c].reset_index(drop=True), rows[rows.cell == c].reset_index(drop=True)
        pr = fit_predict(tr, te)
        for m, v in pr.items():
            e = v - te.soh.values
            res.append({'group': name, 'mode': mode, 'cell': c, 'method': m, 'n_ref': len(te),
                        'coverage': float(np.isfinite(e).mean()),
                        'RMSE': float(np.sqrt(np.nanmean(e ** 2))) if np.isfinite(e).any() else np.nan})
        preds.append(pd.DataFrame({'cell': c, 'soh': te.soh.values, 'hours': te.hours.values, **pr}))
        print(f'  {name} {mode} {c}: {len(te)} refs, {time.time() - t0:.1f} s', flush=True)
    r = pd.DataFrame(res)
    r.to_csv(os.path.join(out, f'{name}_{mode}.csv'), index=False)
    pd.concat(preds).to_csv(os.path.join(out, f'{name}_{mode}_pred.csv'), index=False)
    t = r.pivot_table(index='cell', columns='method', values='RMSE') * 1000
    tests = pd.DataFrame([paired(t, a, b) for a, b in COMPARE if a in t and b in t])
    tests.insert(0, 'mode', mode)
    tests.insert(0, 'group', name)
    tests.to_csv(os.path.join(out, f'{name}_{mode}_tests.csv'), index=False)
    pd.set_option('display.width', 250)
    print(f'\n=== {name} ({mode} grids): RMSE x1e-3 per held-out cell')
    print(t.round(1).to_string())
    print('mean:', t.mean().round(1).to_dict())
    print(tests.round(4).to_string(index=False), flush=True)
    soh = rows_all.soh if rows_all is not None else rows.soh
    return {'group': name, 'mode': mode, 'cells': len(cells), 'refs': int(len(soh)), 'sd_pooled': float(soh.std()),
            'sd_within_mean': float((rows_all if rows_all is not None else rows).groupby('cell').soh.std().mean()),
            'rmse_mean_predictor': float(t['mean'].mean() / 1000)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pos', nargs='*', help='data out (positional form)')
    ap.add_argument('--data', default='data/nasa_rw')
    ap.add_argument('--out', default='results/stitch_nasa_v2')
    ap.add_argument('--cells', default='', help='comma-separated subset (smoke tests)')
    ap.add_argument('--modes', default='fold,group')
    a = ap.parse_args()
    data, out = (a.pos + [a.data, a.out][len(a.pos):])[:2]
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(data, 'RW*.npz')))
    if a.cells:
        files = [f for f in files if os.path.basename(f)[:-4] in a.cells.split(',')]
    if not files or 'pair_v0' not in np.load(files[0]).files:
        sys.exit(f'{data}: no RW*.npz with rest pairs; re-extract with rawcurves/extract_nasa_rw.py')
    groups = [('walk', [f for f in files if os.path.basename(f)[:-4] in sn.WALK], True),
              ('topup', [f for f in files if os.path.basename(f)[:-4] not in sn.WALK], False)]
    labels = []
    with open(os.path.join(out, 'grids.txt'), 'w') as log:
        for mode in a.modes.split(','):
            for name, fl, walk in groups:
                if len(fl) >= 2:
                    labels.append(run(name, fl, walk, mode, out, log))
    lab = pd.DataFrame(labels)
    lab.to_csv(os.path.join(out, 'labels.csv'), index=False)
    print('\n', lab.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
