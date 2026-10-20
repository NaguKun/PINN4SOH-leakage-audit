'''
Stitching on REAL partial charges: NASA Randomized Battery Usage (rawcurves/extract_nasa_rw.py -> data/nasa_rw).

Groups
  walk    RW9-RW12: random-walk charging, 5-minute charges at a random current of 0.75-4.5 A (real random windows,
          varying current)
  topup   RW1-RW8, RW13-RW28: random-walk discharging, then a 2 A charge to full from wherever the discharges ended
          (real charge-to-full from a random start; room temperature and 40 C)
Labels: capacity of the 2 A reference discharges (every 1500 random-walk steps), divided by the 2.1 Ah rating.
At each reference, the estimators see only the field charges before it (no reference charge or discharge):
  thr        gradient boosting on charge throughput so far (Ah) and elapsed time (h)
  current    thr + the last charge: charge per voltage bin, its current, start and end voltage, charge
  hist       current + the mean of the same features over the previous 10 charges
  stitch     current + stitched memory: per voltage increment the charge of the most recent charge covering it,
             (walk: one memory per current level), aggregated to voltage bins, with ages (h) and the stitched total
  stitch-ir  current + one stitched memory on an IR-corrected voltage axis, V - I R, where R is the running median
             (previous 200 charges, causal) of the ohmic jump at the start of each charge, (V_first - V_rest) / I
  R          thr + the running resistance estimate (is resistance alone the information?)
  stitch-ir+R  stitch-ir with the resistance estimate
  stitch-ir  current + one stitched memory on an IR-corrected voltage axis, V - I R, where R is the running median
             (previous 200 charges, causal) of the ohmic jump at the start of each charge, (V_first - V_rest) / I
  R          thr + the running resistance estimate (is resistance alone the information?)
  stitch-ir+R  stitch-ir with the resistance estimate
  stitch-lin linear map of the stitched total (topup) / of the stitched total of the most frequent current level (walk)
Evaluation: leave one cell out within a group; RMSE over references per cell.
  python pcdvn/stitch_nasa.py data/nasa_rw results/stitch_nasa
'''
import glob
import os
import sys
import numpy as np
import pandas as pd

NB = 8
STEP = 0.005
WALK = ['RW9', 'RW10', 'RW11', 'RW12']
LEVELS = [0.75, 1.5, 2.25, 3.0, 3.75, 4.5]


def make_grid(v0, v1):
    '''Label-free grid for one current level: from the median start to the median end voltage of its charges
    (capped below the 4.2 V end of charge), so that a typical charge covers a large part of it.'''
    lo, hi = np.median(v0), min(np.median(v1), 4.19)
    if hi - lo < 0.06:
        return None
    return np.round(np.arange(lo, hi + 1e-9, STEP), 4)


def edges(grid):
    return np.linspace(0, len(grid) - 1, NB + 1).round().astype(int)


def bins(x, e):
    return np.array([x[a:b].sum() if np.isfinite(x[a:b]).all() else np.nan for a, b in zip(e[:-1], e[1:])])


def increments(v, q, grid):
    '''Charge per grid increment covered by one charge (NaN outside), from its V(t), Q(t).'''
    v = np.maximum.accumulate(v)
    out = np.full(len(grid) - 1, np.nan)
    inside = (grid >= v[0]) & (grid <= v[-1])
    if inside.sum() < 2:
        return out
    qg = np.interp(grid[inside], v, q)
    k = np.flatnonzero(inside)
    out[k[:-1]] = np.diff(qg)
    return out


def running_r(d, window=200):
    '''Causal resistance estimate per charge: median of the ohmic jumps of the previous `window` charges.'''
    r = (d['step_vfirst'] - d['step_vrest']) / d['step_i']
    r = np.where((r > 0.01) & (r < 0.5), r, np.nan)
    out = np.full(len(r), np.nan)
    s = pd.Series(r).shift(1).rolling(window, min_periods=1).median().values
    out[:] = np.where(np.isfinite(s), s, np.nanmedian(r[:20]) if np.isfinite(r[:20]).any() else 0.1)
    return out


def cell_rows(path, walk, grids, grid_ir):
    d = dict(np.load(path))                                   # load once (NpzFile decompresses on every access)
    rr = running_r(d)
    mem_ir = np.full(len(grid_ir) - 1, np.nan)
    seen_ir = np.full(len(grid_ir) - 1, np.nan)
    cell = os.path.basename(path)[:-4]
    starts = np.r_[0, np.flatnonzero(np.diff(d['idx'])) + 1, len(d['idx'])]
    t0 = d['step_t'][0]
    mem = [np.full(len(g) - 1, np.nan) for g in grids]
    seen = [np.full(len(g) - 1, np.nan) for g in grids]
    e_last = edges(grids[0])
    feats_hist, rows = [], []
    thr = 0.0
    refs = list(zip(d['ref_t'], d['ref_cap']))
    r = 0
    last = None
    for k in range(len(d['step_t'])):
        t = d['step_t'][k]
        while r < len(refs) and refs[r][0] < t:
            if last is not None:
                rows.append(snapshot(cell, refs[r], t0, thr, last, feats_hist, mem, seen, grids, mem_ir, seen_ir,
                                     grid_ir, r_now))
            r += 1
        a, b = starts[k], starts[k + 1]
        lev = int(np.argmin(np.abs(np.array(LEVELS) - d['step_i'][k]))) if walk else 0
        vv, qq = d['v'][a:b].astype(float), d['q'][a:b].astype(float)
        inc = increments(vv, qq, grids[lev])
        ok = np.isfinite(inc)
        mem[lev][ok] = inc[ok]
        seen[lev][ok] = t
        inc_ir = increments(vv - d['step_i'][k] * rr[k], qq, grid_ir)
        ok = np.isfinite(inc_ir)
        mem_ir[ok] = inc_ir[ok]
        seen_ir[ok] = t
        r_now = rr[k]
        inc_ir = increments(vv - d['step_i'][k] * rr[k], qq, grid_ir)
        ok = np.isfinite(inc_ir)
        mem_ir[ok] = inc_ir[ok]
        seen_ir[ok] = t
        r_now = rr[k]
        thr += float(d['step_q'][k])
        last = np.r_[bins(increments(vv, qq, grids[0]), e_last), d['step_i'][k], d['step_v0'][k], d['step_v1'][k],
                     d['step_q'][k]]
        feats_hist.append(last)
    while r < len(refs):
        rows.append(snapshot(cell, refs[r], t0, thr, last, feats_hist, mem, seen, grids, mem_ir, seen_ir, grid_ir,
                             r_now))
        r += 1
    return rows


def snapshot(cell, ref, t0, thr, last, hist, mem, seen, grids, mem_ir, seen_ir, grid_ir, r_now):
    t_ref, cap = ref
    h = np.nanmean(np.array(hist[-11:-1]), axis=0) if len(hist) > 1 else np.full(len(last), np.nan)
    mb = np.concatenate([bins(m, edges(g)) for m, g in zip(mem, grids)])
    ages = np.concatenate([[(t_ref - np.nanmin(s[a:b])) / 3600 if np.isfinite(s[a:b]).all() else np.nan
                            for a, b in zip(edges(g)[:-1], edges(g)[1:])] for s, g in zip(seen, grids)])
    totals = [m.sum() if np.isfinite(m).all() else np.nan for m in mem]
    main = totals[0]                                              # first level (2.25 A for walk, 2 A for topup)
    e = edges(grid_ir)
    mir = bins(mem_ir, e)
    air = [(t_ref - np.nanmin(seen_ir[a:b])) / 3600 if np.isfinite(seen_ir[a:b]).all() else np.nan
           for a, b in zip(e[:-1], e[1:])]
    tir = mem_ir.sum() if np.isfinite(mem_ir).all() else np.nan
    return {'cell': cell, 'soh': cap / 2.1, 'hours': (t_ref - t0) / 3600, 'thr': thr, 'last': last, 'hist': h,
            'mem': np.r_[mb, ages, totals], 'total': main, 'mem_ir': np.r_[mir, air, tir], 'R': r_now}


def evaluate(rows, out, group):
    from sklearn.ensemble import HistGradientBoostingRegressor
    df = pd.DataFrame(rows)
    X = {'thr': lambda s: np.c_[s.thr, s.hours],
         'current': lambda s: np.c_[s.thr, s.hours, np.stack(s['last'])],
         'hist': lambda s: np.c_[s.thr, s.hours, np.stack(s['last']), np.stack(s['hist'])],
         'stitch': lambda s: np.c_[s.thr, s.hours, np.stack(s['last']), np.stack(s['mem'])],
         'stitch-ir': lambda s: np.c_[s.thr, s.hours, np.stack(s['last']), np.stack(s['mem_ir'])],
         'R': lambda s: np.c_[s.thr, s.hours, s.R],
         'current+R': lambda s: np.c_[s.thr, s.hours, np.stack(s['last']), s.R],
         'stitch-ir+R': lambda s: np.c_[s.thr, s.hours, np.stack(s['last']), np.stack(s['mem_ir']), s.R]}
    res, preds = [], []
    for c in sorted(df.cell.unique()):
        tr, te = df[df.cell != c], df[df.cell == c]
        p = {}
        for m, f in X.items():
            xtr, xte = f(tr).astype(float), f(te).astype(float)
            keep = [j for j in range(xtr.shape[1]) if len(np.unique(xtr[np.isfinite(xtr[:, j]), j])) > 1]
            gb = HistGradientBoostingRegressor(max_iter=200, min_samples_leaf=5, random_state=0)
            p[m] = gb.fit(xtr[:, keep], tr.soh).predict(xte[:, keep])
        ok = tr.total.notna()
        a, b = np.polyfit(tr.total[ok], tr.soh[ok], 1)
        p['stitch-lin'] = np.where(te.total.notna(), a * te.total + b, np.nan)
        for m, v in p.items():
            e = v - te.soh.values
            res.append({'group': group, 'cell': c, 'method': m, 'n_ref': len(te),
                        'coverage': float(np.isfinite(e).mean()), 'RMSE': float(np.sqrt(np.nanmean(e ** 2)))})
        preds.append(pd.DataFrame({'cell': c, 'soh': te.soh.values, 'hours': te.hours.values,
                                   **{m: v for m, v in p.items()}}))
    r = pd.DataFrame(res)
    r.to_csv(os.path.join(out, f'{group}.csv'), index=False)
    pd.concat(preds).to_csv(os.path.join(out, f'{group}_pred.csv'), index=False)
    t = r.pivot_table(index='cell', columns='method', values='RMSE') * 100
    print(f'\n=== {group}: RMSE x100 per held-out cell (references per cell: '
          f'{int(r.n_ref.median())}, stitched-total coverage {r[r.method == "stitch-lin"].coverage.mean():.2f})')
    cols = ['thr', 'R', 'current', 'current+R', 'hist', 'stitch', 'stitch-ir', 'stitch-ir+R', 'stitch-lin']
    print(t[cols].round(2).to_string())
    print('mean:', t[cols].mean().round(2).to_dict())
    from scipy.stats import wilcoxon
    for a, ref in [('stitch', 'current'), ('stitch', 'hist'), ('stitch-ir', 'current'), ('stitch-ir', 'hist'),
                   ('stitch-ir', 'stitch'), ('stitch-ir+R', 'current+R')]:
        p = wilcoxon(t[a], t[ref]).pvalue if len(t) > 5 else float('nan')
        print(f'{a} vs {ref}: better in {(t[a] < t[ref]).sum()}/{len(t)} cells, ratio of means '
              f'{t[a].mean() / t[ref].mean():.2f}, Wilcoxon p={p:.2g}')


def ir_grid(files):
    '''One label-free grid on the IR-corrected voltage axis for a group of cells.'''
    v0, v1 = [], []
    for f in files:
        d = dict(np.load(f))
        rr = running_r(d)
        v0.append(d['step_v0'] - d['step_i'] * rr)
        v1.append(d['step_v1'] - d['step_i'] * rr)
    return make_grid(np.concatenate(v0), np.concatenate(v1))


def ir_grid(files):
    '''One label-free grid on the IR-corrected voltage axis for a group of cells.'''
    v0, v1 = [], []
    for f in files:
        d = dict(np.load(f))
        rr = running_r(d)
        v0.append(d['step_v0'] - d['step_i'] * rr)
        v1.append(d['step_v1'] - d['step_i'] * rr)
    return make_grid(np.concatenate(v0), np.concatenate(v1))


def group_grids(files, walk):
    '''Per current level (walk: 2.25 A first, then the others; topup: one level), from all cells' voltages only.'''
    ds = [dict(np.load(f)) for f in files]
    v0 = np.concatenate([d['step_v0'] for d in ds]); v1 = np.concatenate([d['step_v1'] for d in ds])
    cur = np.concatenate([d['step_i'] for d in ds])
    if not walk:
        return [make_grid(v0, v1)], None
    order = [2.25] + [L for L in LEVELS if L != 2.25]
    grids = []
    for L in order:
        m = np.abs(cur - L) < 0.2
        grids.append(make_grid(v0[m], v1[m]))
    return grids, order


def main(root, out):
    global LEVELS
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(root, 'RW*.npz')))
    wf = [f for f in files if os.path.basename(f)[:-4] in WALK]
    tf = [f for f in files if os.path.basename(f)[:-4] not in WALK]
    gw, order = group_grids(wf, True)
    keep = [i for i, g in enumerate(gw) if g is not None]
    LEVELS = [order[i] for i in keep]
    gw = [gw[i] for i in keep]
    gt, _ = group_grids(tf, False)
    print('walk grids:', [(L, round(g[0], 3), round(g[-1], 3)) for L, g in zip(LEVELS, gw)],
          '| topup grid:', round(gt[0][0], 3), round(gt[0][-1], 3))
    giw, git = ir_grid(wf), ir_grid(tf)
    print('IR-corrected grids: walk', round(giw[0], 3), round(giw[-1], 3), '| topup', round(git[0], 3), round(git[-1], 3))
    walk = [r for f in wf for r in cell_rows(f, True, gw, giw)]
    topup = [r for f in tf for r in cell_rows(f, False, gt, git)]
    evaluate(walk, out, 'walk')
    evaluate(topup, out, 'topup')


if __name__ == '__main__':
    main(*sys.argv[1:3])
