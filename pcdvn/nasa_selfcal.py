'''
Self-calibrating stitching (pcdvn/selfcal.py) on NASA Randomized Battery Usage: DEVELOPMENT run (these labels have been
seen in pcdvn/stitch_nasa*.py; GRAYBOX_NOTES.md section 29).

Per cell, label-free and causal: the overpotential model of pcdvn/selfcal.py is fitted from overlapping charges and every
charge is mapped to the corrected axis U = V - eta(I) (NASA has no temperature trace, so k = 0). On the walk cells
(RW9-12, 5-minute charges at 0.75-4.5 A) the current varies between charges, so the fit is identifiable; on the topup
cells every charge is at 2 A, so the fit is skipped (no diversity) and the corrected axis equals the stitch-IR axis.

Estimators (gradient boosting with the settings and the leave-one-cell-out folds of pcdvn/stitch_nasa_v2.py, grids set
from the training cells of each fold):
  thr, current, hist, stitch, stitch-ir   as stitch_nasa_v2 (reproduced here for paired comparisons)
  stitch-sc   thr + last charge + one stitched memory on the self-calibrated axis (bins, ages, total), as stitch-ir
  hist-sc     thr + last charge + the mean of the previous 10 charges' features on the self-calibrated axis
  current-sc  thr + the last charge's features on the self-calibrated axis
Label-free diagnostic per cell: out-of-sample pair mismatch of the fit vs the IR axis and the raw axis.

  python pcdvn/nasa_selfcal.py --data data/nasa_rw --out results/nasa_selfcal [--cells RW9,RW3] [--max-charges 2000]
'''
import argparse
import glob
import json
import os
import sys
import time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                   # noqa: E402
import pandas as pd                                                   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stitch_nasa as sn                                              # noqa: E402
import stitch_nasa_v2 as v2                                           # noqa: E402
import selfcal as sc                                                  # noqa: E402

C_NOM = 2.1
ALL_LEVELS = list(sn.LEVELS)
BASE = ['thr', 'current', 'hist', 'stitch', 'stitch-ir']
COMPARE = [('stitch-sc', 'stitch'), ('stitch-sc', 'stitch-ir'), ('stitch-sc', 'hist'), ('stitch-sc', 'hist-sc'),
           ('stitch-sc', 'current'), ('hist-sc', 'hist'), ('current-sc', 'current'), ('stitch-ir', 'hist'),
           ('stitch', 'hist'), ('stitch', 'current')]
MAXC = None


def load(f):
    d = dict(np.load(f))
    if MAXC:
        n = MAXC
        st = np.r_[0, np.flatnonzero(np.diff(d['idx'])) + 1, len(d['idx'])]
        keep = st[min(n, len(st) - 1)]
        for k in ('idx', 't', 'v', 'q'):
            d[k] = d[k][:keep]
        for k in [k for k in d if k.startswith('step_')]:
            d[k] = d[k][:n]
        d['ref_t'], d['ref_cap'] = d['ref_t'][d['ref_t'] < d['step_t'][-1]], d['ref_cap'][d['ref_t'] < d['step_t'][-1]]
    return d


def calibrate_cell(f):
    '''Label-free causal self-calibration of one cell: corrected traces, theta per charge, fit summary.'''
    t0 = time.time()
    d = load(f)
    st = np.r_[0, np.flatnonzero(np.diff(d['idx'])) + 1, len(d['idx'])]
    tr = [{'v': d['v'][a:b].astype(float), 'x': float(d['step_i'][k]) / C_NOM, 'q': d['q'][a:b].astype(float)}
          for k, (a, b) in enumerate(zip(st[:-1], st[1:]))]
    ts = np.array([d['t'][a] for a in st[:-1]])
    te = np.array([d['t'][b - 1] for b in st[1:]])
    rr = sn.running_r(d)
    theta, fits = sc.calibrate(tr, ts, te, rr, C_NOM)
    u = [sc.corrected_v(p, th) for p, th in zip(tr, theta)]
    summ = sc.summarize(fits)
    summ.update({'cell': os.path.basename(f)[:-4], 'n_charges': len(tr), 'seconds': round(time.time() - t0, 1),
                 'share_corrected': float(np.mean([x is not None for x in u]))})
    print(f'  calibrated {summ["cell"]}: {summ}', flush=True)
    return summ['cell'], u, theta, fits, summ


def sc_grid(cells, U):
    v0 = np.concatenate([[u[0] for u in U[c] if u is not None] for c in cells])
    v1 = np.concatenate([[u.max() for u in U[c] if u is not None] for c in cells])
    return sn.make_grid(v0, v1)


def sc_rows(f, u_list, grid):
    '''Self-calibrated features at every reference, with the timing of stitch_nasa.cell_rows.'''
    d = load(f)
    st = np.r_[0, np.flatnonzero(np.diff(d['idx'])) + 1, len(d['idx'])]
    G = len(grid) - 1
    e = sn.edges(grid)
    mem, seen = np.full(G, np.nan), np.full(G, np.nan)
    refs = list(zip(d['ref_t'], d['ref_cap']))
    rows, feats, last, r = [], [], None, 0

    def snap(t_ref):
        h = np.nanmean(np.array(feats[-11:-1]), axis=0) if len(feats) > 1 else np.full(len(last), np.nan)
        ages = [(t_ref - np.nanmin(seen[a:b])) / 3600 if np.isfinite(seen[a:b]).all() else np.nan
                for a, b in zip(e[:-1], e[1:])]
        tot = mem.sum() if np.isfinite(mem).all() else np.nan
        return {'last_sc': last.copy(), 'hist_sc': h, 'mem_sc': np.r_[sn.bins(mem, e), ages, tot]}
    for k in range(len(d['step_t'])):
        t = d['step_t'][k]
        while r < len(refs) and refs[r][0] < t:
            if last is not None:
                rows.append(snap(refs[r][0]))
            r += 1
        a, b = st[k], st[k + 1]
        u = u_list[k]
        if u is not None:
            inc = sn.increments(u, d['q'][a:b].astype(float), grid)
            ok = np.isfinite(inc)
            mem[ok], seen[ok] = inc[ok], t
            last = np.r_[sn.bins(inc, e), d['step_i'][k], u[0], u.max(), d['step_q'][k]]
        else:
            last = np.r_[np.full(len(e) - 1, np.nan), d['step_i'][k], np.nan, np.nan, d['step_q'][k]]
        feats.append(last)
    while r < len(refs):
        rows.append(snap(refs[r][0]))
        r += 1
    return rows


def st_(s, k):
    return np.stack(s[k])


XSC = {'stitch-sc': lambda s: np.c_[s.thr, s.hours, st_(s, 'last'), st_(s, 'mem_sc')],
       'hist-sc': lambda s: np.c_[s.thr, s.hours, st_(s, 'last'), st_(s, 'hist_sc')],
       'current-sc': lambda s: np.c_[s.thr, s.hours, st_(s, 'last_sc')]}


def fit_predict(tr, te):
    from sklearn.ensemble import HistGradientBoostingRegressor
    p = {}
    for m, fx in [(m, v2.X[m]) for m in BASE] + list(XSC.items()):
        xtr, xte = fx(tr).astype(float), fx(te).astype(float)
        keep = [j for j in range(xtr.shape[1]) if len(np.unique(xtr[np.isfinite(xtr[:, j]), j])) > 1]
        gb = HistGradientBoostingRegressor(max_iter=200, min_samples_leaf=5, random_state=0)
        p[m] = gb.fit(xtr[:, keep], tr.soh).predict(xte[:, keep])
    return p


def run_group(name, files, walk, U, out, log):
    cells = [os.path.basename(f)[:-4] for f in files]
    res, preds = [], []
    for c in cells:
        t0 = time.time()
        trf = [f for f, n in zip(files, cells) if n != c]
        sn.LEVELS = list(ALL_LEVELS)
        if walk:
            g, order = sn.group_grids(trf, True)
            keep = [i for i, x in enumerate(g) if x is not None]
            sn.LEVELS, grids = [order[i] for i in keep], [g[i] for i in keep]
        else:
            grids = sn.group_grids(trf, False)[0]
            sn.LEVELS = list(ALL_LEVELS)
        gir = sn.ir_grid(trf)
        gsc = sc_grid([n for n in cells if n != c], U)
        log.write(f'{name} held-out {c}: grids {[(round(x[0], 3), round(x[-1], 3)) for x in grids]} IR '
                  f'({gir[0]:.3f}, {gir[-1]:.3f}) SC ({gsc[0]:.3f}, {gsc[-1]:.3f})\n')
        rows = []
        for f, n in zip(files, cells):
            if MAXC:
                base = cell_rows_capped(f, walk, grids, gir)
            else:
                base = sn.cell_rows(f, walk, grids, gir)
            extra = sc_rows(f, U[n], gsc)
            assert len(base) == len(extra), (n, len(base), len(extra))
            rows += [{**a, **b} for a, b in zip(base, extra)]
        rows = pd.DataFrame(rows)
        tr, te = rows[rows.cell != c].reset_index(drop=True), rows[rows.cell == c].reset_index(drop=True)
        pr = fit_predict(tr, te)
        for m, v in pr.items():
            e = v - te.soh.values
            res.append({'group': name, 'cell': c, 'method': m, 'n_ref': len(te),
                        'RMSE': float(np.sqrt(np.nanmean(e ** 2)))})
        preds.append(pd.DataFrame({'cell': c, 'soh': te.soh.values, 'hours': te.hours.values, **pr}))
        print(f'  {name} {c}: {len(te)} refs, {time.time() - t0:.1f} s', flush=True)
    r = pd.DataFrame(res)
    r.to_csv(os.path.join(out, f'{name}.csv'), index=False)
    pd.concat(preds).to_csv(os.path.join(out, f'{name}_pred.csv'), index=False)
    t = r.pivot_table(index='cell', columns='method', values='RMSE') * 1000
    tests = pd.DataFrame([v2.paired(t, a, b) for a, b in COMPARE if a in t and b in t])
    tests.insert(0, 'group', name)
    tests.to_csv(os.path.join(out, f'{name}_tests.csv'), index=False)
    print(f'\n=== {name}: RMSE x1e-3 per held-out cell (training-cell grids)')
    print(t.round(1).to_string())
    print('mean:', t.mean().round(1).to_dict())
    print(tests.round(4).to_string(index=False), flush=True)


def cell_rows_capped(f, walk, grids, gir):
    '''sn.cell_rows on the first MAXC charges (smoke tests only).'''
    import tempfile
    d = load(f)
    with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as tmp:
        pass
    path = os.path.join(os.path.dirname(tmp.name), os.path.basename(f))
    np.savez(path, **d)
    try:
        return sn.cell_rows(path, walk, grids, gir)
    finally:
        os.remove(path)
        os.remove(tmp.name)


def main():
    global MAXC
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/nasa_rw')
    ap.add_argument('--out', default='results/nasa_selfcal')
    ap.add_argument('--cells', default='')
    ap.add_argument('--max-charges', type=int, default=0, help='smoke tests only')
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    MAXC = a.max_charges or None
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.data, 'RW*.npz')))
    if a.cells:
        files = [f for f in files if os.path.basename(f)[:-4] in a.cells.split(',')]
    t0 = time.time()
    if a.jobs > 1:
        import multiprocessing as mp
        big = sorted(files, key=lambda f: -os.path.getsize(f))
        with mp.get_context('fork').Pool(a.jobs) as pool:
            out = pool.map(calibrate_cell, big, chunksize=1)
    else:
        out = [calibrate_cell(f) for f in files]
    U = {c: u for c, u, _, _, _ in out}
    summ = pd.DataFrame([s for *_, s in out]).sort_values('cell')
    summ.to_csv(os.path.join(a.out, 'calibration.csv'), index=False)
    fits = [{'cell': c, **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()}}
            for c, _, _, fl, _ in out for f in fl]
    json.dump(fits, open(os.path.join(a.out, 'fits.json'), 'w'), default=float)
    pd.set_option('display.width', 250)
    print(f'\n=== self-calibration (label-free), {time.time() - t0:.0f} s')
    print(summ.round(4).to_string(index=False), flush=True)
    groups = [('walk', [f for f in files if os.path.basename(f)[:-4] in sn.WALK], True),
              ('topup', [f for f in files if os.path.basename(f)[:-4] not in sn.WALK], False)]
    with open(os.path.join(a.out, 'grids.txt'), 'w') as log:
        for name, fl, walk in groups:
            if len(fl) >= 2:
                run_group(name, fl, walk, U, a.out, log)
    print(f'done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
