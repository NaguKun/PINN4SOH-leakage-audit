'''
Self-calibrating stitching (pcdvn/selfcal.py) on KIT operational charges: DEVELOPMENT run (KIT labels have been seen;
GRAYBOX_NOTES.md section 29). Reuses pcdvn/kit_stitch.py (samples, grids, GB settings, statistics) unchanged.

Per cell, label-free and causal: pcdvn/selfcal.calibrate on the regular charges (CC phase stored on the 10 mV grid; trace =
grid voltages with their cumulative charge, x = i_cc / 3 Ah, T = mean cell temperature; prior = running median of the
previous 200 R30 values). KIT charges of a cell share one current and one chamber temperature, so the fit is expected to be
skipped for lack of condition diversity; the self-calibrated axis then equals a running-IR axis (printed per cell).
Estimators (5-fold by cell, the primary split of kit_stitch.py; kscalar omitted): thr, current, hist, stitch, stitch-ir
(as kit_stitch.py), stitch-sc (memory on the self-calibrated axis, built like stitch-ir) and hist-sc (the 10-charge
history on the self-calibrated axis, built like hist). Ratios: geometric mean over conditions (kit_stitch.ratio).

  python pcdvn/kit_selfcal.py --data /kaggle/tmp/kit --out results/kit_selfcal
'''
import argparse
import glob
import os
import sys
import time
import warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                   # noqa: E402
import pandas as pd                                                   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_stitch as ks                                               # noqa: E402
import selfcal as sc                                                  # noqa: E402

C_NOM = 3.0
METHODS = ['thr', 'current', 'hist', 'stitch', 'stitch-ir', 'stitch-sc', 'hist-sc']
PAIRS = [('stitch-sc', 'hist-sc'), ('stitch-sc', 'hist'), ('stitch-sc', 'stitch'), ('stitch-sc', 'stitch-ir'),
         ('stitch-sc', 'current'), ('hist-sc', 'hist'), ('stitch', 'hist'), ('stitch-ir', 'hist')]


def running_r(r30, window=200):
    r = np.where((r30 > 0) & (r30 < 1.0), r30, np.nan)
    return pd.Series(r).shift(1).rolling(window, min_periods=1).median().values


def calibrate_cell(cell, data, grid):
    '''Self-calibrated increments of the regular charges of one cell (same order as kit_stitch.CELLS[cell]).'''
    d = dict(np.load(os.path.join(data, f'{cell}.npz')))
    reg = np.flatnonzero(d['cond'] == 1)
    reg = reg[np.argsort(d['t1'][reg], kind='stable')]
    Q = d['q_raw'][reg].astype(float)
    tr = []
    for k, j in enumerate(reg):
        ok = np.isfinite(Q[k])
        tr.append({'v': grid[ok], 'q': Q[k][ok], 'x': float(d['i_cc'][j]) / C_NOM,
                   'T': float(d['temp'][j]) if np.isfinite(d['temp'][j]) else None})
    if any(p['T'] is None for p in tr):
        for p in tr:
            p.pop('T')
    keep = np.array([len(p['v']) >= 2 for p in tr])
    rr = running_r(d['r30'][reg].astype(float))
    th = np.full((len(tr), 3), np.nan)
    idx = np.flatnonzero(keep)
    fits = []
    if len(idx) >= 2:
        th_k, fits = sc.calibrate([tr[i] for i in idx], d['t0'][reg][idx], d['t1'][reg][idx], rr[idx], C_NOM)
        th[idx] = th_k
    G = len(grid)
    inc = np.full((len(tr), G - 1), np.nan, np.float32)
    for k in range(len(tr)):
        u = sc.corrected_v(tr[k], th[k]) if keep[k] else None
        if u is not None:
            inc[k] = ks_increments(u, tr[k]['q'], grid)
    s = sc.summarize(fits)
    s.update({'cell': cell, 'n_charges': len(tr), 'share_corrected': float(np.isfinite(th).all(1).mean()),
              'x_iqr': float(np.subtract(*np.percentile([p['x'] for p in tr], [75, 25]))) if tr else np.nan})
    return cell, inc, s


def ks_increments(v, q, grid):
    v = np.maximum.accumulate(v)
    out = np.full(len(grid) - 1, np.nan)
    inside = (grid >= v[0]) & (grid <= v[-1])
    if inside.sum() < 2:
        return out
    k = np.flatnonzero(inside)
    out[k[:-1]] = np.diff(np.interp(grid[inside], v, q))
    return out


def add_sc_axis(INC, grid):
    '''CELLS[c]['inc_sc'], covered range, latest-cover index; per-sample memory, ages and history on the sc axis.'''
    for c, inc in INC.items():
        cd = ks.CELLS[c]
        cd['inc_sc'] = inc
        f = np.isfinite(inc)
        any_ = f.any(1)
        cd['first_sc'] = np.where(any_, grid[np.argmax(f, 1)], np.nan)
        cd['last_sc'] = np.where(any_, grid[inc.shape[1] - np.argmax(f[:, ::-1], 1)], np.nan)
        ff = np.where(f, np.arange(len(inc))[:, None], -1)
        cd['ff_sc'] = np.maximum.accumulate(ff, axis=0)
    S = ks.S
    mem, seen, prev = [], [], []
    G1 = next(iter(INC.values())).shape[1]
    for c, k in zip(S.cell.values, S.k.values):
        cd = ks.CELLS[c]
        li = cd['ff_sc'][k]
        inc = cd['inc_sc']
        mem.append(np.where(li >= 0, inc[np.clip(li, 0, None), np.arange(G1)], np.nan))
        seen.append(np.where(li >= 0, cd['t1'][np.clip(li, 0, None)], np.nan))
        p = np.arange(max(0, k - ks.NHIST), k)
        pi = np.full((ks.NHIST, G1), np.nan, np.float32)
        pi[ks.NHIST - len(p):] = inc[p]
        prev.append(pi)
    ks.A['mem_sc'], ks.A['seen_sc'] = np.stack(mem), np.stack(seen)
    ks.A['prev_inc_sc'] = np.stack(prev).astype(np.float64)


def run_fold(spec):
    fold, test_cells, grids = spec
    S = ks.S
    te = S.cell.isin(test_cells).values
    tr = ~te
    X, _ = ks.features({'raw': grids['raw'], 'ir': grids['ir']})
    T = np.c_[S.thr.values, S.hours.values]
    a, b = grids['raw']
    e = ks.edges(a, b)
    L = np.c_[ks.bins(ks.A['last_inc'], e), ks.A['last_scal']]
    a, b = grids['sc']
    es = ks.edges(a, b)
    mb = ks.bins(ks.A['mem_sc'], es)
    seen = np.stack([ks.A['seen_sc'][:, lo:hi].min(1) for lo, hi in zip(es[:-1], es[1:])], 1)
    age = (S.t_cu.values[:, None] - seen) / 3600
    X['stitch-sc'] = np.c_[T, L, mb, age, ks.A['mem_sc'][:, a:b].sum(1)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        H = np.nanmean(np.concatenate([ks.bins(ks.A['prev_inc_sc'], es), ks.A['prev_scal']], -1), axis=1)
    X['hist-sc'] = np.c_[T, L, H]
    y = S.y.values
    pred = S.loc[te, ['cell', 'j', 'y', 'cond_id', 'stratum', 'temp_set', 'rate']].copy()
    pred.insert(0, 'fold', fold)
    pred.insert(0, 'split', 'S5')
    for m in METHODS:
        pred[m] = ks.fit_gb(X[m][tr], y[tr], X[m][te])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='results/kit')
    ap.add_argument('--out', default='results/kit_selfcal')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--boot', type=int, default=10000)
    args = ap.parse_args()
    pd.set_option('display.width', 250)
    os.makedirs(args.out, exist_ok=True)
    if not os.path.isdir(args.data):
        import zipfile
        zipfile.ZipFile(glob.glob('/kaggle/input/**/kit.zip', recursive=True)[0]).extractall(args.data)
    if not os.path.exists(os.path.join(args.data, 'cells.csv')):
        args.data = os.path.dirname(glob.glob(os.path.join(args.data, '**', 'cells.csv'), recursive=True)[0])
    t0 = time.time()
    S, grid = ks.load(args.data)
    ks.S = S.reset_index(drop=True)
    print(f'{len(ks.S)} samples, {ks.S.cell.nunique()} cells, {ks.S.cond_id.nunique()} conditions; load '
          f'{time.time() - t0:.0f} s', flush=True)
    cells = sorted(ks.S.cell.unique())
    if args.jobs > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(args.jobs) as pool:
            out = pool.starmap(calibrate_cell, [(c, args.data, grid) for c in cells], chunksize=4)
    else:
        out = [calibrate_cell(c, args.data, grid) for c in cells]
    for c, inc, _ in out:
        assert inc.shape == ks.CELLS[c]['inc_raw'].shape, (c, inc.shape, ks.CELLS[c]['inc_raw'].shape)
    summ = pd.DataFrame([s for *_, s in out])
    summ.to_csv(os.path.join(args.out, 'calibration.csv'), index=False)
    print('\n=== self-calibration (label-free): fits per cell, condition diversity')
    print(summ.describe().round(4).to_string())
    print(f'cells with >= 1 fitted block: {(summ.n_fitted > 0).sum()} / {len(summ)}', flush=True)
    add_sc_axis({c: inc for c, inc, _ in out}, grid)

    ids = np.random.default_rng(0).permutation(cells)
    specs = []
    for i in range(5):
        test = list(ids[i::5])
        train = sorted(set(cells) - set(test))
        if not test or not train:
            continue
        specs.append((f'K{i}', test, {ax: ks.fold_grid(train, grid, ax) for ax in ('raw', 'ir', 'sc')}))
    for f, _, g in specs:
        print(f, {ax: (round(float(grid[a]), 3), round(float(grid[b]), 3)) for ax, (a, b) in g.items()})
    if args.jobs > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(args.jobs) as pool:
            res = pool.map(run_fold, specs, chunksize=1)
    else:
        res = [run_fold(s) for s in specs]
    pred = pd.concat(res, ignore_index=True)
    pred.to_csv(os.path.join(args.out, 'predictions.csv'), index=False)
    long = pred.melt(id_vars=['split', 'fold', 'cell', 'j', 'y', 'cond_id', 'stratum', 'temp_set', 'rate'],
                     value_vars=METHODS, var_name='method', value_name='p')
    long['se'] = (long.p - long.y) ** 2
    cr = long.groupby(['split', 'fold', 'cell', 'cond_id', 'stratum', 'temp_set', 'rate', 'method']).agg(
        mse=('se', 'mean')).reset_index()
    cr['rmse'] = np.sqrt(cr.mse) * 100
    ct = ks.cond_table(cr)
    print('\n=== per-cell RMSE x100, mean over cells (S5)')
    print(cr.groupby('method').rmse.mean().reindex(METHODS).round(3).to_string())
    print('-- mean over conditions:', ct.loc['S5'].mean().reindex(METHODS).round(3).to_dict())
    rr = []
    strata = {'all': None, 'cyclic': sorted(ks.S.cond_id[ks.S.stratum == 'cyclic'].unique()),
              'profile': sorted(ks.S.cond_id[ks.S.stratum == 'profile'].unique())}
    for sname, conds in strata.items():
        for num, den in PAIRS:
            rr.append({**ks.ratio(ct, 'S5', num, den, conds, args.boot), 'stratum': sname})
    rr = pd.DataFrame(rr)
    rr.to_csv(os.path.join(args.out, 'ratios.csv'), index=False)
    print('\n=== ratios (geometric mean over conditions, cluster bootstrap 95% CI, sign test over conditions)')
    print(rr.round(3).to_string(index=False))
    print(f'done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
