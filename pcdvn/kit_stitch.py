'''
Stage KS: pre-registered validation of the stitched partial-charge memory (paper 1, sec:stitch) on KIT operational
charges with independent check-up labels. Pre-registration: research_notes/paper1/kit_stitch_prereg.md (fixed before
this file was written); thresholds below are copied from it.

Sample = (cell, check-up j >= 1) of cyclic / profile cells (same sample filter as pcdvn/kit_k0.py); inputs = the causal
history of regular operational charges (cond == 1) before the check-up; label = check-up capacity / 3.0 Ah.
Estimators (GB as pcdvn/stitch_nasa.py): thr, current, hist, stitch (raw axis), stitch-ir (whole-charge IR-compensated
axis, q_ircw), stitch-lin, kscalar (scalar Kalman filter of pcdvn/kstitch.py); references carry and mean.
Voltage grid per fold and axis from TRAINING cells only (label-free). Splits: S5 5-fold by cell (primary), ST
leave-one-temperature-out, SR leave-one-rate-out (reported only). Metric: per-cell RMSE x100; ratios = geometric mean
over the 60 conditions of per-condition ratios, cluster bootstrap CI over conditions, sign test over conditions.

  python pcdvn/kit_stitch.py --data /kaggle/tmp/kit --out results/kit_stitch
'''
import argparse
import glob
import json
import os
import sys
import time
import warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):   # one thread per fold worker (--jobs)
    os.environ.setdefault(_v, '1')
import numpy as np                                                   # noqa: E402
import pandas as pd                                                   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kstitch import ScalarKF, LO, HI, THETA0, FREE                    # noqa: E402

NB = 16
NHIST = 10
WINDOW = 7 * 86400
COND = ['age_type', 'temp', 'chg_rate', 'dischg_rate', 'profile', 'v_min', 'v_max']
AXES = {'raw': 'q_raw', 'ir': 'q_ircw'}
SCAL = ['i_cc', 'v_start', 'v_cc_end', 'q_total', 'temp']
GB_METHODS = ['thr', 'current', 'hist', 'stitch', 'stitch-ir', 'kscalar']
METHODS = GB_METHODS + ['stitch-lin', 'mean', 'carry']
# pre-registered thresholds (kit_stitch_prereg.md section 6)
P0_SHARE, P0_FRAC = 0.25, 0.05
H1_MAX, H2_MAX, H3_MAX, R_MAX, F_BAND = 0.90, 0.85, 1.00, 0.95, (0.90, 1.10)

CELLS, A, S = {}, {}, None          # per-cell charge arrays, per-sample arrays, sample table (shared with fork workers)


# ----------------------------------------------------------------------------------------------- data and samples
def covered(Q, grid):
    '''First and last covered grid voltage of every charge (NaN for a charge that covers no grid point).'''
    f = np.isfinite(Q)
    any_ = f.any(1)
    first = np.where(any_, grid[np.argmax(f, 1)], np.nan)
    last = np.where(any_, grid[Q.shape[1] - 1 - np.argmax(f[:, ::-1], 1)], np.nan)
    return first, last


def load(data):
    '''Per-cell regular-charge arrays (CELLS), per-sample snapshots (A) and the sample table.'''
    cells = pd.read_csv(os.path.join(data, 'cells.csv'))
    cu = pd.read_csv(os.path.join(data, 'cu.csv'))
    off = cells.offset_s.dropna()
    mode = off.round(-1).mode().iloc[0] if len(off) else np.nan
    bad = cells[(cells.offset_s - mode).abs() > 300].cell.tolist()
    print(f'clock offset mode {mode:.0f} s; cells with a different offset (dropped): {bad}')
    cells = cells[~cells.cell.isin(bad) & cells.age_type.isin([2, 3])].copy()
    cells['cond_id'] = cells[COND].astype(str).agg('|'.join, axis=1)
    rows, snaps, grid, n_temp = [], [], None, 0
    for _, c in cells.iterrows():
        f = os.path.join(data, f'{c.cell}.npz')
        u = cu[cu.cell == c.cell].sort_values('t')
        if not os.path.exists(f) or len(u) < 3:
            continue
        d = dict(np.load(f))
        if 't1' not in d or len(d['t1']) == 0:
            continue
        reg = np.flatnonzero(d['cond'] == 1)
        reg = reg[np.argsort(d['t1'][reg], kind='stable')]
        if len(reg) == 0:
            continue
        grid = d['grid'].astype(float)
        cd = {'t0': d['t0'][reg].astype(float), 't1': d['t1'][reg].astype(float),
              'scal': np.stack([d[k][reg] for k in SCAL], 1).astype(float)}
        for ax, key in AXES.items():
            Q = d[key][reg].astype(float)
            cd[f'inc_{ax}'] = np.diff(Q, axis=1).astype(np.float32)
            cd[f'first_{ax}'], cd[f'last_{ax}'] = covered(Q, grid)
            ff = np.where(np.isfinite(cd[f'inc_{ax}']), np.arange(len(reg))[:, None], -1)
            cd[f'ff_{ax}'] = np.maximum.accumulate(ff, axis=0)      # index of the latest charge covering each increment
        CELLS[c.cell] = cd
        thr = np.cumsum(cd['scal'][:, SCAL.index('q_total')])
        rate = min((1, 3, 5), key=lambda r: abs(r - np.median(cd['scal'][:, 0])))
        caps, ts = u.cap.values / 3.0, u.t.values
        G1 = cd['inc_raw'].shape[1]
        for j in range(1, len(u)):
            k = int(np.searchsorted(cd['t1'], ts[j], side='left')) - 1      # last regular charge ending before CU j
            if k < 0 or cd['t1'][k] < ts[j] - WINDOW:
                continue
            if abs(cd['scal'][k, SCAL.index('temp')] - c.temp) > 8:
                n_temp += 1
                continue
            s = {}
            for ax in AXES:
                li = cd[f'ff_{ax}'][k]
                inc = cd[f'inc_{ax}']
                s[f'mem_{ax}'] = np.where(li >= 0, inc[np.clip(li, 0, None), np.arange(inc.shape[1])], np.nan)
                s[f'seen_{ax}'] = np.where(li >= 0, cd['t1'][np.clip(li, 0, None)], np.nan)
            p = np.arange(max(0, k - NHIST), k)
            pi = np.full((NHIST, G1), np.nan, np.float32)
            ps = np.full((NHIST, len(SCAL)), np.nan)
            pi[NHIST - len(p):], ps[NHIST - len(p):] = cd['inc_raw'][p], cd['scal'][p]
            s.update({'last_inc': cd['inc_raw'][k], 'last_scal': cd['scal'][k], 'prev_inc': pi, 'prev_scal': ps})
            snaps.append(s)
            rows.append({'cell': c.cell, 'j': j, 'k': k, 'y': caps[j], 'carry': caps[j - 1], 't_cu': ts[j],
                         'thr': thr[k], 'hours': (ts[j] - cd['t0'][0]) / 3600, 'temp_set': int(c.temp), 'rate': rate,
                         'age_type': int(c.age_type), 'stratum': 'cyclic' if c.age_type == 2 else 'profile',
                         'cond_id': c.cond_id, 'n_charges': k + 1, 'last_age_h': (ts[j] - cd['t1'][k]) / 3600})
    df = pd.DataFrame(rows)
    print(f'samples dropped by the temperature guard: {n_temp}')
    for key in snaps[0]:
        A[key] = np.stack([s[key] for s in snaps]).astype(np.float64)
    var = {c: np.nanpercentile(CELLS[c]['first_raw'], 75) - np.nanpercentile(CELLS[c]['first_raw'], 25)
           for c in df.cell.unique()}
    df['win_iqr'] = df.cell.map(var)
    return df, grid


# ----------------------------------------------------------------------------------------------- grids and features
def fold_grid(train_cells, grid, ax):
    '''Label-free grid from training cells: 10th pct of per-cell median first covered voltage, 90th pct of per-cell
    median last covered voltage (capped 4.19 V), snapped to the stored grid. Returns increment index range [a, b).'''
    lo = np.nanpercentile([np.nanmedian(CELLS[c][f'first_{ax}']) for c in train_cells], 10)
    hi = min(np.nanpercentile([np.nanmedian(CELLS[c][f'last_{ax}']) for c in train_cells], 90), 4.19)
    a = int(np.argmin(np.abs(grid - lo)))
    b = int(np.argmin(np.abs(grid - hi)))
    if grid[b] > hi + 1e-9 and b > 0:
        b -= 1
    if not np.isfinite(lo) or not np.isfinite(hi) or grid[b] - grid[a] < 0.06 - 1e-9:
        a, b = 0, len(grid) - 1
    return a, b


def edges(a, b):
    return np.unique(np.linspace(a, b, min(NB, b - a) + 1).round().astype(int))


def bins(X, e):
    '''Sum of increments per bin (last axis), NaN unless every increment of the bin is finite.'''
    return np.stack([X[..., lo:hi].sum(-1) for lo, hi in zip(e[:-1], e[1:])], -1)


def preflight(rows, a, b, ax):
    '''Inputs only: increments the memory covers but the last charge does not.'''
    if ax == 'raw':
        last = np.isfinite(A['last_inc'][rows, a:b])
    else:
        last = np.isfinite(np.stack([CELLS[c]['inc_ir'][k, a:b] for c, k in zip(S.cell.values[rows], S.k.values[rows])]))
    mem = np.isfinite(A[f'mem_{ax}'][rows, a:b])
    ext = (mem & ~last).sum(1)
    return ext > 0, ext / (b - a)


def features(grids):
    a, b = grids['raw']
    e = edges(a, b)
    T = np.c_[S.thr.values, S.hours.values]
    L = np.c_[bins(A['last_inc'], e), A['last_scal']]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        H = np.nanmean(np.concatenate([bins(A['prev_inc'], e), A['prev_scal']], -1), axis=1)
    out = {'thr': T, 'current': np.c_[T, L], 'hist': np.c_[T, L, H]}
    tot = {}
    for ax, name in (('raw', 'stitch'), ('ir', 'stitch-ir')):
        a, b = grids[ax]
        e = edges(a, b)
        mb = bins(A[f'mem_{ax}'], e)
        seen = np.stack([A[f'seen_{ax}'][:, lo:hi].min(1) for lo, hi in zip(e[:-1], e[1:])], 1)
        age = (S.t_cu.values[:, None] - seen) / 3600
        tot[ax] = A[f'mem_{ax}'][:, a:b].sum(1)
        out[name] = np.c_[T, L, mb, age, tot[ax]]
    return out, tot['raw']


# ----------------------------------------------------------------------------------------------- kscalar
class Ctx:
    def __init__(self, train_cells, a, b):
        first = np.concatenate([CELLS[c]['inc_raw'][:10, a:b] for c in train_cells]).astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            inc = np.nanmean(first, 0)
        ok = np.isfinite(inc)
        inc = np.interp(np.arange(len(inc)), np.flatnonzero(ok), inc[ok]) if ok.any() else np.full(len(inc), 1e-3)
        inc = np.clip(inc, 1e-6, None)
        self.prior, self.shape = inc, inc / inc.sum()
        self.m_inc = float(np.nanmean(np.abs(first))) if np.isfinite(first).any() else 1e-3


def run_kf(cell, a, b, ctx, theta):
    '''Scalar Kalman filter over all regular charges of one cell; features (estimate, sd) after every charge.'''
    inc = CELLS[cell]['inc_raw'][:, a:b].astype(float)
    kf = ScalarKF(ctx.prior, theta, ctx.m_inc)
    fine = np.full(b - a, np.nan)
    feats = np.empty((len(inc), 2))
    for k in range(len(inc)):
        kf.predict()
        y = inc[k]
        f = np.flatnonzero(np.isfinite(y))
        if len(f) >= 2:
            i0, i1 = f[0], f[-1] + 1
            if np.isfinite(y[i0:i1]).all():
                frac = fine / fine.sum() if np.isfinite(fine).all() and fine.sum() > 0 else ctx.shape
                if frac[i0:i1].sum() >= 0.05:
                    kf.update(i0, i1, np.nan_to_num(y), frac)
            ok = np.isfinite(y)
            fine[ok] = np.where(np.isfinite(fine[ok]), 0.7 * fine[ok] + 0.3 * y[ok], y[ok])
        feats[k] = kf.features()
    return feats, kf.ll


def fit_kscalar(train_cells, a, b, ctx, seed):
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    fit_cells = sorted(rng.choice(sorted(train_cells), min(5, len(train_cells)), replace=False))
    free, t0 = FREE['kscalar'], THETA0['kscalar']

    def full(x):
        t = t0.copy()
        t[free] = x
        return t

    def nll(x):
        with np.errstate(all='ignore'):
            v = -sum(run_kf(c, a, b, ctx, full(x))[1] for c in fit_cells)
        return v if np.isfinite(v) else 1e30
    x0 = t0[free]
    simplex = np.clip(x0 + np.vstack([np.zeros(len(free)), 0.7 * np.eye(len(free))]), LO[free], HI[free])
    res = minimize(nll, x0, method='Nelder-Mead', bounds=list(zip(LO[free], HI[free])),
                   options={'maxiter': 80, 'xatol': 0.05, 'fatol': 0.5, 'initial_simplex': simplex})
    return full(np.clip(res.x, LO[free], HI[free])), int(res.nfev)


# ----------------------------------------------------------------------------------------------- one fold
def fit_gb(xtr, ytr, xte):
    from sklearn.ensemble import HistGradientBoostingRegressor
    keep = [j for j in range(xtr.shape[1]) if len(np.unique(xtr[np.isfinite(xtr[:, j]), j])) > 1]
    if not keep:
        return np.full(len(xte), ytr.mean())
    gb = HistGradientBoostingRegressor(max_iter=200, min_samples_leaf=5, random_state=0)
    return gb.fit(xtr[:, keep], ytr).predict(xte[:, keep])


def run_fold(spec):
    split, fold, test_cells, grids, threads = spec
    from threadpoolctl import threadpool_limits
    t_start = time.time()
    with threadpool_limits(threads):
        te = S.cell.isin(test_cells).values
        tr = ~te
        train_cells = sorted(S.cell[tr].unique())
        X, total = features(grids)
        a, b = grids['raw']
        ctx = Ctx(train_cells, a, b)
        theta, nfev = fit_kscalar(train_cells, a, b, ctx, seed=0)
        kc = np.full((len(S), 2), np.nan)
        for c in S.cell.unique():
            rows = np.flatnonzero(S.cell.values == c)
            with np.errstate(all='ignore'):
                feats, _ = run_kf(c, a, b, ctx, theta)
            kc[rows] = feats[S.k.values[rows]]
        X['kscalar'] = np.c_[X['current'], kc]
        y = S.y.values
        p = {m: fit_gb(X[m][tr], y[tr], X[m][te]) for m in GB_METHODS}
        ok = tr & np.isfinite(total)
        if ok.sum() >= 10:
            sl, ic = np.polyfit(total[ok], y[ok], 1)
            p['stitch-lin'] = np.where(np.isfinite(total[te]), sl * total[te] + ic, np.nan)
        else:
            p['stitch-lin'] = np.full(te.sum(), np.nan)
        p['mean'] = np.full(te.sum(), y[tr].mean())
        p['carry'] = S.carry.values[te]
    pred = S.loc[te, ['cell', 'j', 'y', 'hours', 'cond_id', 'stratum', 'temp_set', 'rate']].copy()
    pred.insert(0, 'fold', fold)
    pred.insert(0, 'split', split)
    for m in METHODS:
        pred[m] = p[m]
    info = {'split': split, 'fold': fold, 'n_test_cells': len(test_cells), 'n_train_cells': len(train_cells),
            'kscalar_theta': np.round(np.exp(theta), 8).tolist(), 'kscalar_nfev': nfev,
            'seconds': round(time.time() - t_start, 1)}
    return pred, info


# ----------------------------------------------------------------------------------------------- statistics
def cond_table(cr):
    return cr.groupby(['split', 'cond_id', 'stratum', 'method']).rmse.mean().unstack('method')


def ratio(ct, split, num, den, conds=None, boot=10000):
    t = ct.loc[split]
    if conds is not None:
        t = t[t.index.get_level_values('cond_id').isin(conds)]
    r = (t[num] / t[den]).values
    r = r[np.isfinite(r) & (r > 0)]
    out = {'split': split, 'num': num, 'den': den, 'n_cond': len(r)}
    if len(r) == 0:
        return {**out, 'ratio': np.nan, 'lo': np.nan, 'hi': np.nan, 'better': 0, 'sign_p': np.nan}
    from scipy.stats import binomtest
    lr = np.log(r)
    idx = np.random.default_rng(0).integers(0, len(r), (boot, len(r)))
    bs = np.exp(lr[idx].mean(1))
    k, n = int((r < 1).sum()), int((r != 1).sum())
    return {**out, 'ratio': float(np.exp(lr.mean())), 'lo': float(np.percentile(bs, 2.5)),
            'hi': float(np.percentile(bs, 97.5)), 'better': k, 'sign_p': float(binomtest(k, n).pvalue) if n else np.nan}


def fmt(r):
    return (f'{r["num"]}/{r["den"]} {r["ratio"]:.3f} [{r["lo"]:.3f}, {r["hi"]:.3f}], better in {r["better"]}/'
            f'{r["n_cond"]} conditions, sign p {r["sign_p"]:.2g}')


# ----------------------------------------------------------------------------------------------- main
def main():
    global S
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='results/kit')
    ap.add_argument('--out', default='results/kit_stitch')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--boot', type=int, default=10000)
    args = ap.parse_args()
    pd.set_option('display.width', 250)
    os.makedirs(args.out, exist_ok=True)
    if not os.path.isdir(args.data):     # on Kaggle: the extraction kernel's output kit.zip is attached as a source
        import zipfile
        zipfile.ZipFile(glob.glob('/kaggle/input/**/kit.zip', recursive=True)[0]).extractall(args.data)
    t_start = time.time()
    S, grid = load(args.data)
    S = S.reset_index(drop=True)
    n_cond = S.cond_id.nunique()
    print(f'{len(S)} samples, {S.cell.nunique()} cells, {n_cond} conditions (expected 60); stored grid '
          f'{grid[0]:.2f}-{grid[-1]:.2f} V ({len(grid)} points); by stratum:',
          S.groupby('stratum').cell.nunique().to_dict(), '| by temperature:', S.groupby('temp_set').cell.nunique().to_dict(),
          '| by rate:', S.groupby('rate').cell.nunique().to_dict(), f'| load {time.time() - t_start:.0f} s', flush=True)

    ids = np.random.default_rng(0).permutation(sorted(S.cell.unique()))
    splits = [('S5', f'K{i}', list(ids[i::5])) for i in range(5)]
    splits += [('ST', f'T{v}', sorted(S.cell[S.temp_set == v].unique())) for v in sorted(S.temp_set.unique())]
    splits += [('SR', f'R{v}', sorted(S.cell[S.rate == v].unique())) for v in sorted(S.rate.unique())]
    specs, grows = [], []
    for split, fold, test_cells in splits:
        train_cells = sorted(set(S.cell) - set(test_cells))
        if not test_cells or not train_cells:
            print(f'skip {split} {fold}: empty train or test')
            continue
        g = {ax: fold_grid(train_cells, grid, ax) for ax in AXES}
        specs.append((split, fold, test_cells, g, 1))
        grows.append({'split': split, 'fold': fold, **{f'{ax}_{e}': round(float(grid[g[ax][i]]), 3)
                                                        for ax in AXES for i, e in enumerate(('lo', 'hi'))}})
    gdf = pd.DataFrame(grows)
    gdf.to_csv(os.path.join(args.out, 'grids.csv'), index=False)
    print('\n=== voltage grids per fold (training cells only, label-free)')
    print(gdf.to_string(index=False))

    # P0 pre-flight: inputs only, before any model is fitted
    pre = []
    for split, fold, test_cells, g, _ in specs:
        rows = np.flatnonzero(S.cell.isin(test_cells).values)
        for ax in AXES:
            ext, frac = preflight(rows, *g[ax], ax)
            pre.append(pd.DataFrame({'split': split, 'fold': fold, 'axis': ax, 'cell': S.cell.values[rows],
                                     'j': S.j.values[rows], 'stratum': S.stratum.values[rows], 'extended': ext,
                                     'ext_frac': frac}))
    pre = pd.concat(pre)
    pre.to_csv(os.path.join(args.out, 'preflight.csv'), index=False)
    print('\n=== P0 pre-flight (inputs only): share of samples whose memory extends the last charge, mean extended '
          'fraction of the grid')
    print(pre.groupby(['split', 'axis', 'stratum'])[['extended', 'ext_frac']].mean().round(3).to_string())
    p5 = pre[(pre.split == 'S5') & (pre.axis == 'raw')]
    p0_share, p0_frac = float(p5.extended.mean()), float(p5.ext_frac.mean())
    p0 = p0_share >= P0_SHARE and p0_frac >= P0_FRAC
    print(f'P0 (S5, raw axis): share {p0_share:.3f} (>= {P0_SHARE}), mean extended fraction {p0_frac:.3f} '
          f'(>= {P0_FRAC}) -> {"PASS" if p0 else "FAIL"}', flush=True)
    S.to_csv(os.path.join(args.out, 'samples.csv'), index=False)

    if args.jobs > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(args.jobs) as pool:
            res = pool.map(run_fold, specs, chunksize=1)
    else:
        res = [run_fold(s) for s in specs]
    for _, info in res:
        print('fold', info, flush=True)
    pred = pd.concat([r[0] for r in res], ignore_index=True)
    pred.to_csv(os.path.join(args.out, 'predictions.csv'), index=False)
    long = pred.melt(id_vars=['split', 'fold', 'cell', 'j', 'y', 'cond_id', 'stratum', 'temp_set', 'rate'],
                     value_vars=METHODS, var_name='method', value_name='p')
    long['se'] = (long.p - long.y) ** 2
    cr = long.groupby(['split', 'fold', 'cell', 'cond_id', 'stratum', 'temp_set', 'rate', 'method']).agg(
        mse=('se', 'mean'), n=('y', 'size'), coverage=('p', lambda v: float(np.isfinite(v).mean()))).reset_index()
    cr['rmse'] = np.sqrt(cr.mse) * 100
    cr.drop(columns='mse').to_csv(os.path.join(args.out, 'cells_rmse.csv'), index=False)
    ct = cond_table(cr)
    ct.reset_index().to_csv(os.path.join(args.out, 'conditions.csv'), index=False)

    cols = METHODS
    print('\n=== per-cell RMSE x100: mean over cells | mean over conditions, per split and stratum')
    t1 = cr.groupby(['split', 'stratum', 'method']).rmse.mean().unstack('method')[cols]
    t2 = ct.groupby(['split', 'stratum']).mean()[cols]
    t1a = cr.groupby(['split', 'method']).rmse.mean().unstack('method')[cols].assign(stratum='all')
    print(pd.concat([t1, t1a.set_index('stratum', append=True)]).sort_index().round(2).to_string())
    print('-- mean over conditions')
    print(pd.concat([t2, ct.groupby('split').mean()[cols].assign(stratum='all').set_index('stratum', append=True)])
          .sort_index().round(2).to_string())
    print('-- by temperature (S5 and ST)')
    print(cr[cr.split.isin(['S5', 'ST'])].groupby(['split', 'temp_set', 'method']).rmse.mean().unstack('method')[cols]
          .round(2).to_string())
    print('-- stitch-lin coverage (share of samples with a finite stitched total):',
          cr[cr.method == 'stitch-lin'].groupby('split').coverage.mean().round(3).to_dict())

    # condition-level window variability (inputs only) and the lowest-variability third
    cv = S.groupby('cond_id').apply(lambda d: d.groupby('cell').win_iqr.first().median()).sort_index()
    cv = cv.sort_values(kind='stable')
    low = list(cv.index[:int(round(len(cv) / 3))])
    strata = {'all': None, 'cyclic': sorted(S.cond_id[S.stratum == 'cyclic'].unique()),
              'profile': sorted(S.cond_id[S.stratum == 'profile'].unique()), 'lowvar': low}
    pairs = [('stitch', 'hist'), ('stitch', 'current'), ('stitch', 'kscalar'), ('stitch', 'thr'),
             ('stitch-ir', 'hist'), ('stitch-ir', 'current'), ('stitch-ir', 'stitch'), ('hist', 'current'),
             ('kscalar', 'current'), ('stitch-lin', 'current')]
    rr = []
    for split in ct.index.get_level_values('split').unique():
        for sname, conds in strata.items():
            for num, den in pairs:
                rr.append({**ratio(ct, split, num, den, conds, args.boot), 'stratum': sname})
    rr = pd.DataFrame(rr)
    rr.to_csv(os.path.join(args.out, 'ratios.csv'), index=False)
    print('\n=== ratios: geometric mean over conditions of per-condition RMSE ratios, 95% cluster-bootstrap CI')
    print(rr.round(3).to_string(index=False))

    def get(split, num, den, stratum='all'):
        q = rr[(rr.split == split) & (rr.num == num) & (rr.den == den) & (rr.stratum == stratum)]
        return q.iloc[0].to_dict() if len(q) else {'ratio': np.nan, 'lo': np.nan, 'hi': np.nan, 'better': 0,
                                                  'n_cond': 0, 'sign_p': np.nan, 'num': num, 'den': den}
    from scipy.stats import spearmanr
    s5 = ct.loc['S5'].reset_index().set_index('cond_id')
    lr = np.log(s5['stitch'] / s5['hist'])
    rho = spearmanr(cv.reindex(lr.index), lr) if len(lr) > 2 else None

    h1, h2, h3 = get('S5', 'stitch', 'hist'), get('S5', 'stitch', 'current'), get('S5', 'stitch', 'kscalar')
    fr, rob = get('S5', 'stitch', 'hist', 'lowvar'), get('ST', 'stitch', 'hist')
    v = {'P0': bool(p0),
         'H1': bool(h1['ratio'] <= H1_MAX and h1['hi'] < 1),
         'H2': bool(h2['ratio'] <= H2_MAX),
         'H3': bool(h3['ratio'] <= H3_MAX),
         'F': bool(F_BAND[0] <= fr['ratio'] <= F_BAND[1]),
         'R': bool(rob['ratio'] <= R_MAX)}
    if not v['P0']:
        verdict = 'UNINFORMATIVE'
    elif not v['H1']:
        verdict = 'NULL'
    elif v['F'] and v['R']:
        verdict = 'POSITIVE'
    else:
        verdict = 'PARTIAL'
    ok = lambda b: 'PASS' if b else 'FAIL'                                  # noqa: E731
    print('\n=== GO / NO-GO (pre-registered: research_notes/paper1/kit_stitch_prereg.md)')
    print(f'  P0 informativeness (inputs only): share {p0_share:.3f} (>= {P0_SHARE}), extended fraction {p0_frac:.3f} '
          f'(>= {P0_FRAC}) -> {ok(v["P0"])}')
    print(f'  H1 primary  S5 {fmt(h1)} (<= {H1_MAX}, CI hi < 1) -> {ok(v["H1"])}')
    print(f'  H2          S5 {fmt(h2)} (<= {H2_MAX}) -> {ok(v["H2"])}')
    print(f'  H3          S5 {fmt(h3)} (<= {H3_MAX}) -> {ok(v["H3"])}')
    print(f'  F  lowvar   S5 {fmt(fr)} (in {list(F_BAND)}) -> {ok(v["F"])}')
    print(f'  R  temp-out ST {fmt(rob)} (<= {R_MAX}) -> {ok(v["R"])}')
    print(f'  reported, not gated: SR {fmt(get("SR", "stitch", "hist"))}')
    print(f'  reported, not gated: S5 cyclic {fmt(get("S5", "stitch", "hist", "cyclic"))}')
    print(f'  reported, not gated: S5 profile {fmt(get("S5", "stitch", "hist", "profile"))}')
    if rho is not None:
        print(f'  supporting: Spearman(window variability, log stitch/hist) over {len(lr)} conditions '
              f'rho {rho.statistic:.3f}, p {rho.pvalue:.2g} (expected negative)')
    print(f'  VERDICT: {verdict}', v)
    json.dump({'verdict': verdict, 'gates': v, 'P0_share': p0_share, 'P0_frac': p0_frac,
               'H1': h1, 'H2': h2, 'H3': h3, 'F': fr, 'R': rob, 'SR': get('SR', 'stitch', 'hist'),
               'spearman': None if rho is None else [float(rho.statistic), float(rho.pvalue)],
               'lowvar_conditions': low, 'n_samples': len(S), 'n_cells': int(S.cell.nunique()), 'n_conditions': n_cond,
               'folds': [r[1] for r in res]}, open(os.path.join(args.out, 'verdict.json'), 'w'), indent=1, default=str)
    print(f'done in {(time.time() - t_start) / 60:.1f} min')


if __name__ == '__main__':
    main()
