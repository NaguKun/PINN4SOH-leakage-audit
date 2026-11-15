'''
Stage PI13: large bake-off of refinements around pi4-dlc / G1 (research_notes/paper1/pi13_prereg.md).
This file fits the per-fold COMPONENTS of the fitted variants V00..V12 (prereg §2): the ridge anchor and the residual learners
(gp, mlpA = seeds 0-4, mlpB = seeds 5-9, gb, et, knn) predicted on the test inputs under the four clip rules (c0, q2, q5, th), plus
fold statistics (rq95, rq80, d_norm, rate95). All configurations (V, C, M, K, S, P) are built offline by pcdvn/pi13_eval.py.
Reuses the frozen pi12 feature builder / loaders (pi12.py is imported unchanged and hash-checked).

  python pcdvn/pi13.py run --tasks kit,evtol --variants V00,V01,V02 --out results/pi13_deva --jobs 4         (Kaggle, DEV)
  python pcdvn/pi13.py heldout --frozen research_notes/paper1/pi13_frozen.json --out results/pi13_ho --jobs 4 (Kaggle, ONCE)
  smoke (local): --synthetic replaces every label by a synthetic function of throughput before any fit
'''
import argparse
import hashlib
import json
import os
import sys
import time
import warnings
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np                                                   # noqa: E402
import pandas as pd                                                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kshift as K                                                    # noqa: E402
import pi3 as P3                                                      # noqa: E402
import pi12 as P12                                                    # noqa: E402

PI12_SHA = '1953494cde5fb83ee1ccedd0643911e017cc0a13c13ddcfe6460db5c932b1bd8'
F_DL = list(P3.F_DL)
T = ['x_thr', 'x_hours']
Q2_LAST = list(P3.Q2_LAST)
Q2_H = list(P3.Q2_H)
REL = ['Q2_cd0x_h_rel', 'Q2_k3_h_rel', 'Q2_cdax_h_rel']
drop = lambda cols, rm: [c for c in cols if c not in rm]
# variant -> (input columns, anchor alpha (None = RidgeCV), target 'add' | 'log')       prereg §2 V
VARIANTS = {
    'V00': (F_DL + T, None, 'add'),
    'V01': (F_DL, None, 'add'),
    'V02': (drop(F_DL, Q2_LAST) + T, None, 'add'),
    'V03': (drop(F_DL, Q2_H) + T, None, 'add'),
    'V04': (drop(F_DL, REL) + T, None, 'add'),
    'V05': (drop(F_DL, ['span', 'span_h']) + T, None, 'add'),
    'V06': (drop(F_DL, ['dlogR30_h', 'invT']) + T, None, 'add'),
    'V07': (F_DL + ['x_thr'], None, 'add'),
    'V08': (F_DL + ['x_hours'], None, 'add'),
    'V09': (F_DL + ['l_thr', 'l_hours'], None, 'add'),
    'V10': (F_DL + T, 100.0, 'add'),
    'V11': (F_DL + T, 1000.0, 'add'),
    'V12': (F_DL + T, None, 'log'),
}
CLIPS = ['c0', 'q2', 'q5', 'th']
COMPS = ['ridge', 'gp', 'mlpA', 'mlpB', 'gb', 'et', 'knn']


# ----------------------------------------------------------------------------------------------- clipping (prereg §2 C)
def clip_rule(xtr, xte, rule):
    if rule == 'c0':
        return P3.clip_to_train(xtr, xte)                               # exactly the pi4-dlc clip
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        if rule in ('q2', 'q5'):
            q = 2.0 if rule == 'q2' else 5.0
            lo, hi = np.nanpercentile(xtr, q, 0), np.nanpercentile(xtr, 100 - q, 0)
        else:
            lo, hi = np.nanmin(xtr, 0), np.nanmax(xtr, 0)
    lo = np.where(np.isfinite(lo), lo, -np.inf)
    hi = np.where(np.isfinite(hi), hi, np.inf)
    if rule in ('q2', 'q5'):
        return np.where(np.isfinite(xte), np.clip(xte, lo, hi), np.nan)
    s = 0.1 * (hi - lo)
    s = np.where(np.isfinite(s) & (s > 0), s, 1.0)
    with np.errstate(all='ignore'):
        up = hi + s * np.tanh((xte - hi) / s)
        dn = lo + s * np.tanh((xte - lo) / s)
    out = np.where(xte > hi, up, np.where(xte < lo, dn, xte))
    return np.where(np.isfinite(xte), out, np.nan)


# ----------------------------------------------------------------------------------------------- components
def components(xtr, ytr, xtes, alpha, target):
    '''Anchor + residual learners fitted ONCE on the training rows, predicted on every clipped test matrix in xtes (dict).
    The calls replicate kshift.ridge / gp_resid / mlp_resid / gb_reg exactly (same preprocessing, seeds, hyper-parameters).'''
    from sklearn.linear_model import RidgeCV, Ridge
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    from sklearn.neural_network import MLPRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
    from sklearn.neighbors import KNeighborsRegressor
    preps = {c: K.prep(xtr, x) for c, x in xtes.items()}
    a = preps['c0'][0]
    bs = {c: p[1] for c, p in preps.items()}
    out = {c: {} for c in xtes}
    m = RidgeCV(alphas=np.logspace(-3, 3, 13)) if alpha is None else Ridge(alpha=alpha)
    m.fit(a, ytr)
    ptr = m.predict(a)
    for c in xtes:
        out[c]['ridge'] = m.predict(bs[c])
    if target == 'add':
        r = ytr - ptr
    else:
        r = np.log(ytr / np.maximum(ptr, 1e-3))
    # gp (kshift.gp_resid, seed 0, nmax 1200)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(a), min(1200, len(a)), replace=False)
    kern = ConstantKernel(1e-4, (1e-7, 1e-1)) * RBF(np.ones(a.shape[1]) * 3.0, (0.3, 100.0)) + WhiteKernel(1e-4, (1e-7, 1e-2))
    g = GaussianProcessRegressor(kern, normalize_y=False, random_state=0, n_restarts_optimizer=0).fit(a[idx], r[idx])
    for c in xtes:
        out[c]['gp'] = g.predict(bs[c])
    # mlp (kshift.mlp_resid; seeds 0-4 -> mlpA, 5-9 -> mlpB)
    ps = {c: [] for c in xtes}
    for s in range(10):
        mm = MLPRegressor(hidden_layer_sizes=(32, 32), alpha=1e-3, learning_rate_init=1e-3, max_iter=600, early_stopping=True,
                          random_state=s).fit(a, r * 10)
        for c in xtes:
            ps[c].append(mm.predict(bs[c]) / 10)
    for c in xtes:
        out[c]['mlpA'] = np.mean(ps[c][:5], 0)
        out[c]['mlpB'] = np.mean(ps[c][5:], 0)
    # gb (kshift.gb_reg, raw inputs with NaN)
    keep = [j for j in range(xtr.shape[1]) if len(np.unique(xtr[np.isfinite(xtr[:, j]), j])) > 1]
    gb = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0,
                                       random_state=0).fit(xtr[:, keep], r)
    for c in xtes:
        out[c]['gb'] = gb.predict(xtes[c][:, keep])
    et = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=1).fit(a, r)
    kn = KNeighborsRegressor(n_neighbors=10).fit(a, r)
    for c in xtes:
        out[c]['et'] = et.predict(bs[c])
        out[c]['knn'] = kn.predict(bs[c])
    stats = {'rq95': float(np.percentile(np.abs(r), 95)), 'rq80': float(np.percentile(np.abs(r), 80))}
    return out, stats


def design(W, rows, cols):
    X = pd.DataFrame(index=range(len(rows)))
    for c in cols:
        if c == 'l_thr':
            X[c] = np.log1p(np.maximum(W['x_thr'].values, 0))
        elif c == 'l_hours':
            X[c] = np.log1p(np.maximum(W['x_hours'].values, 0))
        else:
            X[c] = W[c].values
    return X.values.astype(float)


def rate95(rows, tr):
    '''95th percentile over consecutive training samples (per cell, j order) of max(0, -dy) / dthr (dthr > 0).'''
    d = rows[tr].sort_values(['cell', 'j'])
    dy = d.groupby('cell').y.diff().values
    dt = d.groupby('cell').thr.diff().values
    ok = np.isfinite(dy) & np.isfinite(dt) & (dt > 0)
    v = np.maximum(0, -dy[ok]) / dt[ok]
    return float(np.percentile(v, 95)) if len(v) else 0.0


# ----------------------------------------------------------------------------------------------- tasks
def run_fold(task):
    ds, (split, fold, te_cells, tr_cells), variants = task
    from threadpoolctl import threadpool_limits
    t0 = time.time()
    S = P12.D[ds]['S']
    with threadpool_limits(1):
        rows = S[S.cell.isin(set(te_cells) | set(tr_cells))].reset_index(drop=True)
        W = P12.feats(ds, tr_cells, rows[['cell', 'j', 'k', 'y', 'thr', 'hours']])
        tf = time.time() - t0
        tr = rows.cell.isin(set(tr_cells)).values
        te = rows.cell.isin(set(te_cells)).values
        y = rows.y.values.astype(float)
        cells = rows.cell.values
        out = rows.loc[te, ['cell', 'j', 'y', 'thr']].reset_index(drop=True).rename(columns={'thr': 'x_thr'})
        out.insert(0, 'fold', fold)
        out.insert(0, 'split', split)
        out.insert(0, 'dataset', ds)
        out['rate95'] = rate95(rows, tr)
        cols = {}
        for v in variants:
            vc, alpha, target = VARIANTS[v]
            X = design(W, rows, vc)
            xtes = {c: clip_rule(X[tr], X[te], c) for c in CLIPS}
            comp, st = components(X[tr], y[tr], xtes, alpha, target)
            for c in CLIPS:
                for k in COMPS:
                    cols[f'{v}|{c}|{k}'] = comp[c][k]
            cols[f'{v}|dnorm'] = P12.dnorm(X[tr], cells[tr], xtes['c0'])
            cols[f'{v}|rq95'] = np.full(int(te.sum()), st['rq95'])
            cols[f'{v}|rq80'] = np.full(int(te.sum()), st['rq80'])
        out = pd.concat([out, pd.DataFrame(cols)], axis=1)
    info = {'dataset': ds, 'split': split, 'fold': fold, 'variants': variants, 'n_train_rows': int(tr.sum()),
            'n_test_rows': int(te.sum()), 'feat_s': round(tf, 1), 'seconds': round(time.time() - t0, 1)}
    print('fold', info, flush=True)
    return out, info


def pool_run(work, jobs):
    if jobs > 1 and len(work) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(jobs) as pool:
            return pool.map(run_fold, work, chunksize=1)
    return [run_fold(t) for t in work]


def synthesize(ds):
    '''Smoke / dry-run only: replace every label of dataset ds by a deterministic synthetic function of throughput.'''
    S = P12.D[ds]['S']
    rng = np.random.default_rng(1)
    t = S.groupby('cell').thr.transform(lambda x: x / max(float(x.max()), 1e-9)).values
    S['y'] = 1.0 - 0.15 * t + 0.01 * rng.standard_normal(len(S))
    P12.D[ds]['y0'] = {c: 1.0 for c in P12.D[ds]['cellset']}
    print(f'{ds}: labels replaced by SYNTHETIC values', flush=True)


def me_sha():
    P12.check_hashes()
    h12 = hashlib.sha256(open(os.path.join(HERE, 'pi12.py'), 'rb').read()).hexdigest()
    assert h12 == PI12_SHA, f'pi12.py differs from the frozen version ({h12})'
    me = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
    print('pi12.py verified | pi13.py sha256', me, flush=True)
    return me


def collect(res, out, me, extra):
    L = pd.concat([r[0] for r in res], ignore_index=True)
    L.to_csv(os.path.join(out, 'long.csv'), index=False)
    json.dump({'pi13_sha256': me, **extra, 'folds': [r[1] for r in res]}, open(os.path.join(out, 'folds.json'), 'w'),
              indent=1, default=str)
    print('rows', len(L), 'columns', L.shape[1], flush=True)


def run(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True, help='comma list of kit,evtol')
    ap.add_argument('--variants', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--kit', default='/kaggle/tmp/kit5')
    ap.add_argument('--evtol', default='/kaggle/tmp/evkit')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--limit_cells', type=int, default=0)
    ap.add_argument('--limit_folds', type=int, default=0)
    ap.add_argument('--synthetic', action='store_true')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    me = me_sha()
    vs = a.variants.split(',')
    assert all(v in VARIANTS for v in vs), vs
    dss = a.tasks.split(',')
    P12.resolve(a)
    if 'evtol' in dss:
        cu = pd.read_csv(os.path.join(a.evtol, 'cu.csv'))
        print('evtol labels:', 'SYNTHETIC' if 'synthetic' in cu and cu.synthetic.astype(int).any() else 'REAL', flush=True)
    for ds in dss:
        P12.load(ds, a)
        if a.synthetic:
            synthesize(ds)
    work = []
    for ds in dss:
        sp = P12.D[ds]['specs'][:a.limit_folds] if a.limit_folds else P12.D[ds]['specs']
        # one task per (fold, variant); KIT folds first (longest)
        work += [(ds, s, [v]) for s in sp for v in vs]
    print(f'{len(work)} tasks, variants {vs}', flush=True)
    res = pool_run(work, a.jobs)
    # merge the per-variant pieces of each fold side by side
    pieces = {}
    for o, info in res:
        key = (info['dataset'], info['split'], info['fold'])
        pieces.setdefault(key, []).append(o)
    merged = []
    for key, ps in pieces.items():
        base = ps[0]
        for p in ps[1:]:
            assert (p[['cell', 'j']].values == base[['cell', 'j']].values).all()
            base = pd.concat([base, p[[c for c in p.columns if '|' in c]]], axis=1)
        merged.append((base, None))
    collect(merged, a.out, me, {'variants': vs, 'synthetic': a.synthetic, 'tasks': [r[1] for r in res]})
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


def heldout(argv):
    '''ONE run on Farasis + WMG of the variants the frozen candidates need (prereg §3-§4).'''
    ap = argparse.ArgumentParser()
    ap.add_argument('--frozen', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--far', default='/kaggle/tmp/farkit')
    ap.add_argument('--wmg', default='/kaggle/tmp/wmgkit')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--limit_folds', type=int, default=0)
    ap.add_argument('--datasets', default='far,wmg', help='dry run: wmg only (synthetic WMG labels)')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    me = me_sha()
    fz = json.load(open(a.frozen))
    print('frozen config sha256', hashlib.sha256(open(a.frozen, 'rb').read()).hexdigest(), flush=True)
    vs = list(fz['variants'])
    if 'V00' not in vs:
        vs = ['V00'] + vs                                               # reproduction check of pi4-dlc / G1
    dss = a.datasets.split(',')
    P12.resolve(a)
    for ds in dss:
        cu = pd.read_csv(os.path.join(getattr(a, ds), 'cu.csv'))
        print(ds, 'labels:', 'SYNTHETIC' if 'synthetic' in cu and cu.synthetic.astype(int).any() else 'REAL', flush=True)
        P12.load(ds, a)
    work = []
    for ds in dss:
        sp = P12.D[ds]['specs'][:a.limit_folds] if a.limit_folds else P12.D[ds]['specs']
        work += [(ds, s, [v]) for s in sp for v in vs]
    print(f'{len(work)} tasks, variants {vs}', flush=True)
    res = pool_run(work, a.jobs)
    pieces = {}
    for o, info in res:
        pieces.setdefault((info['dataset'], info['split'], info['fold']), []).append(o)
    merged = []
    for key, ps in pieces.items():
        base = ps[0]
        for p in ps[1:]:
            assert (p[['cell', 'j']].values == base[['cell', 'j']].values).all()
            base = pd.concat([base, p[[c for c in p.columns if '|' in c]]], axis=1)
        merged.append((base, None))
    L = pd.concat([m[0] for m in merged], ignore_index=True)
    L['dataset'] = L.dataset.map({'far': 'farasis', 'wmg': 'wmg'})
    L.to_csv(os.path.join(a.out, 'heldout_long.csv'), index=False)
    json.dump({'pi13_sha256': me, 'frozen': fz, 'variants': vs, 'tasks': [r[1] for r in res]},
              open(os.path.join(a.out, 'folds.json'), 'w'), indent=1, default=str)
    print('rows', len(L), 'columns', L.shape[1], flush=True)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    {'run': run, 'heldout': heldout}.get(cmd, lambda _: print(__doc__))(sys.argv[2:])
