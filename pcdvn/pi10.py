'''
Stage PI10: label-free covariate-shift correction of the pi4-dlc committee (research_notes/paper1/pi10_prereg.md).
Arms W1 (importance weighting), C1 (CORAL), N1 (per-condition standardisation) use the UNLABELED inputs of the held-out
fold / dataset (transductive); labels of test rows never enter. D0 = the unadapted committee (reproduction check).
Imports the frozen pi3 / kshift / kit_stitch / kshift_eval / pi2_confirm and shrink / pool (loaders, fold specs, features,
evaluation table) without editing them.

  python pcdvn/pi10.py run --mode dev --tasks kit --cfgs W1a,W1b --out results/pi10_x --jobs 4        (Kaggle)
  python pcdvn/pi10.py run --mode confirm --tasks kit,evtol,far,lodo --cfgs W1b,C1a,N1c,D0 --out ...
  (offline evaluation: pcdvn/pi10_eval.py)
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
import shrink as SH                                                   # noqa: E402
import pool as P                                                      # noqa: E402

FROZEN = SH.FROZEN
XCOLS = SH.XCOLS
KEY = ['split', 'fold', 'cell', 'j']
MIN_G = 8                                                             # N1: min finite values for a condition statistic
CFG = {                                                               # declared in pi10_prereg.md section 3
    'W1a': dict(arm='W1', clf='lin', C=0.1, clip=10.0), 'W1b': dict(arm='W1', clf='lin', C=0.01, clip=10.0),
    'W1c': dict(arm='W1', clf='lin', C=0.1, clip=3.0), 'W1d': dict(arm='W1', clf='rff', C=0.1, clip=10.0),
    'C1a': dict(arm='C1', eps=1.0), 'C1b': dict(arm='C1', eps=0.3), 'C1c': dict(arm='C1', eps=0.1),
    'N1a': dict(arm='N1', f=0.1, scale=True), 'N1b': dict(arm='N1', f=0.3, scale=True),
    'N1c': dict(arm='N1', f=0.0, scale=False), 'D0': dict(arm='D0')}
DEV_CFGS = [c for c in CFG if c != 'D0']
D = P.D                                                               # dataset -> {S, grid, specs, cellset}
COND = {}                                                             # cell -> condition label
LD = {}                                                               # LODO target -> prepared matrices


# ----------------------------------------------------------------------------------------------- adaptation
def sys_resample(w, seed=0):
    '''Systematic resampling: indices of len(w) rows drawn with probability proportional to w (one random offset).'''
    n = len(w)
    cs = np.cumsum(w / w.sum())
    u = (np.random.default_rng(seed).random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(cs, u), n - 1)


def w1(A, B, cells, cfg):
    '''Density-ratio weights of the training rows (target vs training classifier on unlabeled inputs), clipped, per-cell
    normalised, realised by systematic resampling. Returns row indices into A and diagnostics.'''
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    a, b = K.prep(A, B)
    Z = np.vstack([a, b])
    t = np.r_[np.zeros(len(a)), np.ones(len(b))]
    if cfg['clf'] == 'rff':
        from sklearn.kernel_approximation import RBFSampler
        Z = RBFSampler(gamma=1.0 / Z.shape[1], n_components=200, random_state=0).fit_transform(Z)
    m = LogisticRegression(C=cfg['C'], class_weight='balanced', max_iter=2000).fit(Z, t)
    s = m.decision_function(Z)
    r = np.exp(np.clip(s[:len(a)], -30, 30))
    r = np.clip(r, 1.0 / cfg['clip'], cfg['clip'])
    cs = pd.Series(cells)
    w = r / cs.map(cs.value_counts()).values
    w = w * len(w) / w.sum()
    ess = float(w.sum() ** 2 / (w ** 2).sum() / len(w))
    return sys_resample(w), {'ess_frac': round(ess, 4), 'auc': round(float(roc_auc_score(t, s)), 4)}


def msqrt(m, inv=False):
    w, v = np.linalg.eigh(m)
    w = np.clip(w, 1e-9, None)
    return (v * (w ** (-0.5 if inv else 0.5))) @ v.T


def coral(A, B, eps):
    '''CORAL in the kshift.prep space (training median / mean / sd): whiten the training rows, recolour with the target
    covariance, shift to the target mean; back to original units; target untouched; NaN positions restored.'''
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(A, 0)
        keep = np.isfinite(med) & (np.nanstd(A, 0) > 0)
    a = np.where(np.isfinite(A[:, keep]), A[:, keep], med[keep])
    b = np.where(np.isfinite(B[:, keep]), B[:, keep], med[keep])
    mu, sd = a.mean(0), a.std(0) + 1e-12
    za, zb = (a - mu) / sd, (b - mu) / sd
    eye = np.eye(za.shape[1])
    ca = np.cov(za, rowvar=False) + eps * eye
    cb = (np.cov(zb, rowvar=False) if len(zb) > 1 else np.zeros_like(eye)) + eps * eye
    z2 = za @ (msqrt(ca, True) @ msqrt(cb)) + zb.mean(0)
    A2 = A.copy()
    A2[:, keep] = np.where(np.isfinite(A[:, keep]), z2 * sd + mu, np.nan)
    return A2


def percond(X, grp, f, scale):
    '''Per-condition centring (and scaling, sd floored at f x the all-rows sd) with the rows of the same side only.'''
    out = X.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        gm, gs = np.nanmean(X, 0), np.nanstd(X, 0)
        for g in pd.unique(grp):
            m = grp == g
            sub = X[m]
            ok = np.isfinite(sub).sum(0) >= MIN_G
            mu = np.where(ok, np.nanmean(sub, 0), gm)
            if scale:
                sd = np.maximum(np.where(ok, np.nanstd(sub, 0), gs), np.maximum(f * gs, 1e-12))
                out[m] = (sub - mu) / sd
            else:
                out[m] = sub - mu
    return out


def adapt_fit(cfgname, A, y, B, cells, gA, gB):
    '''Returns (prediction of the target rows, info). Same committee for every arm.'''
    c = CFG[cfgname]
    arm, info = c['arm'], {}
    if arm == 'D0':
        pass
    elif arm == 'W1':
        idx, info = w1(A, B, cells, c)
        A, y = A[idx], y[idx]
    elif arm == 'C1':
        A = coral(A, B, c['eps'])
    else:
        A, B = percond(A, gA, c['f'], c['scale']), percond(B, gB, c['f'], c['scale'])
    Bc = P3.clip_to_train(A, B)
    with np.errstate(invalid='ignore'):
        info['clip_share'] = round(float(np.mean(np.any(np.isfinite(B) & (Bc != B), 1))), 4)
    return P3.fit_predict(A, y, B, 'com', True), info


# ----------------------------------------------------------------------------------------------- tasks
def cond_of(cells):
    return np.array([COND[c] for c in cells], dtype=object)


def run_fold(task):
    '''One (fold, config) of a target dataset: training = the fold's training cells (reference OCV from them, as pi4-dlc).'''
    ds, (split, fold, te_cells, tr_cells), cfg, first = task
    from threadpoolctl import threadpool_limits
    t0 = time.time()
    with threadpool_limits(1):
        sub, X = P.feats(ds, tr_cells, set(te_cells) | set(tr_cells))
        te = sub.cell.isin(set(te_cells)).values
        tr = sub.cell.isin(set(tr_cells)).values
        cells = sub.cell.values
        pred, info = adapt_fit(cfg, X[tr], sub.y.values[tr], X[te], cells[tr], cond_of(cells[tr]), cond_of(cells[te]))
        out = sub.loc[te, ['cell', 'j', 'y']].reset_index(drop=True)
        out.insert(0, 'fold', fold)
        out.insert(0, 'split', split)
        out['cfg'] = cfg
        out['pred'] = pred
        xt = None
        if first:
            xt = pd.concat([out[KEY], pd.DataFrame(X[te], columns=XCOLS)], axis=1)
    info.update({'dataset': ds, 'split': split, 'fold': fold, 'cfg': cfg, 'n_train_rows': int(tr.sum()),
                 'n_test_rows': int(te.sum()), 'seconds': round(time.time() - t0, 1)})
    print('fold', info, flush=True)
    return out, xt, info


def prepare_lodo(ds):
    ref = set().union(*[D[d]['cellset'] for d in D if d != ds])
    Xs, ys, cs = [], [], []
    for d in D:
        if d != ds:
            sub, X = P.feats(d, ref)
            Xs.append(X)
            ys.append(sub.y.values)
            cs.append(sub.cell.values)
    sub, B = P.feats(ds, ref)
    A, y, cells = np.vstack(Xs), np.concatenate(ys), np.concatenate(cs)
    return {'A': A, 'y': y, 'cells': cells, 'B': B, 'tcells': sub.cell.values, 'tj': sub.j.values, 'ty': sub.y.values}


def run_lodo(task):
    ds, cfg = task
    from threadpoolctl import threadpool_limits
    t0 = time.time()
    L = LD[ds]
    with threadpool_limits(1):
        pred, info = adapt_fit(cfg, L['A'], L['y'], L['B'], L['cells'], cond_of(L['cells']), cond_of(L['tcells']))
    out = pd.DataFrame({'split': 'LODO', 'fold': ds, 'cell': L['tcells'], 'j': L['tj'], 'y': L['ty'], 'cfg': cfg, 'pred': pred})
    info.update({'dataset': ds, 'split': 'LODO', 'cfg': cfg, 'n_train_rows': int(len(L['y'])), 'n_test_rows': int(len(L['B'])),
                 'seconds': round(time.time() - t0, 1)})
    print('lodo', info, flush=True)
    return out, None, info


def load(a):
    import argparse as ap_
    for ds in a.datasets:
        t0 = time.time()
        if ds == 'kit':
            specs, _ = P3.load_kit(ap_.Namespace(data=a.kit, mode=a.mode, limit_cells=a.limit_cells))
            S = K.S.reset_index(drop=True)
            COND.update(dict(zip(S.cell, S.cond_id)))
        elif ds == 'evtol':
            specs, lab = P3.load_evtol(ap_.Namespace(data=a.evtol))
            COND.update(lab)
        else:
            specs, lab = SH.load_far(ap_.Namespace(data=a.far))
            COND.update(lab[0])
        D[ds] = {'S': K.S.reset_index(drop=True), 'grid': np.asarray(K.GRID, float), 'specs': specs}
        D[ds]['cellset'] = set(D[ds]['S'].cell)
        print(f'{ds}: {len(K.S)} samples, {K.S.cell.nunique()} cells, {len(specs)} folds, load {time.time() - t0:.0f} s', flush=True)
    cells = [D[d]['cellset'] for d in D]
    assert sum(len(c) for c in cells) == len(set().union(*cells)), 'cell names clash across datasets'


def run(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['dev', 'confirm'], default='confirm')
    ap.add_argument('--tasks', required=True, help='comma list of kit,evtol,far,lodo')
    ap.add_argument('--cfgs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--kit', default='/kaggle/tmp/kit5')
    ap.add_argument('--evtol', default='/kaggle/tmp/evkit')
    ap.add_argument('--far', default='/kaggle/tmp/farkit')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--limit_cells', type=int, default=0)
    ap.add_argument('--limit_folds', type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    for f, h in FROZEN.items():
        got = hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest()[:16]
        assert got == h, f'{f} differs from the frozen version ({got} != {h})'
    me = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
    print('frozen imports verified | pi10.py sha256', me, flush=True)
    tasks = a.tasks.split(',')
    a.datasets = ['kit', 'evtol', 'far'] if 'lodo' in tasks else tasks
    P.resolve(a)
    for d in ('evtol', 'far'):
        if d in a.datasets:
            cu = pd.read_csv(os.path.join(getattr(a, d), 'cu.csv'))
            print(d, 'labels:', 'SYNTHETIC' if cu.synthetic.astype(int).any() else 'REAL', flush=True)
    load(a)
    cfgs = a.cfgs.split(',')
    work, lodo = [], []
    for ds in tasks:
        if ds == 'lodo':
            lodo = [(d, c) for d in D for c in cfgs]
            for d in D:
                LD[d] = prepare_lodo(d)
                print('lodo prepared', d, LD[d]['A'].shape, LD[d]['B'].shape, flush=True)
        else:
            specs = [s for s in D[ds]['specs'] if len(s[2]) and len(s[3])]
            if a.limit_folds:
                specs = specs[:a.limit_folds]
            work += [(ds, s, c, i == 0) for s in specs for i, c in enumerate(cfgs)]
    print(f'{len(work)} fold tasks, {len(lodo)} lodo tasks', flush=True)
    if a.jobs > 1 and (work or lodo):
        import multiprocessing as mp
        with mp.get_context('fork').Pool(a.jobs) as pool:
            r1 = pool.map_async(run_fold, work, chunksize=1)
            r2 = pool.map_async(run_lodo, lodo, chunksize=1)
            res = r1.get() + r2.get()
    else:
        res = [run_fold(t) for t in work] + [run_lodo(t) for t in lodo]
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(os.path.join(a.out, 'long.csv'), index=False)
    xs = [r[1] for r in res if r[1] is not None]
    if xs:
        pd.concat(xs, ignore_index=True).to_csv(os.path.join(a.out, 'xtest.csv'), index=False)
    json.dump({'pi10_sha256': me, 'cfgs': cfgs, 'folds': [r[2] for r in res]}, open(os.path.join(a.out, 'folds.json'), 'w'),
              indent=1, default=str)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    {'run': run}.get(cmd, lambda _: print(__doc__))(sys.argv[2:])
