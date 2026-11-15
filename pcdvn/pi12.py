'''
Stage PI12: multi-family bake-off on DEV (KIT + eVTOL) and ONE frozen winner on the held-out Farasis + WMG
(research_notes/paper1/pi12_prereg.md). Families A-H of prereg §2; fits per fold with the reference OCV built from the
fold's training cells (as pi4-dlc). Imports the frozen pi3 / kshift / kit_stitch / kshift_eval / pi2_confirm and the
loaders of shrink / pi11_third without editing them. Post-processing families F (distance stacking) and G (causal
monotone smoothing) are functions here and are applied offline by pcdvn/pi12_eval.py (DEV) or in the held-out run.

  python pcdvn/pi12.py run --tasks kit,evtol,lodo --cfgs D0,A1,... --out results/pi12_devA --jobs 4      (Kaggle, DEV)
  python pcdvn/pi12.py heldout --cfg <winner> --frozen frozen.json --out results/pi12_ho --jobs 4         (Kaggle, ONCE)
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
import kit_stitch as ks                                               # noqa: E402
import kshift as K                                                    # noqa: E402
import pi3 as P3                                                      # noqa: E402
import shrink as SH                                                   # noqa: E402

FROZEN = SH.FROZEN
KEY = ['split', 'fold', 'cell', 'j']
F_DL = list(P3.F_DL)
T_COLS = ['x_thr', 'x_hours']
Q2V = ['cd0x', 'cd0v', 'cdax', 'c0v', 'k1', 'k3', 'k10']
EARLY_Q = ['Q2_' + v for v in Q2V] + ['span', 'relax_post', 'dpost', 'b_post', 'logR30']
F_REL = [f'Q2_{v}_h_r' for v in Q2V] + ['span_h_r', 'dlogR30_h', 'invT']
R_COLS = ['relax_post_h', 'd_relax_post_h', 'dpost_h', 'd_dpost_h', 'dpre_h', 'relax_pre', 'd_b_post', 'relax_post30']
E_MOD = ['invT', 'dlogR30_h', 'd_relax_post_h', 's_lo_h']
WIDE = F_DL + T_COLS + [c for c in F_REL if c not in F_DL] + R_COLS + ['Q2_k3_h_rel_m', 's_lo_h', 'b_post']
CFGS = ['A1', 'A2', 'B1', 'B2', 'B3', 'C1', 'C2', 'D1', 'D2', 'E1', 'E2', 'F1', 'F2', 'G1', 'G2', 'H1', 'H2']   # prereg §2 order
FIT_CFGS = ['D0', 'A1', 'A2', 'B1', 'B2', 'B3', 'C1', 'C2', 'D1', 'D2', 'E1', 'E2', 'H1', 'H2']               # fitted per fold
POST_CFGS = ['F1', 'F2', 'G1', 'G2']                                                                          # post-processing
KNN = 5
D = {}                                                                 # dataset -> {S, grid, specs, cellset, y0, cond}


# ----------------------------------------------------------------------------------------------- features
def bol_rows(ds, cells):
    '''Pseudo-samples of the cells at their 5th regular charge (k = 4): usage columns at that charge (prereg §2 H).'''
    rows = []
    for c in cells:
        cd = ks.CELLS[c]
        k = int(min(4, len(cd['t1']) - 1))
        thr = float(np.cumsum(cd['scal'][:, ks.SCAL.index('q_total')])[k])
        rows.append({'cell': c, 'j': -1, 'k': k, 'y': np.nan, 'thr': thr, 'hours': (cd['t1'][k] - cd['t0'][0]) / 3600})
    return pd.DataFrame(rows)


def early_ref(cells, refs):
    '''Median over the first 5 regular charges of a cell (label-free) of the EARLY_Q quantities.'''
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for c in cells:
            Pe = K.charge_physics(K.EX[c].iloc[:P3.N_EARLY].reset_index(drop=True), refs)
            Pe['span'] = Pe['s_hi'] - Pe['s_lo'] if 's_hi' in Pe else np.nan
            out[c] = {q: (float(np.nanmedian(Pe[q].values)) if q in Pe and np.isfinite(Pe[q].values).any() else np.nan)
                      for q in EARLY_Q}
    return out


def feats(ds, ref_cells, rows):
    '''Wide feature table (WIDE columns) of the given sample rows (DataFrame with cell, k, thr, hours) of dataset ds,
    reference OCV from ref_cells. F_dl / x_thr / x_hours are exactly the pi4-dlc inputs.'''
    K.GRID = D[ds]['grid']
    refs = K.build_refs(sorted(ref_cells))
    rows = rows.reset_index(drop=True)
    P = P3.physics(rows, refs)
    E = early_ref(pd.unique(rows.cell.values), refs)
    Ed = pd.DataFrame([E[c] for c in rows.cell.values])
    W = pd.DataFrame(index=range(len(rows)))
    for c in F_DL:
        W[c] = P[c].values.astype(float)
    W['x_thr'], W['x_hours'] = rows.thr.values.astype(float), rows.hours.values.astype(float)
    with np.errstate(all='ignore'):
        for v in Q2V:
            W[f'Q2_{v}_h_r'] = P[f'Q2_{v}_h'].values / Ed[f'Q2_{v}'].values
        W['span_h_r'] = P['span_h'].values / Ed['span'].values
        g = lambda c: (P[c].values.astype(float) if c in P else np.full(len(rows), np.nan))
        W['relax_post_h'] = g('relax_post_h')
        W['d_relax_post_h'] = g('relax_post_h') - Ed['relax_post'].values
        W['dpost_h'] = g('dpost_h')
        W['d_dpost_h'] = g('dpost_h') - Ed['dpost'].values
        W['dpre_h'] = g('dpre_h')
        W['relax_pre'] = g('relax_pre')
        W['d_b_post'] = g('b_post') - Ed['b_post'].values
        W['relax_post30'] = g('relax_post30')
        W['s_lo_h'] = g('s_lo_h')
        W['b_post'] = g('b_post')
        W['Q2_k3_h_rel_m'] = np.nanmedian(np.c_[W.Q2_cd0x_h_rel, W.Q2_k3_h_rel, W.Q2_cdax_h_rel], 1)
    W = W.replace([np.inf, -np.inf], np.nan)
    return W


# ----------------------------------------------------------------------------------------------- learners
def committee(xtr, r, xte):
    '''Mean of the frozen GP / MLP / GB residual learners (same calls as pi3.fit_predict).'''
    return (K.gp_resid(xtr, r, xte) + K.mlp_resid(xtr, r, xte) + K.gb_reg(xtr, r, xte)) / 3


def mono_gb(xtr, ytr, xte, cols, it):
    from sklearn.ensemble import HistGradientBoostingRegressor
    keep = [j for j in range(xtr.shape[1]) if len(np.unique(xtr[np.isfinite(xtr[:, j]), j])) > 1]
    cst = [1 if cols[j].startswith('Q2_') else 0 for j in keep]
    m = HistGradientBoostingRegressor(max_iter=it, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0,
                                      monotonic_cst=cst, random_state=0)
    return m.fit(xtr[:, keep], ytr).predict(xte[:, keep])


def huber(xtr, ytr, xte):
    from sklearn.linear_model import HuberRegressor
    a, b = K.prep(xtr, xte)
    m = HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=2000).fit(a, ytr)
    return m.predict(b), m.predict(a)


def dnorm(xtr, cells_tr, xte, nmax=2500):
    '''5th-NN distance of test rows to training rows (standardised, median-imputed), divided by the median of the training
    rows' leave-own-cell-out 5th-NN distance (training rows subsampled to nmax, seed 0).'''
    from scipy.spatial.distance import cdist
    a, b = K.prep(xtr, xte)
    cells_tr = np.asarray(cells_tr)
    idx = np.arange(len(a))
    if len(a) > nmax:
        idx = np.sort(np.random.default_rng(0).choice(len(a), nmax, replace=False))
    kk = min(KNN, len(a) - 1) - 1
    dd = cdist(a[idx], a)
    dd[cells_tr[idx][:, None] == cells_tr[None, :]] = np.inf
    s_tr = np.partition(dd, kk, axis=1)[:, kk]
    med = float(np.median(s_tr[np.isfinite(s_tr)]))
    s_te = np.partition(cdist(b, a), kk, axis=1)[:, kk]
    return s_te / max(med, 1e-12)


def e_anchor(W, tr, te, cells_tr, ytr, qa):
    '''E: y = Q2a x (b0 + b . m), m = standardised modifiers (clipped to the training range, NaN -> 0), weights 1/n_cell,
    ridge 1e-3 x n on b1..b4.'''
    q = W[qa].values.astype(float)
    q = np.where(np.isfinite(q), q, W['Q2_cd0x'].values)
    M = W[E_MOD].values.astype(float)
    Mtr, Mte = M[tr], P3.clip_to_train(M[tr], M[te])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mu, sd = np.nanmean(Mtr, 0), np.nanstd(Mtr, 0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    z = lambda m: np.nan_to_num((m - mu) / sd, nan=0.0)
    qtr, qte = q[tr], P3.clip_to_train(q[tr][:, None], q[te][:, None])[:, 0]
    ok = np.isfinite(qtr) & np.isfinite(ytr)
    Xtr = np.c_[qtr, qtr[:, None] * z(Mtr)][ok]
    cs = pd.Series(np.asarray(cells_tr)[ok])
    w = 1.0 / cs.map(cs.value_counts()).values
    lam = np.r_[0.0, np.full(len(E_MOD), 1e-3 * ok.sum())]
    A = Xtr.T @ (Xtr * w[:, None]) + np.diag(lam) * w.mean()
    beta = np.linalg.solve(A, Xtr.T @ (w * ytr[ok]))
    p = np.c_[qte, qte[:, None] * z(Mte)] @ beta
    return np.where(np.isfinite(p), p, float(np.mean(ytr)))


def fit_fold(W, y, tr, te, bol, cells, y0, cfgs):
    '''All requested fitted configurations for one fold. W: wide features of [training rows; test rows; BOL rows].
    tr / te / bol: boolean masks. Returns dict cfg -> prediction of the test rows, and aux (d_norm, D0 parts).'''
    Xd = W[F_DL + T_COLS].values.astype(float)
    cells_tr = cells[tr]
    ytr = y[tr]
    tb = te | bol
    out, aux = {}, {}
    ybar0 = float(np.mean([y0[c] for c in pd.unique(cells_tr)]))
    aux['ybar0'] = ybar0
    need_d0 = {'D0', 'C2', 'H1', 'H2'} & set(cfgs)
    if need_d0 or 'C1' in cfgs:
        xte_c = P3.clip_to_train(Xd[tr], Xd[te])
        aux['d_norm'] = dnorm(Xd[tr], cells_tr, xte_c)
        s = np.where(aux['d_norm'] <= 1, 1.0, 1.0 / aux['d_norm'] ** 2)
    if need_d0:
        xtb = P3.clip_to_train(Xd[tr], Xd[tb])
        pte, ptr = K.ridge(Xd[tr], ytr, xtb, ret_train=True)
        cm = committee(Xd[tr], ytr - ptr, xtb)
        full = pte + cm
        n_te = int(te.sum())
        is_te = np.flatnonzero(tb)
        sel_te = np.isin(is_te, np.flatnonzero(te))
        d0, d0_bol = full[sel_te], full[~sel_te]
        out['D0'] = d0
        out['C2'] = pte[sel_te] + s * cm[sel_te]
        bol_cells = cells[bol]
        off = dict(zip(bol_cells, ybar0 - d0_bol))
        o = np.array([off.get(c, 0.0) for c in cells[te]])
        out['H1'] = d0 + 1.0 * o
        out['H2'] = d0 + 0.5 * o
        assert len(d0) == n_te
    Xi = W[F_DL].values.astype(float)
    if {'A1', 'A2'} & set(cfgs):
        xte = P3.clip_to_train(Xi[tr], Xi[te])
        if 'A1' in cfgs:
            pte, ptr = K.ridge(Xi[tr], ytr, xte, ret_train=True)
            out['A1'] = pte + mono_gb(Xi[tr], ytr - ptr, xte, F_DL, 150)
        if 'A2' in cfgs:
            out['A2'] = mono_gb(Xi[tr], ytr, xte, F_DL, 300)
    if {'B1', 'B2', 'B3'} & set(cfgs):
        f = ytr / np.array([y0[c] for c in cells_tr])
        Xr = W[F_REL].values.astype(float)
        xte = P3.clip_to_train(Xr[tr], Xr[te])
        if 'B1' in cfgs:
            m = W['Q2_k3_h_rel_m'].values[te]
            out['B1'] = ybar0 * np.where(np.isfinite(m), m, np.nanmedian(f))
        if {'B2', 'B3'} & set(cfgs):
            pte, ptr = K.ridge(Xr[tr], f, xte, ret_train=True)
            if 'B2' in cfgs:
                out['B2'] = ybar0 * pte
            if 'B3' in cfgs:
                out['B3'] = ybar0 * (pte + committee(Xr[tr], f - ptr, xte))
    if 'C1' in cfgs:
        xte = P3.clip_to_train(Xd[tr], Xd[te])
        pte, ptr = huber(Xd[tr], ytr, xte)
        out['C1'] = pte + s * committee(Xd[tr], ytr - ptr, xte)
    if {'D1', 'D2'} & set(cfgs):
        for c, cols in (('D1', F_DL + T_COLS + R_COLS), ('D2', F_DL + R_COLS)):
            if c in cfgs:
                X = W[cols].values.astype(float)
                out[c] = P3.fit_predict(X[tr], ytr, X[te], 'com', True)
    for c, qa in (('E1', 'Q2_cd0x_h'), ('E2', 'Q2_k3_h')):
        if c in cfgs:
            out[c] = e_anchor(W, tr, te, cells_tr, ytr, qa)
    return {c: out[c] for c in cfgs}, aux


# ----------------------------------------------------------------------------------------------- post-processing (F, G)
def causal_iso(df, col):
    '''G: per (split, fold, cell) in j order, value at j of the non-increasing isotonic fit of the predictions up to j.'''
    from sklearn.isotonic import IsotonicRegression
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.sort_values('j').groupby(['split', 'fold', 'cell'], sort=False):
        p = g[col].values.astype(float)
        v = np.empty(len(p))
        for i in range(len(p)):
            if i == 0:
                v[i] = p[0]
            else:
                v[i] = IsotonicRegression(increasing=False).fit(np.arange(i + 1), p[:i + 1]).predict([i])[0]
        out.loc[g.index] = v
    return out.values


def stack_w(dn, ab):
    return 1.0 / (1.0 + np.exp(-(ab[0] + ab[1] * np.log(np.maximum(dn, 1e-6)))))


def stack_fit(frames):
    '''F: (alpha, beta) minimising the dataset-balanced, cell-weighted squared error of w x p + (1 - w) x b.
    frames: list of DataFrames with columns y, p (pi4-dlc), b (base), d_norm, cell (one per dataset).'''
    from scipy.optimize import minimize
    parts = []
    for f in frames:
        cs = f.cell.astype(str) + '|' + f.split.astype(str) + '|' + f.fold.astype(str)
        w = 1.0 / cs.map(cs.value_counts()).values
        parts.append((f.y.values, f.p.values, f.b.values, f.d_norm.values, w / w.sum() / len(frames)))

    def loss(ab):
        return sum(float((w * (y - (stack_w(d, ab) * p + (1 - stack_w(d, ab)) * b)) ** 2).sum()) for y, p, b, d, w in parts)
    best = None
    for a0 in (-2.0, 0.0, 2.0):
        r = minimize(loss, np.array([a0, 0.0]), method='Nelder-Mead', options={'xatol': 1e-4, 'fatol': 1e-12, 'maxiter': 4000})
        if best is None or r.fun < best.fun:
            best = r
    return [float(best.x[0]), float(best.x[1])]


# ----------------------------------------------------------------------------------------------- tasks
def run_fold(task):
    ds, (split, fold, te_cells, tr_cells), cfgs = task
    from threadpoolctl import threadpool_limits
    t0 = time.time()
    S = D[ds]['S']
    with threadpool_limits(1):
        rows = S[S.cell.isin(set(te_cells) | set(tr_cells))].reset_index(drop=True)
        n = len(rows)
        bol = bol_rows(ds, sorted(te_cells))
        allr = pd.concat([rows[['cell', 'j', 'k', 'y', 'thr', 'hours']], bol], ignore_index=True)
        W = feats(ds, tr_cells, allr)
        cells = allr.cell.values
        tr = np.r_[rows.cell.isin(set(tr_cells)).values, np.zeros(len(bol), bool)]
        te = np.r_[rows.cell.isin(set(te_cells)).values, np.zeros(len(bol), bool)]
        bm = np.r_[np.zeros(n, bool), np.ones(len(bol), bool)]
        preds, aux = fit_fold(W, allr.y.values, tr, te, bm, cells, D[ds]['y0'], cfgs)
        out = rows.loc[te[:n], ['cell', 'j', 'y']].reset_index(drop=True)
        out.insert(0, 'fold', fold)
        out.insert(0, 'split', split)
        out.insert(0, 'dataset', ds)
        for c, p in preds.items():
            out[c] = p
        if 'd_norm' in aux:
            out['d_norm'] = aux['d_norm']
    info = {'dataset': ds, 'split': split, 'fold': fold, 'n_train_rows': int(tr.sum()), 'n_test_rows': int(te.sum()),
            'ybar0': round(aux['ybar0'], 5), 'seconds': round(time.time() - t0, 1)}
    print('fold', info, flush=True)
    return out, info


def run_lodo(task):
    '''Train all cells of dataset src, test all rows of dataset tgt (reference OCV from src cells only).'''
    src, tgt, cfgs = task
    from threadpoolctl import threadpool_limits
    t0 = time.time()
    with threadpool_limits(1):
        A, B = D[src]['S'], D[tgt]['S']
        ref = D[src]['cellset']
        Wa = feats(src, ref, A[['cell', 'j', 'k', 'y', 'thr', 'hours']])
        bol = bol_rows(tgt, sorted(D[tgt]['cellset']))
        Bt = pd.concat([B[['cell', 'j', 'k', 'y', 'thr', 'hours']], bol], ignore_index=True)
        Wb = feats(tgt, ref, Bt)
        W = pd.concat([Wa, Wb], ignore_index=True)
        y = np.r_[A.y.values, Bt.y.values]
        cells = np.r_[A.cell.values, Bt.cell.values]
        na, nb = len(A), len(B)
        tr = np.r_[np.ones(na, bool), np.zeros(len(Bt), bool)]
        te = np.r_[np.zeros(na, bool), np.ones(nb, bool), np.zeros(len(bol), bool)]
        bm = np.r_[np.zeros(na + nb, bool), np.ones(len(bol), bool)]
        y0 = {**D[src]['y0'], **{c: np.nan for c in D[tgt]['cellset']}}
        preds, aux = fit_fold(W, y, tr, te, bm, cells, y0, cfgs)
        out = B[['cell', 'j', 'y']].reset_index(drop=True)
        out.insert(0, 'fold', f'{src}->{tgt}')
        out.insert(0, 'split', 'LODO')
        out.insert(0, 'dataset', tgt)
        for c, p in preds.items():
            out[c] = p
        if 'd_norm' in aux:
            out['d_norm'] = aux['d_norm']
    info = {'dataset': tgt, 'split': 'LODO', 'fold': f'{src}->{tgt}', 'n_train_rows': int(tr.sum()),
            'n_test_rows': int(te.sum()), 'seconds': round(time.time() - t0, 1)}
    print('lodo', info, flush=True)
    return out, info


# ----------------------------------------------------------------------------------------------- data
def bol_labels(data, cells):
    cu = pd.read_csv(os.path.join(data, 'cu.csv'))
    return {c: float(g.sort_values('t').cap.iloc[0] / 3.0) for c, g in cu[cu.cell.isin(set(cells))].groupby('cell')}


def resolve(a):
    import glob
    import zipfile
    if getattr(a, 'kit', None) and not os.path.isdir(a.kit) and glob.glob('/kaggle/input/**/kit5.zip', recursive=True):
        zipfile.ZipFile(glob.glob('/kaggle/input/**/kit5.zip', recursive=True)[0]).extractall(a.kit)
    for d, name in (('evtol', 'evkit'), ('far', 'farkit')):
        path = getattr(a, d, None)
        if path and not os.path.isdir(path):
            hit = glob.glob(f'/kaggle/input/**/{name}/cells.csv', recursive=True)
            if hit:
                setattr(a, d, os.path.dirname(hit[0]))
                print(d, 'data:', getattr(a, d), flush=True)


def load(ds, a):
    '''Loads one dataset into the frozen module globals; specs exactly as the published runs.'''
    import argparse as ap_
    t0 = time.time()
    if ds == 'kit':
        specs, _ = P3.load_kit(ap_.Namespace(data=a.kit, mode='confirm', limit_cells=a.limit_cells))
        data = a.kit
    elif ds == 'evtol':
        specs, _ = P3.load_evtol(ap_.Namespace(data=a.evtol))
        data = a.evtol
    elif ds == 'far':
        specs, _ = SH.load_far(ap_.Namespace(data=a.far))
        data = a.far
    else:                                                               # wmg, as pi11_third.main
        import pi2_confirm as PC
        import pi11_third as P11
        data = a.wmg
        feas = P11.feasibility(data)
        S, K.GRID = ks.load(data)
        K.S = S.reset_index(drop=True)
        K.A = dict(ks.A)
        PC.load_extras_evtol(data)
        cu = P11.cu_conditions(data)
        cmap = {(c, j): x for c, g in cu.groupby('cell') for j, x in enumerate(g.cond.values)}
        K.S['cond_id'] = [cmap[(c, j)] for c, j in zip(K.S.cell.values, K.S.j.values)]
        keep = ~K.S.cond_id.isin(feas['dropped_conditions']).values
        if not keep.all():
            K.A = {k: v[keep] for k, v in K.A.items()}
            K.S = K.S[keep].reset_index(drop=True)
        specs = [(sp, f, te, tr) for sp, f, te, tr in PC.fold_specs(K.S, {c: 'x' for c in K.S.cell.unique()})
                 if sp == 'ID'] + list(P11.lco_specs(K.S))
    S = K.S.reset_index(drop=True)
    D[ds] = {'S': S, 'grid': np.asarray(K.GRID, float), 'specs': [s for s in specs if len(s[2]) and len(s[3])],
             'cellset': set(S.cell), 'y0': bol_labels(data, set(S.cell)), 'cond': dict(zip(zip(S.cell, S.j), S.cond_id))}
    miss = [c for c in D[ds]['cellset'] if c not in D[ds]['y0']]
    assert not miss, f'{ds}: no BOL label for {miss[:5]}'
    print(f'{ds}: {len(S)} samples, {S.cell.nunique()} cells, {len(D[ds]["specs"])} folds, ybar0 all '
          f'{np.mean(list(D[ds]["y0"].values())):.4f}, load {time.time() - t0:.0f} s', flush=True)


def check_hashes():
    for f, h in FROZEN.items():
        got = hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest()[:16]
        assert got == h, f'{f} differs from the frozen version ({got} != {h})'
    me = hashlib.sha256(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
    print('frozen imports verified | pi12.py sha256', me, flush=True)
    return me


def pool_run(work, lodo, jobs):
    if jobs > 1 and (work or lodo):
        import multiprocessing as mp
        with mp.get_context('fork').Pool(jobs) as pool:
            r2 = pool.map_async(run_lodo, lodo, chunksize=1)
            r1 = pool.map_async(run_fold, work, chunksize=1)
            return r1.get() + r2.get()
    return [run_fold(t) for t in work] + [run_lodo(t) for t in lodo]


def run(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True, help='comma list of kit,evtol,lodo')
    ap.add_argument('--cfgs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--kit', default='/kaggle/tmp/kit5')
    ap.add_argument('--evtol', default='/kaggle/tmp/evkit')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--limit_cells', type=int, default=0)
    ap.add_argument('--limit_folds', type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    me = check_hashes()
    tasks = a.tasks.split(',')
    cfgs = a.cfgs.split(',')
    assert all(c in FIT_CFGS for c in cfgs), cfgs
    datasets = ['kit', 'evtol'] if 'lodo' in tasks else [t for t in tasks if t != 'lodo']
    resolve(a)
    if 'evtol' in datasets:
        cu = pd.read_csv(os.path.join(a.evtol, 'cu.csv'))
        print('evtol labels:', 'SYNTHETIC' if cu.synthetic.astype(int).any() else 'REAL', flush=True)
    for ds in datasets:
        load(ds, a)
    work, lodo = [], []
    for t in tasks:
        if t == 'lodo':
            lodo = [('kit', 'evtol', cfgs), ('evtol', 'kit', cfgs)]
        else:
            sp = D[t]['specs'][:a.limit_folds] if a.limit_folds else D[t]['specs']
            work += [(t, s, cfgs) for s in sp]
    print(f'{len(work)} fold tasks, {len(lodo)} lodo tasks, cfgs {cfgs}', flush=True)
    res = pool_run(work, lodo, a.jobs)
    pd.concat([r[0] for r in res], ignore_index=True).to_csv(os.path.join(a.out, 'long.csv'), index=False)
    json.dump({'pi12_sha256': me, 'cfgs': cfgs, 'folds': [r[1] for r in res]}, open(os.path.join(a.out, 'folds.json'), 'w'),
              indent=1, default=str)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


def heldout(argv):
    '''ONE run of the frozen winner on Farasis + WMG (prereg §3-§4). The frozen JSON (config, stacking parameters) is read
    from --frozen; its sha256 and this file's sha256 are printed. Fitted configurations are fitted per fold; F / G are
    applied to the D0 / stitch-ir predictions (D0 refit here; stitch-ir from the saved rows merged offline).'''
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
    me = check_hashes()
    dss = a.datasets.split(',')
    fz = json.load(open(a.frozen))
    print('frozen config', json.dumps(fz), '| sha256', hashlib.sha256(open(a.frozen, 'rb').read()).hexdigest(), flush=True)
    cfg = fz['winner']
    fit = [cfg] if cfg in FIT_CFGS else ['D0']
    if cfg in FIT_CFGS and cfg != 'D0':
        fit = ['D0', cfg] if cfg in ('C2', 'H1', 'H2') else [cfg]
    resolve(a)
    for ds in dss:
        cu = pd.read_csv(os.path.join(getattr(a, ds), 'cu.csv'))
        print(ds, 'labels:', 'SYNTHETIC' if cu.synthetic.astype(int).any() else 'REAL', flush=True)
        load(ds, a)
    work = []
    for ds in dss:
        sp = D[ds]['specs'][:a.limit_folds] if a.limit_folds else D[ds]['specs']
        work += [(ds, s, fit) for s in sp]
    print(f'{len(work)} fold tasks, fitted cfgs {fit}', flush=True)
    res = pool_run(work, [], a.jobs)
    out = pd.concat([r[0] for r in res], ignore_index=True)
    out['dataset'] = out.dataset.map({'far': 'farasis', 'wmg': 'wmg'})
    out.to_csv(os.path.join(a.out, 'heldout_long.csv'), index=False)
    json.dump({'pi12_sha256': me, 'frozen': fz, 'fit': fit, 'folds': [r[1] for r in res]},
              open(os.path.join(a.out, 'folds.json'), 'w'), indent=1, default=str)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    {'run': run, 'heldout': heldout}.get(cmd, lambda _: print(__doc__))(sys.argv[2:])
