'''
Stage PI13 offline evaluation (research_notes/paper1/pi13_prereg.md §2-§4).

  python pcdvn/pi13_eval.py dev --long rawdata/kaggle_out/pi13_dev*/long.csv --out results/pi13/dev
  python pcdvn/pi13_eval.py freeze --dev results/pi13/dev --out results/pi13/frozen.json
  python pcdvn/pi13_eval.py heldout --long rawdata/kaggle_out/pi13_ho/heldout_long.csv --frozen results/pi13/frozen.json \
         --out results/pi13
  pipeline tests: python pcdvn/pi13_eval.py fake --out /tmp/pi13_fake   (fake components on the saved DEV / held-out rows);
                  dev / heldout with --synthetic replace every label (and nothing real is scored or printed)
DEV: builds every configuration (V, C, M, K, S, P) from the saved components, computes the ratio table and J, ranks, and selects
TOP1 and E5 (mean of ranks 1-5). HELD-OUT: builds the two frozen candidates and applies the pi12 pooled gate (pi12_eval.gate_eval).
'''
import argparse
import hashlib
import itertools
import json
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.join(HERE, '..')
KEY = ['split', 'fold', 'cell', 'j']
BASE = ['current', 'hist', 'stitch', 'stitch-ir', 'kscalar']
SAVED_DEV = {'kit': 'results/shrink/kit_confirm/predictions.csv', 'evtol': 'results/shrink/evtol/predictions.csv'}
PI2_DEV = {'kit': 'results/pi3/kit_confirm/predictions.csv', 'evtol': 'results/pi3/evtol/predictions.csv'}
SAVED_HO = {'farasis': 'results/pi4_third/predictions.csv', 'wmg': 'results/pi11_third/predictions.csv'}
BEST = {'kit': {'ID': 'hist', 'LTO': 'stitch-ir', 'LRO': 'stitch-ir'}, 'evtol': {'ID': 'stitch-ir', 'LCO': 'stitch'}}
ID_MAX, TIE = 1.05, 0.001
VARS = [f'V{i:02d}' for i in range(13)]
LOGV = {'V12'}
MS = [f'M{i}' for i in range(1, 12)]
CS = ['c0', 'q2', 'q5', 'th']
KS = ['k0', 'k1', 'k2', 'k3']
SS = ['s0', 's1', 's2', 's3', 's4']
PS = ['p0', 'p1', 'p2', 'p3', 'p4', 'p5', 'p6']
PI4 = ('V00', 'M1')


# ----------------------------------------------------------------------------------------------- data
def merge_long(paths):
    out = None
    for p in paths:
        d = pd.read_csv(p)
        if out is None:
            out = d
            continue
        new = [c for c in d.columns if '|' in c and c not in out.columns]
        m = out.merge(d[['dataset'] + KEY + ['y', 'x_thr', 'rate95'] + new].rename(
            columns={'y': 'y_b', 'x_thr': 'x_thr_b', 'rate95': 'rate95_b'}), on=['dataset'] + KEY, how='outer', indicator=True)
        assert (m._merge == 'both').all(), f'{p}: rows differ'
        for c in ('y', 'x_thr', 'rate95'):
            assert float((m[c] - m[c + '_b']).abs().max()) < 1e-12, f'{p}: {c} differs'
        out = m.drop(columns=['_merge', 'y_b', 'x_thr_b', 'rate95_b'])
    return out


def attach(sv, L):
    cols = ['x_thr', 'rate95'] + [c for c in L.columns if '|' in c]
    m = sv.merge(L[KEY + ['y'] + cols].rename(columns={'y': 'y_l'}), on=KEY, how='left')
    assert len(m) == len(sv)
    miss = int(m[cols[-1]].isna().sum())
    dy = float((m.y - m.y_l).abs().max())
    assert miss == 0 and dy < 1e-12, f'rows do not match: missing {miss}, max |y diff| {dy}'
    return m.drop(columns='y_l')


def dev_frames(paths, synthetic=False):
    L = merge_long(paths)
    out = {}
    for ds in ('kit', 'evtol'):
        sv = pd.read_csv(os.path.join(ROOT, SAVED_DEV[ds]))
        if ds == 'evtol':
            sv['cond_id'] = sv['cond']
        sv['pi4-dlc'] = sv['ridge+com']
        p2 = pd.read_csv(os.path.join(ROOT, PI2_DEV[ds]))[KEY + ['y', 'pi2-com']].rename(columns={'y': 'y2'})
        sv = sv.merge(p2, on=KEY, how='left')
        assert sv['pi2-com'].notna().all() and float((sv.y - sv.y2).abs().max()) == 0.0
        sv = sv.drop(columns='y2')
        m = attach(sv, L[L.dataset == ds])
        if synthetic:
            m = synth(m)
        out[ds] = m.reset_index(drop=True)
    return out


def synth(m):
    '''Pipeline tests only: every label replaced by a synthetic value (no real ratio can be computed).'''
    rng = np.random.default_rng(7)
    m = m.copy()
    m['y'] = m['stitch-ir'].values + 0.01 * rng.standard_normal(len(m))
    return m


# ----------------------------------------------------------------------------------------------- structure per frame
class Frame:
    '''Group structure of one dataset frame: per-cell groups (split, fold, cell, cond_id, stratum) for the metric, and
    per-(split, fold, cell) j-ordered sequences for the causal post-processing.'''
    def __init__(self, m):
        self.m = m
        self.y = m.y.values.astype(float)
        st = m['stratum'].astype(str) if 'stratum' in m else pd.Series('x', index=m.index)
        cg = pd.Series(list(zip(m.split, m.fold, m.cell, m.cond_id.astype(str), st)))
        self.cell_id, cells = pd.factorize(cg)
        cond_of_cell = pd.Series([(c[0], c[3], c[4]) for c in cells])
        self.cond_of_cell, conds = pd.factorize(cond_of_cell)
        self.conds = list(conds)
        self.n_cell = len(cells)
        self.n_cond = len(conds)
        self.cnt_cell = np.bincount(self.cell_id, minlength=self.n_cell)
        self.cnt_cond = np.bincount(self.cond_of_cell, minlength=self.n_cond)
        self.split_of_cond = np.array([c[0] for c in conds])
        # causal sequences
        sq = pd.Series(list(zip(m.split, m.fold, m.cell)))
        gid, gk = pd.factorize(sq)
        order = np.lexsort((m.j.values, gid))
        g_sorted = gid[order]
        starts = np.r_[0, np.flatnonzero(np.diff(g_sorted)) + 1]
        lens = np.diff(np.r_[starts, len(order)])
        self.L = int(lens.max())
        self.idx = -np.ones((len(starts), self.L), int)
        for i, (s, n) in enumerate(zip(starts, lens)):
            self.idx[i, :n] = order[s:s + n]
        self.valid = self.idx >= 0
        self.thr = self.pad(m['x_thr'].values.astype(float)) if 'x_thr' in m else None
        self.rate = self.pad(m['rate95'].values.astype(float)) if 'rate95' in m else None

    def pad(self, v):
        out = np.full(self.idx.shape, np.nan)
        out[self.valid] = v[self.idx[self.valid]]
        return out

    def unpad(self, P):
        out = np.empty(len(self.y))
        out[self.idx[self.valid]] = P[self.valid]
        return out

    def cond_rmse(self, p):
        se = (p - self.y) ** 2
        cr = np.sqrt(np.bincount(self.cell_id, se, self.n_cell) / self.cnt_cell) * 100
        return np.bincount(self.cond_of_cell, cr, self.n_cond) / self.cnt_cond


# ----------------------------------------------------------------------------------------------- causal post-processing
def iso_causal(P):
    '''Value at j of the non-increasing isotonic fit of p_1..p_j = min over k <= j of mean(p_k..p_j). P: groups x L (NaN pad).'''
    G, L = P.shape
    cs = np.concatenate([np.zeros((G, 1)), np.nancumsum(P, 1)], 1)
    out = np.full_like(P, np.nan)
    for j in range(L):
        k = np.arange(j + 1)
        means = (cs[:, [j + 1]] - cs[:, k]) / (j + 1 - k)[None, :]
        out[:, j] = means.min(1)
    out[np.isnan(P)] = np.nan
    return out


def ewma(P, a=0.5):
    out = P.copy()
    for j in range(1, P.shape[1]):
        ok = np.isfinite(P[:, j])
        out[ok, j] = a * P[ok, j] + (1 - a) * out[ok, j - 1]
    return out


def kalman(P, q=0.1, r=1.0):
    out = P.copy()
    s = P[:, 0].copy()
    v = np.full(len(P), r)
    for j in range(1, P.shape[1]):
        ok = np.isfinite(P[:, j])
        pm = v + q
        k = pm / (pm + r)
        s = np.where(ok, s + k * (P[:, j] - s), s)
        v = np.where(ok, (1 - k) * pm, v)
        out[ok, j] = s[ok]
    return out


def rate_limit(P, thr, rate):
    out = P.copy()
    for j in range(1, P.shape[1]):
        ok = np.isfinite(P[:, j])
        dt = np.nan_to_num(thr[:, j] - thr[:, j - 1], nan=0.0)
        lim = out[:, j - 1] - rate[:, j] * np.maximum(dt, 0)
        out[ok, j] = np.maximum(P[ok, j], lim[ok])
    return out


def post(F, p, lvl):
    if lvl == 'p0':
        return p
    P = F.pad(p)
    if lvl == 'p1':
        Q = iso_causal(P)
    elif lvl == 'p2':
        Q = ewma(P)
    elif lvl == 'p3':
        Q = ewma(iso_causal(P))
    elif lvl == 'p4':
        Q = kalman(P)
    elif lvl == 'p5':
        Q = iso_causal(rate_limit(P, F.thr, F.rate))
    elif lvl == 'p6':
        I = iso_causal(P)
        Q = I + np.clip(P - I, -0.005, 0.005)
    return F.unpad(Q)


# ----------------------------------------------------------------------------------------------- configurations
def agg(m, v, c, M):
    g = lambda k: m[f'{v}|{c}|{k}'].values.astype(float)
    if M == 'M1':
        return (g('gp') + g('mlpA') + g('gb')) / 3
    if M == 'M2':
        return (g('gp') + (g('mlpA') + g('mlpB')) / 2 + g('gb')) / 3
    if M == 'M3':
        return np.median(np.c_[g('gp'), g('mlpA'), g('gb')], 1)
    if M == 'M4':
        return (g('gp') + g('mlpA') + g('gb') + g('et')) / 4
    if M == 'M5':
        return (g('gp') + g('mlpA') + g('gb') + g('et') + g('knn')) / 5
    if M == 'M6':
        return np.median(np.c_[g('gp'), g('mlpA'), g('gb'), g('et'), g('knn')], 1)
    if M == 'M7':
        return (g('gp') + g('mlpA')) / 2
    if M == 'M8':
        return (g('gp') + g('gb')) / 2
    if M == 'M9':
        return (g('mlpA') + g('gb')) / 2
    if M == 'M10':
        return 0.5 * g('gp') + 0.25 * g('mlpA') + 0.25 * g('gb')
    if M == 'M11':
        return (g('gb') + g('et')) / 2
    raise ValueError(M)


def magn(m, v, corr, Kl):
    if Kl == 'k0':
        return corr
    if Kl == 'k1':
        q = m[f'{v}|rq95'].values
        return np.clip(corr, -q, q)
    if Kl == 'k2':
        q = m[f'{v}|rq80'].values
        return np.clip(corr, -q, q)
    if Kl == 'k3':
        return 0.75 * corr
    raise ValueError(Kl)


def compose(v, ridge, corr):
    return ridge * np.exp(corr) if v in LOGV else ridge + corr


def predict(F, cfg):
    '''Final prediction of configuration cfg = dict(V, C, M, K, S, P) on frame F (rows of F.m).'''
    m = F.m
    v, c = cfg['V'], cfg['C']
    ridge = m[f'{v}|{c}|ridge'].values.astype(float)
    corr = magn(m, v, agg(m, v, c, cfg['M']), cfg['K'])
    core = compose(v, ridge, corr)
    S = cfg['S']
    if S == 's0':
        p = core
    elif S == 's1':
        p = 0.5 * core + 0.5 * m['pi2-com'].values
    elif S in ('s2', 's3'):
        w = np.minimum(1.0, (2.0 / np.maximum(m[f'{v}|dnorm'].values, 1e-12)) ** 2)
        p = compose(v, ridge, w * corr) if S == 's2' else w * core + (1 - w) * m['stitch-ir'].values
    elif S == 's4':
        p = (core + m['pi2-com'].values + m['stitch-ir'].values) / 3
    else:
        raise ValueError(S)
    return post(F, p, cfg['P'])


def cfg_name(c):
    return '|'.join(c[k] for k in ('V', 'C', 'M', 'K', 'S', 'P'))


def stage1():
    return [dict(V=v, C='c0', M=M, K='k0', S='s0', P=p, stage=1) for v in VARS for M in MS for p in ('p0', 'p1')]


def stage2(cores):
    s1 = {cfg_name(c) for c in stage1()}
    out = []
    for (v, M), C, Kl, S, p in itertools.product(cores, CS, KS, SS, PS):
        c = dict(V=v, C=C, M=M, K=Kl, S=S, P=p, stage=2)
        if cfg_name(c) not in s1:
            out.append(c)
    return out


# ----------------------------------------------------------------------------------------------- DEV score
def ratios(F, p, best_p, splits):
    '''Geometric mean over conditions of the per-condition RMSE ratio, per split (kshift_eval.ratio point estimate).'''
    r = F.cond_rmse(p) / best_p
    out = {}
    for s in splits:
        x = r[F.split_of_cond == s]
        x = x[np.isfinite(x) & (x > 0)]
        out[s] = float(np.exp(np.log(x).mean()))
    return out


def jscore(rk, re):
    U_kit = np.sqrt(rk['LTO'] * rk['LRO'])
    U_ev = re['LCO']
    return float(np.sqrt(U_kit * U_ev) * max(1.0, max(rk['ID'], re['ID']) / ID_MAX)), U_kit, U_ev


class Dev:
    def __init__(self, frames):
        self.F = {d: Frame(frames[d]) for d in frames}
        self.bp = {}
        for d, F in self.F.items():
            b = np.zeros(F.n_cond)
            for s, meth in BEST[d].items():
                cr = F.cond_rmse(F.m[meth].values.astype(float))
                sel = F.split_of_cond == s
                b[sel] = cr[sel]
            self.bp[d] = b

    def score_pred(self, pk, pe):
        rk = ratios(self.F['kit'], pk, self.bp['kit'], ('ID', 'LTO', 'LRO'))
        re = ratios(self.F['evtol'], pe, self.bp['evtol'], ('ID', 'LCO'))
        J, uk, ue = jscore(rk, re)
        return {'kit_ID': rk['ID'], 'kit_LTO': rk['LTO'], 'kit_LRO': rk['LRO'], 'ev_ID': re['ID'], 'ev_LCO': re['LCO'],
                'U_kit': uk, 'U_ev': ue, 'J': J}

    def preds(self, cfg):
        return predict(self.F['kit'], cfg), predict(self.F['evtol'], cfg)


def rank_greedy(T, n):
    '''Rank 1 = earliest-enumerated configuration among those with J <= min J + TIE; removed; repeated n times.'''
    left = T.copy()
    out = []
    for _ in range(min(n, len(left))):
        jm = left.J.min()
        pick = left[left.J <= jm + TIE].order.idxmin()
        out.append(pick)
        left = left.drop(index=pick)
    return out


def dev(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--long', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--synthetic', action='store_true')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    frames = dev_frames(a.long, a.synthetic)
    D = Dev(frames)
    info = {'synthetic': a.synthetic}
    # reproduction of pi4-dlc and G1 (pi12.causal_iso, sklearn) from the components
    import pi12 as P12
    for ds, F in D.F.items():
        p = predict(F, dict(V='V00', C='c0', M='M1', K='k0', S='s0', P='p0'))
        info[f'{ds}_V00M1_vs_saved_pi4dlc_maxabs'] = float(np.abs(p - F.m['pi4-dlc'].values).max())
        g1 = predict(F, dict(V='V00', C='c0', M='M1', K='k0', S='s0', P='p1'))
        tmp = F.m[KEY].copy()
        tmp['p'] = p
        ref = P12.causal_iso(tmp, 'p')
        info[f'{ds}_G1_fast_vs_pi12_causal_iso_maxabs'] = float(np.abs(g1 - ref).max())
    print('reproduction:', json.dumps(info), flush=True)
    rows = []
    s1 = stage1()
    for i, c in enumerate(s1):
        rows.append({**c, 'order': i, 'name': cfg_name(c), **D.score_pred(*D.preds(c))})
    T1 = pd.DataFrame(rows)
    T1['Jcore'] = T1.groupby(['V', 'M']).J.transform('min')
    cores_t = T1.drop_duplicates(['V', 'M'])[['V', 'M', 'Jcore', 'order']]
    cand = cores_t[~((cores_t.V == PI4[0]) & (cores_t.M == PI4[1]))]
    jm = cand.Jcore.min()
    best_core = cand[cand.Jcore <= jm + TIE].sort_values('order').iloc[0]
    cores = [(best_core.V, best_core.M), PI4]
    info['stage2_cores'] = cores
    print('stage-2 cores:', cores, flush=True)
    s2 = stage2(cores)
    for i, c in enumerate(s2):
        rows.append({**c, 'order': len(s1) + i, 'name': cfg_name(c), **D.score_pred(*D.preds(c))})
    T = pd.DataFrame(rows).set_index('name')
    assert T.index.is_unique
    top = rank_greedy(T, len(T))
    T['rank'] = 0
    T.loc[top, 'rank'] = np.arange(1, len(top) + 1)
    T = T.sort_values('rank')
    # references and E5
    ref = {}
    for nm, c in (('pi4-dlc', dict(V='V00', C='c0', M='M1', K='k0', S='s0', P='p0')),
                  ('G1', dict(V='V00', C='c0', M='M1', K='k0', S='s0', P='p1'))):
        ref[nm] = D.score_pred(*D.preds(c))
    ref['pi2-com'] = D.score_pred(D.F['kit'].m['pi2-com'].values, D.F['evtol'].m['pi2-com'].values)
    top5 = list(T.index[:5])
    pk = np.mean([D.preds(T.loc[n].to_dict())[0] for n in top5], 0)
    pe = np.mean([D.preds(T.loc[n].to_dict())[1] for n in top5], 0)
    ref['E5'] = D.score_pred(pk, pe)
    T.drop(columns=['Jcore'], errors='ignore').to_csv(os.path.join(a.out, 'dev_table.csv'))
    R = pd.DataFrame(ref).T
    R.to_csv(os.path.join(a.out, 'dev_refs.csv'))
    pd.set_option('display.width', 250)
    print(f'{len(T)} configurations scored (stage 1 {len(s1)}, stage 2 {len(s2)})')
    print('\n=== top-10 by J (greedy tie rule)')
    print(T.head(10)[['stage', 'kit_ID', 'kit_LTO', 'kit_LRO', 'ev_ID', 'ev_LCO', 'J']].round(4).to_string())
    print('\n=== references and E5')
    print(R[['kit_ID', 'kit_LTO', 'kit_LRO', 'ev_ID', 'ev_LCO', 'J']].round(4).to_string())
    sel = {'TOP1': T.index[0], 'E5': top5, 'J_TOP1': float(T.J.iloc[0]), 'J_E5': ref['E5']['J'],
           'J_pi4dlc': ref['pi4-dlc']['J'], 'J_G1': ref['G1']['J'], 'info': info,
           'configs': {n: {k: T.loc[n, k] for k in ('V', 'C', 'M', 'K', 'S', 'P')} for n in top5}}
    print('\nTOP1', sel['TOP1'], 'J', round(sel['J_TOP1'], 4), '| E5 J', round(sel['J_E5'], 4), '| gap TOP1 - pi4-dlc',
          round(sel['J_TOP1'] - sel['J_pi4dlc'], 4), '| gap TOP1 - G1', round(sel['J_TOP1'] - sel['J_G1'], 4))
    json.dump(sel, open(os.path.join(a.out, 'selection.json'), 'w'), indent=1, default=str)


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def freeze(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev', required=True)
    ap.add_argument('--out', nargs='+', required=True)
    a = ap.parse_args(argv)
    sel = json.load(open(os.path.join(a.dev, 'selection.json')))
    assert not sel['info'].get('synthetic'), 'refusing to freeze a synthetic selection'
    cfgs = sel['configs']
    fz = {'stage': 'pi13', 'TOP1': sel['TOP1'], 'E5': sel['E5'], 'configs': cfgs,
          'variants': sorted({c['V'] for c in cfgs.values()}), 'dev_J_TOP1': sel['J_TOP1'], 'dev_J_E5': sel['J_E5'],
          'dev_J_pi4dlc': sel['J_pi4dlc'], 'dev_J_G1': sel['J_G1'],
          'code_sha256': {f: sha(os.path.join(HERE, f)) for f in ('pi13.py', 'pi13_eval.py', 'pi13_check.py')},
          'definition': 'see research_notes/paper1/pi13_prereg.md §2; E5 = mean of the final predictions of the 5 configurations'}
    for o in a.out:
        json.dump(fz, open(o, 'w'), indent=1, default=str)
        print(o, sha(o))


# ----------------------------------------------------------------------------------------------- held-out
def heldout_frames(paths, synthetic=False):
    L = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    out = {}
    for ds, path in SAVED_HO.items():
        if ds not in set(L.dataset):
            continue
        sv = pd.read_csv(os.path.join(ROOT, path))
        m = attach(sv, L[L.dataset == ds])
        if synthetic:
            m = synth(m)
        out[ds] = m.reset_index(drop=True)
    return out


def heldout(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--long', nargs='+', required=True)
    ap.add_argument('--frozen', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--synthetic', action='store_true')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    fz = json.load(open(a.frozen))
    print('frozen', a.frozen, sha(a.frozen), flush=True)
    frames = heldout_frames(a.long, a.synthetic)
    dfs, rows = {}, []
    for ds, m in frames.items():
        F = Frame(m)
        d0 = predict(F, dict(V='V00', C='c0', M='M1', K='k0', S='s0', P='p0'))
        print(f'{ds}: V00 / M1 vs saved pi4-dlc max |diff| {float(np.abs(d0 - m["pi4-dlc"].values).max()):.2e}', flush=True)
        m['G1'] = predict(F, dict(V='V00', C='c0', M='M1', K='k0', S='s0', P='p1'))
        m['TOP1'] = predict(F, fz['configs'][fz['TOP1']])
        m['E5'] = np.mean([predict(F, fz['configs'][n]) for n in fz['E5']], 0)
        dfs[ds] = m
        rows.append(m[KEY + ['y', 'TOP1', 'E5', 'G1', 'cond_id']].assign(dataset=ds))
    pd.concat(rows, ignore_index=True).to_csv(os.path.join(a.out, 'heldout_pred.csv'), index=False)
    if a.synthetic:
        print('SYNTHETIC labels: pipeline test only; the numbers below are meaningless')
    import pi12_eval as E12
    res = {k: E12.gate_eval(dfs, k) for k in ('TOP1', 'E5', 'G1', 'pi4-dlc', 'pi2-com')}
    for k in ('TOP1', 'E5'):
        res[k]['improvement_claim'] = bool(res[k]['verdict'] == 'PASS' and res[k]['R'] < 0.911 and res[k]['R'] < 0.919)
    for k, r in res.items():
        print(f"{k}: R {r['R']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}] gates {r['gates']} -> {r['verdict']}")
        for d, p in r['per_dataset'].items():
            print(f"   {d}: LCO {p['LCO']['ratio']:.4f} better {p['LCO']['better']}/{p['LCO']['n_cond']}, pooled "
                  f"{p['LCO']['pooled']:.3f} vs {p['LCO']['pooled_best']:.3f}; ID {p['ID']['ratio']:.4f}, pooled "
                  f"{p['ID']['pooled']:.3f} vs {p['ID']['pooled_best']:.3f}; best {p['best']}")
    print('IMPROVEMENT CLAIM TOP1:', res['TOP1']['improvement_claim'], '| E5:', res['E5']['improvement_claim'])
    json.dump(res, open(os.path.join(a.out, 'eval_gate.json'), 'w'), indent=1, default=str)


# ----------------------------------------------------------------------------------------------- pipeline-test helper
def fake(argv):
    '''Fake component files on the saved DEV and held-out rows (random values; for pipeline tests with --synthetic only).'''
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(3)
    import pi13 as P13

    def make(sv, ds, vs):
        L = sv[KEY + ['y']].copy()
        L.insert(0, 'dataset', ds)
        L['x_thr'] = sv.groupby('cell').j.transform(lambda j: j * 10.0).values
        L['rate95'] = 0.001
        base = sv['stitch-ir'].values
        cols = {}
        for v in vs:
            for c in P13.CLIPS:
                cols[f'{v}|{c}|ridge'] = base + 0.01 * rng.standard_normal(len(sv))
                for k in P13.COMPS[1:]:
                    cols[f'{v}|{c}|{k}'] = 0.005 * rng.standard_normal(len(sv))
            cols[f'{v}|dnorm'] = rng.uniform(0.5, 4, len(sv))
            cols[f'{v}|rq95'] = 0.01
            cols[f'{v}|rq80'] = 0.005
        return pd.concat([L, pd.DataFrame(cols, index=L.index)], axis=1)
    halves = [VARS[:7], VARS[7:]]
    for i, vs in enumerate(halves):
        parts = []
        for ds in ('kit', 'evtol'):
            sv = pd.read_csv(os.path.join(ROOT, SAVED_DEV[ds]))
            parts.append(make(sv, ds, vs))
        pd.concat(parts).to_csv(os.path.join(a.out, f'long{i}.csv'), index=False)
    parts = [make(pd.read_csv(os.path.join(ROOT, p)), ds, VARS) for ds, p in SAVED_HO.items()]
    pd.concat(parts).to_csv(os.path.join(a.out, 'heldout_long.csv'), index=False)
    print('fake files written to', a.out)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    {'dev': dev, 'freeze': freeze, 'heldout': heldout, 'fake': fake}.get(cmd, lambda _: print(__doc__))(sys.argv[2:])
