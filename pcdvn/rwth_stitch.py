'''
Stage RS: pre-specified validation of the stitched partial-charge memory (paper 1, sec:stitch) on the RWTH home-storage
field data (Figgener et al. 2024). Pre-registration: research_notes/paper1/rwth_stitch_prereg.md (fixed before this file
was written); thresholds below are copied from it. Input: the output of rawcurves/rwth_extract.py.

Sample = (system, later valid capacity test); label = discharged Ah of the test's full-power discharge relative to the
system's reference (first valid) test; inputs = the system's operational charges before the test's cut, never a test
charge. Estimators are self-referenced (prediction = r(test) / r(reference)): current, hist, hist-w, stitch on the
per-cell voltage and on an IR-corrected axis, kscalar (pcdvn/kstitch.ScalarKF), stitch-lin / hist-w-lin (one LOSO
coefficient), time / thr trends (one LOSO coefficient), carry (uses the previous label). Split: leave-one-system-out
within each set (P: LMO/NMC, primary; L: LFP). Metric: per-system RMSE x100; ratios = geometric mean over systems,
bootstrap over systems, sign test over systems.

  python pcdvn/rwth_stitch.py --data /kaggle/tmp/rwth --out results/rwth_stitch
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
from kstitch import ScalarKF, LO, HI, THETA0, FREE                    # noqa: E402

SET_P = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]        # LMO/NMC, primary
SET_L = [14, 15, 17, 19, 20, 21]                    # LFP, secondary
STEP = 0.005                                        # V per cell
NHIST, R_WIN, R_MIN_N, R_MAX = 10, 200, 20, 0.05
MIN_SHARE, MAX_AGE = 0.05, 7 * 86400
GUARD, TC_GUARD, AFTER = 12 * 3600, 3600, 72 * 3600
I_ON, JOIN = 0.02, 90                               # x C_nom; blocks (15 min) joined inside label/test segments
# pre-specified thresholds (rwth_stitch_prereg.md section 7)
G0_SYS, G0_N = 6, 12
P0_EXT, P0_SHARE = 0.20, 0.50
H1_MAX, H1_WINS, H2_MAX, R_MAX_ = 0.85, 2 / 3, 0.80, 0.95
METHODS = ['current', 'hist', 'hist-w', 'stitch', 'current-ir', 'hist-w-ir', 'stitch-ir', 'kscalar'] + ['stitch-lin', 'hist-w-lin', 'time', 'thr', 'carry']

SYS = {}                                            # per-system inputs (shared with fork workers)


# ----------------------------------------------------------------------------------------------- inputs
def increments(v, q, grid):
    '''Charge per grid increment covered by one charge (NaN outside), as pcdvn/stitch_nasa.increments.'''
    v = np.maximum.accumulate(v)
    out = np.full(len(grid) - 1, np.nan)
    inside = (grid >= v[0]) & (grid <= v[-1])
    if inside.sum() < 2:
        return out
    k = np.flatnonzero(inside)
    out[k[:-1]] = np.diff(np.interp(grid[inside], v, q))
    return out


def make_grid(v0, v1):
    if len(v0) < 20:
        return None, 'fewer than 20 charges before the first test'
    lo = np.ceil(np.percentile(v0, 10) / STEP - 1e-6) * STEP
    hi = np.floor(np.percentile(v1, 90) / STEP + 1e-6) * STEP
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 0.05 - 1e-9:
        return None, f'grid too narrow ({lo:.3f}-{hi:.3f} V)'
    return np.round(np.arange(lo, hi + STEP / 2, STEP), 4), ''


def seg_runs(mask, tb):
    '''Runs of mask joined across <= JOIN blocks without a missing block: list of [a, z).'''
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    out = []
    for a, z in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if out and a - out[-1][1] <= JOIN and (np.diff(tb[out[-1][1] - 1:a + 1]) == 10).all():
            out[-1][1] = z
        else:
            out.append([a, z])
    return out


def test_window(d, k, t_k, c_nom):
    '''Label discharge and test charge of test k (block indices of its window); timing only, no capacity.'''
    tb, n, i = d[f'test{k}_tb'], d[f'test{k}_n'], d[f'test{k}_i'].astype(float)
    ok = n >= 5
    dis = [s for s in seg_runs(ok & (i < -I_ON * c_nom), tb) if tb[s[0]] >= t_k - GUARD]
    if not dis:
        return None, None
    ah = [-d[f'test{k}_ah'][a:z].sum() for a, z in dis]
    a, z = dis[int(np.argmax(ah))]
    chg = [s for s in seg_runs(ok & (i > I_ON * c_nom), tb) if tb[s[1] - 1] <= tb[a]]
    return (a, z), (chg[-1] if chg else None)


def r_running(rj):
    '''Causal ohmic resistance per charge: median of the previous R_WIN valid jumps (NaN with < R_MIN_N).'''
    valid = np.where((rj > 0) & (rj < R_MAX), rj, np.nan)
    s = pd.Series(valid).shift(1)
    med = s.rolling(R_WIN, min_periods=1).median().values
    cnt = s.notna().cumsum().values
    return np.where(cnt >= R_MIN_N, med, np.nan)


def load_system(path, tests):
    d = dict(np.load(path))
    sid, c_nom = int(d['system']), float(d['c_nom'])
    tt = tests[tests.system == sid].sort_values('test')
    seg = pd.DataFrame({k[4:]: d[k] for k in d if k.startswith('seg_')})
    off = d['ch_off']
    # test windows: label discharge, test charge, cut and exclusion interval (inputs and timing only)
    win = []
    for _, r in tt.iterrows():
        k, t_k = int(r.test), int(r.t_test)
        dis, tc = test_window(d, k, t_k, c_nom)
        tb = d[f'test{k}_tb']
        t_tc = int(tb[tc[0]]) if tc is not None else None
        cut = min(t_k - GUARD, t_tc - TC_GUARD) if t_tc is not None else t_k - GUARD
        win.append({'test': k, 't_test': t_k, 't_cut': cut, 'dis': dis, 'tc': tc, 't_tc': t_tc})
    excl = np.zeros(len(seg), bool)
    for w in win:
        excl |= (seg.t1.values > w['t_cut']) & (seg.t0.values < w['t_test'] + AFTER)
    op = np.flatnonzero(~excl)
    op = op[np.argsort(seg.t1.values[op], kind='stable')]
    t1 = seg.t1.values[op].astype(float)
    tr = [(d['ch_v'][off[j]:off[j + 1]].astype(float), d['ch_i'][off[j]:off[j + 1]].astype(float),
           d['ch_q'][off[j]:off[j + 1]].astype(float)) for j in op]
    rr = r_running(seg.r_jump.values[op].astype(float))
    before0 = t1 <= win[0]['t_cut']
    out = {'sid': sid, 'c_nom': c_nom, 'win': win, 't1': t1, 't0': seg.t0.values[op].astype(float),
           'day': d['day_day'], 'ah_chg': d['day_ah_chg'], 'excluded': int(excl.sum()), 'd': d, 'note': {}}
    for ax in ('raw', 'ir'):
        if ax == 'raw':
            vv = [v for v, _, _ in tr]
        else:
            vv = [v - i * r if np.isfinite(r) else None for (v, i, _), r in zip(tr, rr)]
        has = np.array([x is not None for x in vv])
        v0 = np.array([x[0] for x, b in zip(vv, before0) if x is not None and b])
        v1 = np.array([x.max() for x, b in zip(vv, before0) if x is not None and b])
        grid, why = make_grid(v0, v1)
        out[f'grid_{ax}'] = grid
        if grid is None:
            out['note'][ax] = why
            continue
        inc = np.full((len(op), len(grid) - 1), np.nan)
        for j in np.flatnonzero(has):
            inc[j] = increments(vv[j], tr[j][2], grid)
        out[f'inc_{ax}'] = inc
        ff = np.where(np.isfinite(inc), np.arange(len(op))[:, None], -1)
        out[f'ff_{ax}'] = np.maximum.accumulate(ff, axis=0)
        k0 = np.searchsorted(t1, win[0]['t_cut'], side='right') - 1
        out[f'ref_{ax}'] = memory(out, ax, k0)[0]
        ref = out[f'ref_{ax}']
        cov = np.isfinite(inc) & np.isfinite(ref)[None, :]
        share = np.where(cov, ref[None, :], 0).sum(1) / np.nansum(ref) if np.nansum(ref) > 0 else np.zeros(len(op))
        out[f'usable_{ax}'] = (cov.sum(1) >= 2) & (share >= MIN_SHARE)
    return out


def memory(s, ax, k):
    '''Stitched memory after operational charge k: increments and the end time of the charge that supplied them.'''
    G = s[f'inc_{ax}'].shape[1]
    if k < 0:
        return np.full(G, np.nan), np.full(G, np.nan)
    li = s[f'ff_{ax}'][k]
    inc = s[f'inc_{ax}']
    m = np.where(li >= 0, inc[np.clip(li, 0, None), np.arange(G)], np.nan)
    seen = np.where(li >= 0, s['t1'][np.clip(li, 0, None)], np.nan)
    return m, seen


def ratios_at(s, ax, t_cut):
    '''current / hist / hist-w / stitch curve-scale ratios at a cut, plus inputs-only diagnostics.'''
    nan = {'current': np.nan, 'hist': np.nan, 'hist-w': np.nan, 'stitch': np.nan}
    if s.get(f'grid_{ax}') is None:
        return nan, {}
    k = np.searchsorted(s['t1'], t_cut, side='right') - 1
    ref, inc, use = s[f'ref_{ax}'], s[f'inc_{ax}'], s[f'usable_{ax}']
    m, seen = memory(s, ax, k)
    J = np.isfinite(m) & np.isfinite(ref)
    out = dict(nan)
    if J.any() and ref[J].sum() > 0:
        out['stitch'] = m[J].sum() / ref[J].sum()
    u = np.flatnonzero(use[:k + 1])
    diag = {'n_charges': k + 1, 'n_usable': len(u)}
    if len(u) == 0:
        return out, diag
    def pooled(idx):
        c = np.isfinite(inc[idx]) & np.isfinite(ref)[None, :]
        return np.where(c, inc[idx], 0).sum() / np.where(c, ref[None, :], 0).sum()
    last = u[-1]
    out['current'] = pooled(u[-1:])
    out['hist'] = pooled(u[-NHIST:])
    tau = np.nanmin(seen[J]) if J.any() else s['t1'][last]
    w = u[s['t1'][u] >= tau]
    if len(w) < NHIST:
        w = u[-NHIST:]
    out['hist-w'] = pooled(w)
    G = len(ref)
    cov_last = np.isfinite(inc[last])
    ext = (np.isfinite(m) & ~cov_last).sum() / G
    diag.update({'last_age_h': (t_cut - s['t1'][last]) / 3600, 'ext_frac': ext,
                 'last_cov': cov_last.sum() / G, 'mem_cov': np.isfinite(m).sum() / G,
                 'mem_span_d': (t_cut - tau) / 86400 if np.isfinite(tau) else np.nan, 'n_histw': len(w)})
    return out, diag


# ----------------------------------------------------------------------------------------------- kscalar
def run_kf(s, theta):
    '''ScalarKF over all operational charges of a system (raw axis); estimate after every charge and the log-lik.'''
    ref = s['ref_raw']
    ok = np.isfinite(ref)
    prior = np.interp(np.arange(len(ref)), np.flatnonzero(ok), ref[ok]) if ok.any() else np.full(len(ref), 1e-3)
    prior = np.clip(prior, 1e-9, None)
    frac = prior / prior.sum()
    m_inc = float(np.nanmean(np.abs(ref))) if ok.any() else 1e-3
    kf = ScalarKF(prior, theta, m_inc)
    inc, use = s['inc_raw'], s['usable_raw']
    est = np.empty(len(inc))
    for k in range(len(inc)):
        kf.predict()
        if use[k]:
            f = np.flatnonzero(np.isfinite(inc[k]))
            i0, i1 = f[0], f[-1] + 1
            if np.isfinite(inc[k, i0:i1]).all() and frac[i0:i1].sum() >= MIN_SHARE:
                kf.update(i0, i1, np.nan_to_num(inc[k]), frac)
        est[k] = kf.features()[0]
    return est, kf.ll


def fit_kscalar(train, seed=0):
    from scipy.optimize import minimize
    train = [t for t in sorted(train) if SYS[t].get('grid_raw') is not None]
    rng = np.random.default_rng(seed)
    fit = sorted(rng.choice(train, min(5, len(train)), replace=False)) if train else []
    free, t0 = FREE['kscalar'], THETA0['kscalar']

    def full(x):
        t = t0.copy()
        t[free] = x
        return t

    def nll(x):
        with np.errstate(all='ignore'):
            v = -sum(run_kf(SYS[c], full(x))[1] for c in fit)
        return v if np.isfinite(v) else 1e30
    if not fit:
        return t0, 0
    x0 = t0[free]
    simplex = np.clip(x0 + np.vstack([np.zeros(len(free)), 0.7 * np.eye(len(free))]), LO[free], HI[free])
    res = minimize(nll, x0, method='Nelder-Mead', bounds=list(zip(LO[free], HI[free])),
                   options={'maxiter': 80, 'xatol': 0.05, 'fatol': 0.5, 'initial_simplex': simplex})
    return full(np.clip(res.x, LO[free], HI[free])), int(res.nfev)


def kscalar_fold(spec):
    test_sid, train = spec
    theta, nfev = fit_kscalar(train)
    s = SYS[test_sid]
    if s.get('grid_raw') is None:
        return test_sid, {}, nfev
    with np.errstate(all='ignore'):
        est, _ = run_kf(s, theta)
    out = {}
    for w in s['win']:
        k = np.searchsorted(s['t1'], w['t_cut'], side='right') - 1
        out[w['test']] = est[k] if k >= 0 else np.nan
    return test_sid, out, nfev


# ----------------------------------------------------------------------------------------------- labels
def label(s, w, hi):
    d, k, c_nom = s['d'], w['test'], s['c_nom']
    if w['dis'] is None:
        return np.nan, 'no discharge >= 0.02 C after t_test - 12 h'
    a, z = w['dis']
    tb, n, i, v = d[f'test{k}_tb'], d[f'test{k}_n'], d[f'test{k}_i'].astype(float), d[f'test{k}_v'].astype(float)
    cap = float(-d[f'test{k}_ah'][a:z].sum())
    db = (i[a:z] < -I_ON * c_nom) & (n[a:z] >= 5)
    n_series = int(d['n_series'])
    pre = (tb >= tb[a] - 86400) & (tb < tb[a]) & (i > I_ON * c_nom) & (n >= 5)
    vmax = v[pre].max() / n_series if pre.any() else -np.inf
    if cap < 0.40 * c_nom:
        return np.nan, 'discharged < 0.40 C_nom'
    if np.median(-i[a:z][db]) < 0.10 * c_nom:
        return np.nan, 'median discharge current < 0.10 C_nom'
    if (np.diff(tb[a:z]) != 10).any() or (n[a:z] < 5).any():
        return np.nan, 'missing block inside the discharge'
    if hi is None or vmax < hi - 0.02:
        return np.nan, 'not full before the discharge'
    return cap, 'valid'


# ----------------------------------------------------------------------------------------------- statistics
def pair(sr, num, den, boot=10000):
    '''sr: per-sample predictions with columns sid, y and methods. Per-system RMSE on common samples.'''
    ok = sr[num].notna() & sr[den].notna()
    g = sr[ok].groupby('sid')
    ra = g.apply(lambda x: np.sqrt(np.mean((x[num] - x.y) ** 2)))
    rb = g.apply(lambda x: np.sqrt(np.mean((x[den] - x.y) ** 2)))
    r = (ra / rb).values if len(ra) else np.array([])
    r = r[np.isfinite(r) & (r > 0)]
    out = {'num': num, 'den': den, 'n_sys': len(r), 'n_samples': int(ok.sum())}
    if len(r) == 0:
        return {**out, 'ratio': np.nan, 'lo': np.nan, 'hi': np.nan, 'better': 0, 'sign_p': np.nan, 'wilcoxon_p': np.nan}
    from scipy.stats import binomtest, wilcoxon
    lr = np.log(r)
    idx = np.random.default_rng(0).integers(0, len(r), (boot, len(r)))
    bs = np.exp(lr[idx].mean(1))
    k, n = int((r < 1).sum()), int((r != 1).sum())
    try:
        wp = float(wilcoxon(lr).pvalue) if n else np.nan
    except ValueError:
        wp = np.nan
    return {**out, 'ratio': float(np.exp(lr.mean())), 'lo': float(np.percentile(bs, 2.5)),
            'hi': float(np.percentile(bs, 97.5)), 'better': k, 'sign_p': float(binomtest(k, n).pvalue) if n else np.nan,
            'wilcoxon_p': wp}


def fmt(r):
    return (f'{r["num"]}/{r["den"]} {r["ratio"]:.3f} [{r["lo"]:.3f}, {r["hi"]:.3f}], better in {r["better"]}/'
            f'{r["n_sys"]} systems ({r["n_samples"]} samples), sign p {r["sign_p"]:.2g}, Wilcoxon p {r["wilcoxon_p"]:.2g}')


def loso_slope(df, x, target, sid):
    '''Least-squares slope through the origin of target on x, fitted on the other systems' samples.'''
    tr = df[(df.sid != sid) & df[x].notna() & df[target].notna()]
    den = (tr[x] ** 2).sum()
    return (tr[x] * tr[target]).sum() / den if den > 0 else 0.0


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='results/rwth')
    ap.add_argument('--out', default='results/rwth_stitch')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--boot', type=int, default=10000)
    args = ap.parse_args()
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    os.makedirs(args.out, exist_ok=True)
    if not os.path.isdir(args.data):     # on Kaggle: the extraction kernel's output is attached as a source
        z = glob.glob('/kaggle/input/**/rwth.zip', recursive=True)
        dirs = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/systems.csv', recursive=True)]
        if z:
            import zipfile
            zipfile.ZipFile(z[0]).extractall(args.data)
        elif dirs:
            args.data = dirs[0]
        else:
            sys.exit(f'no data: {args.data} does not exist and no rwth.zip / systems.csv under /kaggle/input')
    if not os.path.exists(os.path.join(args.data, 'tests.csv')):      # zip with a top-level folder
        hit = glob.glob(os.path.join(args.data, '**', 'tests.csv'), recursive=True)
        args.data = os.path.dirname(hit[0])
    t_start = time.time()
    tests = pd.read_csv(os.path.join(args.data, 'tests.csv'))
    meta = pd.read_csv(os.path.join(args.data, 'systems.csv'))
    for sid in SET_P + SET_L:
        p = os.path.join(args.data, f'sys{sid:02d}.npz')
        if not os.path.exists(p):
            print(f'system {sid}: no extraction file, skipped')
            continue
        SYS[sid] = load_system(p, tests)
    print(f'loaded {len(SYS)} systems in {time.time() - t_start:.0f} s', flush=True)

    # ---------------- inputs only: grids, cuts, sample table, P0 (no label is computed before P0 is printed)
    grows, rows = [], []
    for sid, s in SYS.items():
        chem = meta.loc[meta.system == sid, 'chemistry'].iloc[0] if (meta.system == sid).any() else '?'
        grows.append({'sid': sid, 'set': 'P' if sid in SET_P else 'L', 'chemistry': chem, 'n_charges': len(s['t1']),
                      'excluded_test_charges': s['excluded'],
                      **{f'{ax}_{e}': (round(float(s[f'grid_{ax}'][i]), 3) if s[f'grid_{ax}'] is not None else np.nan)
                         for ax in ('raw', 'ir') for e, i in (('lo', 0), ('hi', -1))},
                      'note': '; '.join(f'{k}: {v}' for k, v in s['note'].items())})
        for w in s['win']:
            rr, diag = ratios_at(s, 'raw', w['t_cut'])
            ri, _ = ratios_at(s, 'ir', w['t_cut'])
            rows.append({'sid': sid, 'set': 'P' if sid in SET_P else 'L', 'test': w['test'],
                         'date': pd.to_datetime(w['t_test'], unit='s').strftime('%Y-%m-%d'),
                         'cut_h': (w['t_cut'] - w['t_test']) / 3600, 'found_dis': w['dis'] is not None,
                         'found_tc': w['tc'] is not None, **diag, **rr,
                         **{f'{k}-ir': v for k, v in ri.items()}})
    gdf = pd.DataFrame(grows).sort_values('sid')
    gdf.to_csv(os.path.join(args.out, 'grids.csv'), index=False)
    print('\n=== grids per system (label-free, from charges before the first test; per-cell volts)')
    print(gdf.to_string(index=False))
    S = pd.DataFrame(rows)
    if 'last_age_h' not in S:
        S['last_age_h'] = np.nan
    S['filter_ok'] = S.last_age_h.notna() & (S.last_age_h * 3600 <= MAX_AGE)
    cols = ['sid', 'test', 'date', 'cut_h', 'found_dis', 'found_tc', 'n_charges', 'n_usable', 'last_age_h',
            'last_cov', 'mem_cov', 'ext_frac', 'mem_span_d', 'n_histw', 'filter_ok']
    print('\n=== tests (inputs only): cut relative to the test start, last usable charge age, coverage of the grid by '
          'the last charge and by the memory, memory extension, memory time span')
    print(S[[c for c in cols if c in S]].round(3).to_string(index=False))
    pre = S[(S.test > 0) & S.filter_ok].copy()          # P0: tests after the first passing the filter (no label used)
    pre['extended'] = pre.ext_frac >= P0_EXT
    pre[['sid', 'set', 'test', 'ext_frac', 'extended', 'last_cov', 'mem_cov']].to_csv(
        os.path.join(args.out, 'preflight.csv'), index=False)
    pp = pre[pre.set == 'P']
    p0_share = float(pp.extended.mean()) if len(pp) else np.nan
    p0 = bool(len(pp) and p0_share >= P0_SHARE)
    print('\n=== P0 pre-flight (inputs only): share of later tests whose memory extends the last usable charge by '
          f'>= {P0_EXT:.0%} of the grid')
    print(pre.groupby('set')[['extended', 'ext_frac', 'last_cov', 'mem_cov']].mean().round(3).to_string())
    print(f'P0 (set P): share {p0_share:.3f} (>= {P0_SHARE}) over {len(pp)} later tests -> {"PASS" if p0 else "FAIL"}',
          flush=True)

    # ---------------- labels
    labs = []
    for sid, s in SYS.items():
        for w in s['win']:
            cap, why = label(s, w, s['grid_raw'][-1] if s['grid_raw'] is not None else None)
            labs.append({'sid': sid, 'test': w['test'], 'cap': cap, 'status': why})
    L = pd.DataFrame(labs)
    S = S.merge(L, on=['sid', 'test'])
    print('\n=== label validity (counts)')
    print(S.groupby(['set', 'status']).size().to_string())
    S['soh_nom'] = S.cap / S.sid.map({k: v['c_nom'] for k, v in SYS.items()})
    v = S.soh_nom.dropna()
    if len(v):
        print(f'label plausibility (SOH vs nominal; paper ~0.75-1.05): median {v.median():.3f}, range '
              f'[{v.min():.3f}, {v.max():.3f}], share in [0.6, 1.2] {v.between(0.6, 1.2).mean():.2f}')
    # reference = first valid test passing the filter; samples = later valid tests passing the filter
    S['ok'] = S.cap.notna() & S.filter_ok
    ref = S[S.ok].sort_values('test').groupby('sid').first()
    S['ref_test'] = S.sid.map(ref.test)
    S['y'] = S.cap / S.sid.map(ref.cap)
    S['is_sample'] = S.ok & S.ref_test.notna() & (S.test > S.ref_test)
    # throughput between cuts
    def efc(sid, t):
        s = SYS[sid]
        return float(s['ah_chg'][s['day'] * 86400 < t].sum()) / s['c_nom']
    cut_of = {(r.sid, r.test): w['t_cut'] for r in S.itertuples() for w in SYS[r.sid]['win'] if w['test'] == r.test}
    D = []
    for sid, g in S.groupby('sid'):
        if g.ref_test.isna().all():
            continue
        rt = int(g.ref_test.iloc[0])
        r0 = g[g.test == rt].iloc[0]
        t_ref = cut_of[(sid, rt)]
        prev_y = 1.0
        for _, r in g.sort_values('test').iterrows():
            if not r.is_sample:
                continue
            row = {'sid': sid, 'set': r.set, 'test': r.test, 'date': r.date, 'y': r.y,
                   'dt_y': (cut_of[(sid, r.test)] - t_ref) / 86400 / 365.25,
                   'defc': efc(sid, cut_of[(sid, r.test)]) - efc(sid, t_ref), 'carry': prev_y}
            for e in ['current', 'hist', 'hist-w', 'stitch', 'current-ir', 'hist-w-ir', 'stitch-ir']:
                row[e] = r[e] / r0[e] if np.isfinite(r[e]) and np.isfinite(r0[e]) and r0[e] > 0 else np.nan
            D.append(row)
            prev_y = r.y
    D = pd.DataFrame(D)
    n_p = D[D.set == 'P'].sid.nunique() if len(D) else 0
    print(f'\nsamples: {len(D)} later tests in {D.sid.nunique() if len(D) else 0} systems; set P {int((D.set == "P").sum()) if len(D) else 0} '
          f'samples in {n_p} systems', flush=True)
    g0 = bool(len(D) and n_p >= G0_SYS and (D.set == 'P').sum() >= G0_N)
    if not len(D):
        print('=== GO / NO-GO (pre-specified: research_notes/paper1/rwth_stitch_prereg.md)\n  VERDICT: INSUFFICIENT (no samples)')
        json.dump({'verdict': 'INSUFFICIENT', 'n_samples': 0}, open(os.path.join(args.out, 'verdict.json'), 'w'))
        return

    # ---------------- kscalar (LOSO within each set; label-free fit)
    specs = []
    for sset in (SET_P, SET_L):
        present = [x for x in sset if x in SYS]
        for sid in present:
            if sid in D.sid.values:
                specs.append((sid, [x for x in present if x != sid]))
    if args.jobs > 1 and len(specs) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(args.jobs) as pool:
            kres = pool.map(kscalar_fold, specs, chunksize=1)
    else:
        kres = [kscalar_fold(sp) for sp in specs]
    kmap = {sid: (out, nfev) for sid, out, nfev in kres}
    kk = []
    for r in D.itertuples():
        out = kmap.get(r.sid, ({}, 0))[0]
        rt = int(S[S.sid == r.sid].ref_test.iloc[0])
        a, b = out.get(r.test, np.nan), out.get(rt, np.nan)
        kk.append(a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan)
    D['kscalar'] = kk
    print('kscalar fits (nfev per held-out system):', {k: v[1] for k, v in kmap.items()}, flush=True)

    # ---------------- LOSO one-coefficient estimators (within each set)
    for e, base in (('stitch-lin', 'stitch'), ('hist-w-lin', 'hist-w')):
        D[e] = np.nan
        D['_x'] = D[base] - 1
        D['_t'] = D.y - 1
        for sid in D.sid.unique():
            st = D.set[D.sid == sid].iloc[0]
            sub = D[D.set == st]
            beta = loso_slope(sub, '_x', '_t', sid)
            m = D.sid == sid
            D.loc[m, e] = 1 + beta * D.loc[m, '_x']
    D['_t'] = 1 - D.y
    for e, x in (('time', 'dt_y'), ('thr', 'defc')):
        D[e] = np.nan
        for sid in D.sid.unique():
            st = D.set[D.sid == sid].iloc[0]
            alpha = loso_slope(D[D.set == st], x, '_t', sid)
            m = D.sid == sid
            D.loc[m, e] = 1 - alpha * D.loc[m, x]
    D = D.drop(columns=['_x', '_t'])
    D.to_csv(os.path.join(args.out, 'predictions.csv'), index=False)
    S.drop(columns=['cap', 'soh_nom', 'y']).to_csv(os.path.join(args.out, 'samples.csv'), index=False)
    S[['sid', 'test', 'date', 'status']].to_csv(os.path.join(args.out, 'labels.csv'), index=False)

    # ---------------- errors and ratios
    long = D.melt(id_vars=['sid', 'set', 'test', 'y'], value_vars=METHODS, var_name='method', value_name='p')
    long['se'] = (long.p - long.y) ** 2
    sr = long.groupby(['set', 'sid', 'method']).agg(rmse=('se', lambda x: np.sqrt(x.mean()) * 100),
                                                    n=('p', lambda x: int(x.notna().sum()))).reset_index()
    sr.to_csv(os.path.join(args.out, 'systems_rmse.csv'), index=False)
    print('\n=== per-system RMSE x100 (pp of the first-test capacity); label SD within system for scale')
    tab = sr.pivot_table(index=['set', 'sid'], columns='method', values='rmse').reindex(columns=METHODS)
    tab['label_sd'] = D.groupby(['set', 'sid']).y.std() * 100
    tab['n'] = D.groupby(['set', 'sid']).size()
    print(tab.round(2).to_string())
    print('-- mean over systems')
    print(tab.groupby('set').mean().round(2).to_string())
    pairs = [('stitch', 'hist-w'), ('stitch', 'current'), ('stitch', 'hist'), ('stitch', 'kscalar'),
             ('stitch-ir', 'hist-w-ir'), ('stitch-ir', 'current-ir'), ('stitch-ir', 'stitch'),
             ('stitch-lin', 'hist-w-lin'), ('stitch', 'time'), ('hist-w', 'time'), ('stitch-lin', 'time'),
             ('hist-w', 'current'), ('kscalar', 'current'), ('time', 'carry'), ('thr', 'time')]
    rr = []
    for st in ('P', 'L'):
        sub = D[D.set == st]
        for num, den in pairs:
            rr.append({**pair(sub, num, den, args.boot), 'set': st})
    rr = pd.DataFrame(rr)
    rr.to_csv(os.path.join(args.out, 'ratios.csv'), index=False)
    print('\n=== ratios: geometric mean over systems of per-system RMSE ratios, 95% bootstrap CI over systems')
    print(rr.round(3).to_string(index=False))

    def get(num, den, st='P'):
        q = rr[(rr.num == num) & (rr.den == den) & (rr.set == st)]
        return q.iloc[0].to_dict()
    h1, h2, rob = get('stitch', 'hist-w'), get('stitch', 'current'), get('stitch', 'hist')
    need = int(np.ceil(H1_WINS * h1['n_sys'] - 1e-9))
    v = {'G0': g0, 'P0': p0,
         'H1': bool(h1['ratio'] <= H1_MAX and h1['hi'] < 1 and h1['better'] >= need and h1['n_sys'] > 0),
         'H2': bool(h2['ratio'] <= H2_MAX), 'R': bool(rob['ratio'] <= R_MAX_)}
    ir = get('stitch-ir', 'hist-w-ir')
    ir_meets = bool(ir['ratio'] <= H1_MAX and ir['hi'] < 1 and ir['better'] >= int(np.ceil(H1_WINS * ir['n_sys'] - 1e-9))
                    and ir['n_sys'] > 0)
    if not v['G0']:
        verdict = 'INSUFFICIENT'
    elif not v['P0']:
        verdict = 'UNINFORMATIVE'
    elif v['H1']:
        verdict = 'POSITIVE' if v['H2'] and v['R'] else 'PARTIAL'
    else:
        verdict = 'NULL'
    ok = lambda b: 'PASS' if b else 'FAIL'                                  # noqa: E731
    print('\n=== GO / NO-GO (pre-specified: research_notes/paper1/rwth_stitch_prereg.md)')
    print(f'  G0 sufficiency: set P {n_p} systems (>= {G0_SYS}), {int((D.set == "P").sum())} samples (>= {G0_N}) '
          f'-> {ok(v["G0"])}')
    print(f'  P0 informativeness (inputs only): share {p0_share:.3f} (>= {P0_SHARE}) -> {ok(v["P0"])}')
    print(f'  H1 primary  P {fmt(h1)} (<= {H1_MAX}, CI hi < 1, wins >= {need}) -> {ok(v["H1"])}')
    print(f'  H2          P {fmt(h2)} (<= {H2_MAX}) -> {ok(v["H2"])}')
    print(f'  R  robust   P {fmt(rob)} (<= {R_MAX_}) -> {ok(v["R"])}')
    print(f'  reported: P {fmt(ir)}{" (meets the H1 thresholds; exploratory secondary)" if ir_meets else ""}')
    for num, den in (('stitch', 'kscalar'), ('stitch-lin', 'hist-w-lin'), ('stitch', 'time'),
                     ('hist-w', 'time')):
        print(f'  reported: P {fmt(get(num, den))}')
    for num, den in (('stitch', 'hist-w'), ('stitch', 'current'), ('stitch-ir', 'hist-w-ir')):
        print(f'  reported: L (LFP) {fmt(get(num, den, "L"))}')
    print(f'  VERDICT: {verdict}', v)
    json.dump({'verdict': verdict, 'gates': v, 'P0_share': p0_share, 'H1': h1, 'H2': h2, 'R': rob, 'IR': ir,
               'IR_meets_H1_thresholds': ir_meets, 'n_samples': len(D), 'n_systems_P': n_p,
               'label_status': S.groupby('status').size().to_dict()},
              open(os.path.join(args.out, 'verdict.json'), 'w'), indent=1, default=str)
    print(f'done in {(time.time() - t_start) / 60:.1f} min')


if __name__ == '__main__':
    main()
