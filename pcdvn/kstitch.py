'''
Probabilistic stitching (kstitch): a Kalman filter over the binned charge curve. Go/no-go Stage 0, GRAYBOX_NOTES §19.

pcdvn/stitch.py keeps, per voltage increment, the latest (or an EMA of the) charge seen in earlier partial charges.
Under sensor noise the latest reading is noisy and a fixed EMA lags on clean data, and no fixed memory wins everywhere.
kstitch treats the 16-bin charge curve x_k of a battery as a latent state that drifts with ageing and every partial
charge as a noisy, window-limited observation of it:
  state       x_k (16 bin charges) and a per-bin fade rate v_k; x_k = x_{k-1} + v_{k-1} + w, v_k = v_{k-1} + u
  process     w, u Gaussian with per-bin scale q * xbar_b and a common-mode share rho (ageing moves all bins together,
              so a charge in one window also updates the bins it did not cover)
  observation the charge of every bin touched by the window; a partly covered bin is observed through the share of the
              bin's charge in the covered increments (from an EMA fine memory); noise = a per-charge gain error common
              to the whole window (sd sigma_g, rank one) + independent increment noise (sd sigma_e per increment)
  parameters  (sigma_e, sigma_g, q_x, q_v, rho) are fitted per run by maximising the innovation likelihood of the
              unlabeled charges of up to 5 training batteries (no labels, no test data; bounded Nelder-Mead with equal
              log-steps); the prior curve is the mean of the training batteries' first 10 charges (a nominal,
              datasheet-like fresh-cell curve)
  features    filtered bin charges, their sum, the sd of the sum and of every bin; gradient boosting maps them to SOH
kscalar is the Zheng et al. (2019) / Lai et al. (2021) style control: every partial charge is first turned into a
capacity estimate (window charge / the window's share of the full curve) and a scalar Kalman filter with a fade trend
fuses these estimates. kstitch must beat it for the curve latent to be a contribution (threshold (c)).
kstitch-nog (--ablation) fixes sigma_g ~ 0 (no common gain error). dstitch is field/memory.py on fully covered bins.

The random windows and sensor noise are drawn exactly as in pcdvn/stitch.py (same seeds, same random stream), so all
stitch.py estimators are recomputed here on the same simulated charges.

Conformal intervals (all training batteries labeled): 3-fold out-of-battery predictions on the training batteries give
scores |y - yhat| / s, s = |a| sd_total + median(|a| sd_total), a = slope of SOH on the stitched total; the 90% quantile
of the scores scales s on the test batteries. Raw intervals: yhat +- 1.645 |a| sd_total.

  python pcdvn/kstitch.py --group XJTU:2C --scenario noisy --seed 0 --out results/kstitch
  python pcdvn/kstitch.py --svd --out results/kstitch          # Stage -1: low-rank check of the true curves
'''
import argparse
import copy
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'field'))
import stitch as S                                                   # noqa: E402
from memory import BinMemory, K as DS_K, H as DS_H                    # noqa: E402

NB = S.NB
LO = np.log([1e-4, 1e-5, 1e-7, 1e-9, 1e-3])                          # bounds of the 5 parameters
HI = np.log([0.2, 0.05, 0.1, 0.05, 0.99])
THETA0 = {'kstitch': np.log([0.01, 0.005, 1e-3, 1e-5, 0.5]),           # (sigma_e, sigma_g, q_x, q_v, rho)
          'kstitch-nog': np.log([0.01, 1e-5, 1e-3, 1e-5, 0.5]),
          'kscalar': np.log([0.01, 1e-5, 1e-3, 1e-5, 0.02])}           # (sigma_e, -, q_x, q_v, sigma_share)
FREE = {'kstitch': [0, 1, 2, 3, 4], 'kstitch-nog': [0, 2, 3, 4], 'kscalar': [0, 2, 3, 4]}  # g fixed at its floor


def observe(b, grid, rng, scenario):
    '''The partial charges of one battery, drawing the random stream exactly as stitch.simulate does.'''
    wmin, wmax, topup, p_obs = S.SCENARIOS[scenario]
    qv = b['qv']
    L, step = qv.shape[1], grid[1] - grid[0]
    dq = np.diff(qv, axis=1)
    if scenario == 'noisy':
        dq = dq * (1 + 0.01 * rng.standard_normal((len(dq), 1))) + 0.02 * np.abs(dq).mean() * rng.standard_normal(dq.shape)
    win = []
    for k in range(len(qv)):
        if rng.random() < p_obs:
            if topup:
                i0, i1 = int(rng.integers(0, L - 1 - 4)), L - 1
            else:
                nw = min(L - 1, max(2, int(round(rng.uniform(wmin, wmax) / step))))
                i0 = int(rng.integers(0, L - nw))
                i1 = i0 + nw
            win.append((i0, i1))
        else:
            win.append(None)
    return dq, win


class CurveKF:
    def __init__(self, prior, theta, m_inc, edges, common=True):
        e, g, qx, qv, rho = np.exp(theta)
        self.se2, self.sg2, self.edges = (e * m_inc) ** 2, g ** 2, edges
        rho = rho if common else 0.0
        c = (1 - rho) * np.diag(prior ** 2) + rho * np.outer(prior, prior)
        self.Q = np.block([[qx ** 2 * c, np.zeros((NB, NB))], [np.zeros((NB, NB)), qv ** 2 * c]])
        self.F = np.block([[np.eye(NB), np.eye(NB)], [np.zeros((NB, NB)), np.eye(NB)]])
        self.m = np.r_[prior, np.zeros(NB)]
        self.P = np.diag(np.r_[(0.2 * prior) ** 2, (1e-3 * prior) ** 2])
        self.ll = 0.0

    def predict(self):
        self.m = self.F @ self.m
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, i0, i1, y, share):
        rows, ys, ns = [], [], []
        for bi, (a, z) in enumerate(zip(self.edges[:-1], self.edges[1:])):
            lo, hi = max(a, i0), min(z, i1)
            if hi > lo:
                h = np.zeros(2 * NB)
                h[bi] = share[lo:hi].sum()
                rows.append(h); ys.append(y[lo:hi].sum()); ns.append(hi - lo)
        H, ys = np.array(rows), np.array(ys)
        hx = H @ self.m
        R = np.diag(np.array(ns) * self.se2) + self.sg2 * np.outer(hx, hx)
        Sm = H @ self.P @ H.T + R
        r = ys - hx
        K = np.linalg.solve(Sm, H @ self.P).T
        self.m = self.m + K @ r
        self.P = self.P - K @ H @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        c = np.linalg.cholesky(Sm)
        u = np.linalg.solve(c, r)
        self.ll -= np.log(np.diag(c)).sum() + 0.5 * u @ u

    def features(self):
        Px = self.P[:NB, :NB]
        return np.r_[self.m[:NB], self.m[:NB].sum(), np.sqrt(max(Px.sum(), 0)), np.sqrt(np.clip(np.diag(Px), 0, None))]


class ScalarKF:
    '''Capacity estimate per partial charge, fused by a scalar Kalman filter with a fade trend.'''
    def __init__(self, prior, theta, m_inc):
        e, g, qx, qv, s = np.exp(theta)
        tot = prior.sum()
        self.se2, self.sg2, self.ss2 = (e * m_inc) ** 2, g ** 2, s ** 2
        self.Q = np.diag([(qx * tot) ** 2, (qv * tot) ** 2])
        self.F = np.array([[1.0, 1.0], [0.0, 1.0]])
        self.m, self.P, self.ll = np.array([tot, 0.0]), np.diag([(0.2 * tot) ** 2, (1e-3 * tot) ** 2]), 0.0

    def predict(self):
        self.m = self.F @ self.m
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, i0, i1, y, frac):
        sw = frac[i0:i1].sum()
        z = y[i0:i1].sum() / sw
        R = (self.sg2 + self.ss2) * self.m[0] ** 2 + (i1 - i0) * self.se2 / sw ** 2
        s = self.P[0, 0] + R
        r = z - self.m[0]
        k = self.P[:, 0] / s
        self.m = self.m + k * r
        self.P = self.P - np.outer(k, self.P[0])
        self.ll -= 0.5 * (np.log(s) + r ** 2 / s)

    def features(self):
        return np.r_[self.m[0], np.sqrt(max(self.P[0, 0], 0))]


class Ctx:
    '''Group-level quantities from the training batteries' curves (prior bin charges, increment scale, mean shape).'''
    def __init__(self, train):
        L = train[0]['qv'].shape[1]
        self.edges = np.linspace(0, L - 1, NB + 1).round().astype(int)
        first = np.concatenate([np.diff(b['qv'][:10], axis=1) for b in train])
        inc = first.mean(0)
        self.prior = np.array([inc[a:z].sum() for a, z in zip(self.edges[:-1], self.edges[1:])])
        self.m_inc = float(np.abs(first).mean())
        self.shape = inc / inc.sum()


def shares(fine, edges, shape):
    '''Share of each increment in its bin (EMA fine memory where the bin is fully seen, else the mean shape).'''
    out = np.empty_like(shape)
    for a, z in zip(edges[:-1], edges[1:]):
        f = fine[a:z]
        if np.isfinite(f).all() and f.sum() > 0 and (f >= 0).all():
            out[a:z] = f / f.sum()
        else:
            m = np.clip(shape[a:z], 0, None)
            out[a:z] = m / m.sum() if m.sum() > 0 else 1.0 / (z - a)
    return out


class FastBinMemory(BinMemory):
    '''field/memory.py BinMemory with the weighted line fit in closed form (same numbers, ~10x faster than polyfit).'''
    def features(self, step):
        nb = len(self.obs)
        level, trend, slope, age = (np.full(nb, np.nan) for _ in range(4))
        for j, o in enumerate(self.obs):
            if not o:
                continue
            ks, xs = np.array(o).T
            w = 0.5 ** ((step - ks) / self.h)
            sw = w.sum()
            level[j] = (w * xs).sum() / sw
            age[j] = step - ks[-1]
            trend[j], slope[j] = level[j], 0.0
            if len(np.unique(ks)) >= 4:
                x = ks - step
                xm = (w * x).sum() / sw
                b = (w * (x - xm) * (xs - level[j])).sum() / (w * (x - xm) ** 2).sum()
                trend[j], slope[j] = level[j] - b * xm, b
        return np.r_[level, trend, slope, age]


def run_filters(dq, win, ctx, thetas, which=None):
    '''Causal filtering of one battery's partial charges; per-cycle features and log-likelihoods.'''
    which = tuple(thetas) if which is None else which
    L1 = dq.shape[1]
    fine = np.full(L1, np.nan)
    kf = {}
    if 'kstitch' in which:
        kf['kstitch'] = CurveKF(ctx.prior, thetas['kstitch'], ctx.m_inc, ctx.edges)
    if 'kstitch-nog' in which:
        kf['kstitch-nog'] = CurveKF(ctx.prior, thetas['kstitch-nog'], ctx.m_inc, ctx.edges)
    if 'kscalar' in which:
        kf['kscalar'] = ScalarKF(ctx.prior, thetas['kscalar'], ctx.m_inc)
    feats = {n: [] for n in kf}
    for k, w in enumerate(win):
        for f in kf.values():
            f.predict()
        if w is not None:
            i0, i1 = w
            sh = shares(fine, ctx.edges, ctx.shape)
            frac = fine / fine.sum() if np.isfinite(fine).all() else ctx.shape
            for n, f in kf.items():
                f.update(i0, i1, dq[k], frac if n == 'kscalar' else sh)
            e = fine[i0:i1]
            fine[i0:i1] = np.where(np.isfinite(e), 0.7 * e + 0.3 * dq[k, i0:i1], dq[k, i0:i1])
        for n, f in kf.items():
            feats[n].append(f.features())
    return {n: np.array(v) for n, v in feats.items()}, {n: f.ll for n, f in kf.items()}


def fit_theta(cells, grid, ctx, scenario, seed, name):
    '''Maximise the innovation likelihood of the unlabeled charges of up to 5 training batteries (Nelder-Mead).'''
    from scipy.optimize import minimize
    rng = np.random.default_rng(777 + seed)
    obs = [observe(b, grid, rng, scenario) for b in cells[:5]]
    free, t0 = FREE[name], THETA0[name]

    def full(x):
        t = t0.copy()
        t[free] = x
        return t

    def nll(x):
        try:
            return -sum(run_filters(dq, win, ctx, {name: full(x)}, (name,))[1][name] for dq, win in obs)
        except np.linalg.LinAlgError:
            return 1e30
    x0 = t0[free]
    simplex = x0 + np.vstack([np.zeros(len(free)), 0.7 * np.eye(len(free))])   # equal log-steps for every parameter
    res = minimize(nll, x0, method='Nelder-Mead', bounds=list(zip(LO[free], HI[free])),
                   options={'maxiter': 80, 'xatol': 0.05, 'fatol': 0.5, 'initial_simplex': np.clip(simplex, LO[free], HI[free])})
    t = full(np.clip(res.x, LO[free], HI[free]))
    at_bound = [int(i) for i in free if np.isclose(t[i], LO[i], atol=1e-3) or np.isclose(t[i], HI[i], atol=1e-3)]
    print(f'fit {name}: nit={res.nit} nfev={res.nfev} success={res.success} nll={res.fun:.1f} at_bound={at_bound}',
          flush=True)
    return t


def simulate(b, grid, rng, scenario, ctx, thetas):
    '''stitch.simulate blocks plus the kstitch / kscalar / dstitch features on the same random stream.'''
    twin = copy.deepcopy(rng)
    base = S.simulate(b, grid, twin, scenario)
    dq, win = observe(b, grid, rng, scenario)
    assert twin.bit_generator.state == rng.bit_generator.state, 'random stream differs from stitch.simulate'
    assert np.array_equal(base[3], np.array([w is not None for w in win]))
    kf, _ = run_filters(dq, win, ctx, thetas)
    mem, ds = FastBinMemory(NB, DS_K, DS_H), []
    for k, w in enumerate(win):
        if w is not None:
            cur = np.full(dq.shape[1], np.nan)
            cur[w[0]:w[1]] = dq[k, w[0]:w[1]]
            mem.update(k, np.array([cur[a:z].sum() if np.isfinite(cur[a:z]).all() else np.nan
                                    for a, z in zip(ctx.edges[:-1], ctx.edges[1:])]))
        ds.append(mem.features(k))
    return base, kf, np.array(ds)


def build(bs, grid, reps, seed, scenario, ctx, thetas):
    rng = np.random.default_rng(seed)
    keys = ('cur', 'mem', 'hist', 'obs', 'h5', 'ks', 'kn', 'kc', 'ds', 't', 'y', 'w', 'b')
    out = {k: [] for k in keys}
    for _ in range(reps):
        for i, b in enumerate(bs):
            (c, m, h, o, h5), kf, ds = simulate(b, grid, rng, scenario, ctx, thetas)
            for k, v in zip(keys[:9], (c, m, h, o, h5, kf['kstitch'], kf.get('kstitch-nog', kf['kstitch']),
                                       kf['kscalar'], ds)):
                out[k].append(v)
            out['t'].append(b['cycle']); out['y'].append(b['soh'])
            out['w'].append(np.full(len(c), 1.0 / len(c))); out['b'].append(np.full(len(c), i))
    return {k: np.concatenate(v) for k, v in out.items()}


def feature_sets(ts, ablation):
    return {'current': lambda d: np.c_[d['cur'], d['t'] / ts],
            'hist': lambda d: np.c_[d['cur'], d['hist'], d['t'] / ts],
            'hist5': lambda d: np.c_[d['cur'], d['h5'], d['t'] / ts],
            'stitch': lambda d: np.c_[d['cur'], d['mem'][:, :2 * NB + 1], d['t'] / ts],
            'stitch-ema': lambda d: np.c_[d['cur'], d['mem'][:, 2 * NB + 1:], d['mem'][:, NB:2 * NB], d['t'] / ts],
            'dstitch': lambda d: np.c_[d['cur'], d['ds'], d['t'] / ts],
            'kscalar': lambda d: np.c_[d['cur'], d['kc'], d['t'] / ts],
            'kstitch': lambda d: np.c_[d['cur'], d['ks'], d['t'] / ts],
            **({'kstitch-nog': lambda d: np.c_[d['cur'], d['kn'], d['t'] / ts]} if ablation else {})}


def linmap(xtr, ytr, xte):
    ok = np.isfinite(xtr)
    if ok.sum() <= 10:
        return np.full(len(xte), np.nan), np.nan
    a, c = np.polyfit(xtr[ok], ytr[ok], 1)
    return a * xte + c, a


def conformal(tr, te, f, seed, a):
    '''Normalised split-conformal 90% intervals from 3-fold out-of-battery predictions on the training batteries.'''
    from sklearn.ensemble import HistGradientBoostingRegressor
    oof = np.full(len(tr['y']), np.nan)
    ub = np.unique(tr['b'])
    for fold in range(min(3, len(ub))):
        hold = np.isin(tr['b'], ub[fold::3])
        m = HistGradientBoostingRegressor(max_iter=300, random_state=seed).fit(f(tr)[~hold], tr['y'][~hold],
                                                                             sample_weight=tr['w'][~hold])
        oof[hold] = m.predict(f(tr)[hold])
    sd_tr, sd_te = np.abs(a) * tr['ks'][:, NB + 1], np.abs(a) * te['ks'][:, NB + 1]
    c = np.median(sd_tr)
    score = np.abs(tr['y'] - oof) / (sd_tr + c)
    n = len(score)
    q = np.quantile(score, min(1.0, np.ceil((n + 1) * 0.9) / n), method='higher')   # approximate (CV+-style)
    return q * (sd_te + c), 1.645 * sd_te


def svd_check(out, curves, bl_root):
    '''Stage -1: share of the within-cell change of the binned curve explained by 2 components, per group.'''
    from run_stitch import GROUPS
    rows = []
    for g in GROUPS:
        try:
            train, test, grid = S.load(g, bl_root, curves)
        except Exception as e:                                       # noqa: BLE001
            print('svd skip', g, e, flush=True)
            continue
        ctx = Ctx(train)
        dev = []
        for b in train + test:
            dq = np.diff(b['qv'], axis=1)
            x = np.stack([dq[:, a:z].sum(1) for a, z in zip(ctx.edges[:-1], ctx.edges[1:])], 1)
            dev.append(x - x[:5].mean(0))
        s = np.linalg.svd(np.concatenate(dev), compute_uv=False) ** 2
        rows.append({'group': g, 'var_2': s[:2].sum() / s.sum(), 'var_1': s[0] / s.sum(), 'var_3': s[:3].sum() / s.sum(),
                     'n_cells': len(train) + len(test)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'svd.csv'), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group')
    ap.add_argument('--scenario', default='noisy', choices=list(S.SCENARIOS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--n_labeled', type=int, nargs='+', default=[2, 4, 8])
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--curves', default='data/curves')
    ap.add_argument('--bl_root', default='/kaggle/tmp/bl_curves')
    ap.add_argument('--out', default='results/kstitch')
    ap.add_argument('--svd', action='store_true')
    ap.add_argument('--ablation', action='store_true', help='also kstitch-nog (no common gain term)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.svd:
        return svd_check(args.out, args.curves, args.bl_root)
    from sklearn.ensemble import HistGradientBoostingRegressor
    train, test_b, grid = S.load(args.group, args.bl_root, args.curves)
    ctx = Ctx(train)
    names = ('kstitch', 'kscalar') + (('kstitch-nog',) if args.ablation else ())
    thetas = {n: fit_theta(train, grid, ctx, args.scenario, args.seed, n) for n in names}
    print('theta', {n: np.round(np.exp(t), 6).tolist() for n, t in thetas.items()}, flush=True)
    test = build(test_b, grid, 1, 10_000 + args.seed, args.scenario, ctx, thetas)
    rows, preds, extra, cov = [], {}, {}, {}
    ns = [n for n in args.n_labeled if n < len(train)] + [len(train)]
    lin = {'stitch-lin': lambda d: d['mem'][:, 2 * NB], 'kstitch-lin': lambda d: d['ks'][:, NB]}
    for n in ns:
        for draw in range(1 if n == len(train) else args.draws):
            rng = np.random.default_rng(1000 * n + draw)
            lab = [train[i] for i in sorted(rng.choice(len(train), n, replace=False))]
            tr = build(lab, grid, args.reps, args.seed * 100 + draw, args.scenario, ctx, thetas)
            fs = feature_sets(tr['t'].max() + 1, args.ablation)
            for name, f in fs.items():
                m = HistGradientBoostingRegressor(max_iter=300, random_state=args.seed).fit(f(tr), tr['y'],
                                                                                             sample_weight=tr['w'])
                preds[(n, draw, name)] = m.predict(f(test))
            for name, g in lin.items():
                preds[(n, draw, name)], a = linmap(g(tr), tr['y'], g(test))
                if name == 'kstitch-lin':
                    a_ks = a
            if n == len(train):
                half_c, half_r = conformal(tr, test, fs['kstitch'], args.seed, a_ks)
                err = np.abs(test['y'] - preds[(n, draw, 'kstitch')])
                extra = {'conf_half': half_c, 'raw_half': half_r}
                cov = {'cov90_conf': float(np.mean(err <= half_c)), 'cov90_raw': float(np.mean(err <= half_r)),
                       'width90_conf': float(np.mean(2 * half_c))}
            for name in list(fs) + list(lin):
                p = preds[(n, draw, name)]
                for subset, mask in [('all', np.isfinite(p)), ('observed', np.isfinite(p) & test['obs'])]:
                    err = (p - test['y'])[mask]
                    bat = test['b'][mask]
                    row = {'group': args.group, 'scenario': args.scenario, 'seed': args.seed, 'n_labeled': n,
                           'draw': draw, 'method': name, 'subset': subset, 'coverage': float(mask.mean()),
                           'RMSE': float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan,
                           'bRMSE': float(np.mean([np.sqrt(np.mean(err[bat == b] ** 2)) for b in np.unique(bat)]))
                           if len(err) else np.nan}
                    if name == 'kstitch' and n == len(train) and subset == 'all':
                        row.update(cov)
                    rows.append(row)
    tag = f'{args.group.replace(":", "-")}-{args.scenario}-seed{args.seed}'
    df = pd.DataFrame(rows)
    df['theta'] = str({k: np.exp(v).tolist() for k, v in thetas.items()})
    df.to_csv(os.path.join(args.out, tag + '.csv'), index=False)
    np.savez_compressed(os.path.join(args.out, tag + '.npz'), y=test['y'], battery=test['b'], t=test['t'],
                        obs=test['obs'], **extra, **{f'{n}|{d}|{m}': p for (n, d, m), p in preds.items()})
    s = df[(df.subset == 'all') & (df.n_labeled == len(train))]
    print(tag, ' '.join(f'{m}={v * 100:.3f}' for m, v in zip(s.method, s.bRMSE)), cov, flush=True)


if __name__ == '__main__':
    main()
