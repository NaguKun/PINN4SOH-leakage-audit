'''
Fusing sporadic full-charge capacity checks with every-cycle partial-charge estimates in a degradation state-space model.

A battery management system sees a partial charge in almost every cycle but a full charge (from empty) only now and then.
A full charge nearly measures the capacity (charged ~ discharged capacity); a partial charge gives a noisier estimate.
Per test battery, cycle by cycle and causally (only current and past observations):
  partial estimate  y_k = s_k + b_k + v,   v ~ N(0, R_p)     window-specific gradient boosting on the in-window Q(V)
  full-charge check z_k = s_k + u,         u ~ N(0, R_f)     every N cycles; charged capacity mapped to SOH
  state             s_{k+1} = s_k + r_k,   r_{k+1} = min(r_k + w_r, 0) (fade only),   b_{k+1} = b_k + w_b
s is the SOH, r the fade per cycle, b the battery-specific bias of the partial estimator, which the checks make
observable. R_p, R_f come from validation batteries; the process noises are chosen on validation batteries.

Estimators compared (all causal):
  partial      the partial estimate itself
  kf-partial   the filter with partial estimates only (no checks; no bias state)
  locf         last full-charge check carried forward
  locf-trend   last check plus the fade rate between the last two checks
  kf-nobias    filter with checks and partial estimates, without the bias state
  kf           full filter (checks + partial estimates + bias state)
  shrink       partial estimates minus a per-battery bias, estimated causally as the shrunken mean of
               (partial - check) over the checks seen so far (shrinkage lambda chosen on validation batteries),
               then smoothed by the partial-only filter
  select       the estimator among {kf-partial, locf-trend, kf-nobias, kf, shrink} with the lowest validation RMSE
               for this window and check period (chosen on validation batteries only)

  python pcdvn/fusion.py --data TJU --batch 0 --out results/fusion
'''
import argparse
import itertools
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from harness import battery_split, read_curves, curve_file
from partial import eval_windows, window_features

PERIODS = [10, 25, 50, 100]
WINDOWS = ['0.1V-mid', '0.2V-mid', '0.2V-low', '0.1V-high']
SCALES = [0.25, 1.0, 4.0]          # multipliers of the validation-estimated measurement variances (tuned)


def load(data, batch, curves_root):
    train, test, _ = battery_split(data, batch)
    val = [p for i, p in enumerate(train) if i % 5 == 4]
    fit = [p for p in train if p not in val]
    out = {}
    for name, paths in [('fit', fit), ('val', val), ('test', test)]:
        out[name] = []
        for p in paths:
            _, cyc, soh, qv, qc = read_curves(p, curves_root, window=None, scalars=False)
            out[name].append({'qv': qv, 'soh': soh, 'cycle': cyc, 'qc': qc})
    grid = np.load(curve_file(test[0], curves_root))['v_grid'].astype(np.float64)
    return out, grid


def partial_model(fit, i0, i1, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    t_scale = max(b['cycle'].max() for b in fit)

    def feats(b):
        qf, dq = window_features(b['qv'], i0, i1)
        return np.concatenate([qf, dq, b['cycle'][:, None] / t_scale], 1)
    X = np.concatenate([feats(b) for b in fit])
    y = np.concatenate([b['soh'] for b in fit])
    w = np.concatenate([np.full(len(b['soh']), 1.0 / len(b['soh'])) for b in fit])
    m = HistGradientBoostingRegressor(max_iter=300, random_state=seed).fit(X, y, sample_weight=w)
    return lambda b: m.predict(feats(b))


def check_model(fit):
    '''Linear map from the charged capacity of a full charge to SOH, fitted on training batteries.'''
    qc = np.concatenate([b['qc'] for b in fit])
    y = np.concatenate([b['soh'] for b in fit])
    a, c = np.polyfit(qc, y, 1)
    return lambda q: a * q + c


def kalman(y_p, z, check_idx, R_p, R_f, q_r, q_b, use_partial=True, use_checks=True, use_bias=True, s0=None):
    '''Causal filter over one battery; returns the filtered SOH and its standard deviation at every cycle.'''
    n = len(y_p)
    nx = 3 if use_bias else 2
    F = np.eye(nx)
    F[0, 1] = 1.0
    Q = np.diag([1e-8, q_r] + ([q_b] if use_bias else []))
    x = np.zeros(nx)
    x[0] = s0 if s0 is not None else (z[0] if use_checks and 0 in check_idx else y_p[0])
    P = np.diag([1e-2, 1e-6] + ([1e-3] if use_bias else []))
    checks = set(check_idx)
    s_hat, s_sd = np.empty(n), np.empty(n)
    for k in range(n):
        if k > 0:
            x = F @ x
            x[1] = min(x[1], 0.0)                      # capacity fades: the fade rate cannot be positive
            P = F @ P @ F.T + Q
        obs = []
        if use_checks and k in checks:
            obs.append((np.eye(nx)[0], z[k], R_f))
        if use_partial:
            h = np.eye(nx)[0].copy()
            if use_bias:
                h[2] = 1.0
            obs.append((h, y_p[k], R_p))
        for h, val, R in obs:                          # sequential scalar updates
            S = h @ P @ h + R
            K = P @ h / S
            x = x + K * (val - h @ x)
            P = P - np.outer(K, h @ P)
        s_hat[k], s_sd[k] = x[0], np.sqrt(max(P[0, 0], 0.0))
    return s_hat, s_sd


def shrink_bias(y_p, z, check_idx, lam):
    '''Causal per-battery bias of the partial estimator: sum(y_p - z) over past checks / (count + lam).'''
    n = len(y_p)
    b = np.zeros(n)
    total, count = 0.0, 0
    checks = set(check_idx)
    for k in range(n):
        if k in checks:
            total += y_p[k] - z[k]
            count += 1
        b[k] = total / (count + lam)
    return y_p - b


def locf(z, check_idx, n, trend=False):
    out = np.full(n, np.nan)
    idx = sorted(check_idx)
    for j, k in enumerate(idx):
        end = idx[j + 1] if j + 1 < len(idx) else n
        rate = (z[k] - z[idx[j - 1]]) / (k - idx[j - 1]) if (trend and j > 0) else 0.0
        out[k:end] = z[k] + min(rate, 0.0) * np.arange(end - k)
    return out


def battery_rmse(pred, y, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    return float(np.sqrt(np.mean((pred[m] - y[m]) ** 2)))


def main():
    ap = argparse.ArgumentParser('check + partial fusion')
    ap.add_argument('--data', required=True, choices=['XJTU', 'TJU', 'HUST', 'MIT'])
    ap.add_argument('--batch', default=None)
    ap.add_argument('--curves', default='data/curves')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results/fusion')
    ap.add_argument('--windows', nargs='+', default=WINDOWS)
    ap.add_argument('--periods', nargs='+', type=int, default=PERIODS)
    args = ap.parse_args()
    data, grid = load(args.data, args.batch, args.curves)
    group = f'{args.data}-{args.batch}' if args.batch is not None else args.data
    wins = {w[0]: w for w in eval_windows(grid)}
    to_soh = check_model(data['fit'])
    # full-charge check noise from validation batteries
    R_f = float(np.mean(np.concatenate([(to_soh(b['qc']) - b['soh']) ** 2 for b in data['val']])))
    results, rows = {}, []
    for wname in args.windows:
        if wname not in wins:
            continue
        _, i0, i1 = wins[wname]
        f = partial_model(data['fit'], i0, i1, args.seed)
        for name in ('val', 'test'):
            for b in data[name]:
                b['y_p'] = f(b)
                b['z'] = to_soh(b['qc'])
        R_p = float(np.mean(np.concatenate([(b['y_p'] - b['soh']) ** 2 for b in data['val']])))
        for N in args.periods:
            # process noises chosen on validation batteries (grid), separately with and without the bias state
            best = {}
            for use_bias in (False, True):
                scores = {}
                for q_r, q_b, sp, sf in itertools.product([1e-10, 1e-9, 1e-8, 1e-7],
                                                         [1e-8, 1e-7, 1e-6, 1e-5] if use_bias else [0.0], SCALES, SCALES):
                    errs = []
                    for b in data['val']:
                        idx = list(range(0, len(b['soh']), N))
                        s, _ = kalman(b['y_p'], b['z'], idx, sp * R_p, sf * R_f, q_r, q_b, use_bias=use_bias)
                        errs.append(battery_rmse(s, b['soh']))
                    scores[(q_r, q_b, sp, sf)] = np.mean(errs)
                best[use_bias] = min(scores, key=scores.get)
            q_r_np = min({q: 0 for q in [1e-10, 1e-9, 1e-8, 1e-7]}, key=lambda q: np.mean([battery_rmse(
                kalman(b['y_p'], b['z'], [], R_p, R_f, q, 0.0, use_checks=False, use_bias=False)[0], b['soh'])
                for b in data['val']]))
            def shrink_est(b, lam, idx):
                return kalman(shrink_bias(b['y_p'], b['z'], idx, lam), b['z'], [], R_p, R_f, q_r_np, 0.0,
                              use_checks=False, use_bias=False)[0]
            lam_best = min([0.0, 0.5, 1.0, 2.0, 5.0], key=lambda lam: np.mean([battery_rmse(
                shrink_est(b, lam, list(range(0, len(b['soh']), N))), b['soh']) for b in data['val']]))
            def all_preds(b):
                n = len(b['soh'])
                idx = list(range(0, n, N))
                out = {
                    'partial': b['y_p'],
                    'kf-partial': kalman(b['y_p'], b['z'], [], R_p, R_f, q_r_np, 0.0, use_checks=False, use_bias=False)[0],
                    'locf': locf(b['z'], idx, n),
                    'locf-trend': locf(b['z'], idx, n, trend=True),
                    'kf-nobias': kalman(b['y_p'], b['z'], idx, best[False][2] * R_p, best[False][3] * R_f,
                                        *best[False][:2], use_bias=False)[0],
                    'kf': kalman(b['y_p'], b['z'], idx, best[True][2] * R_p, best[True][3] * R_f, *best[True][:2],
                                 use_bias=True)[0],
                    'shrink': shrink_est(b, lam_best, idx)}
                return out, idx
            candidates = ['kf-partial', 'locf-trend', 'kf-nobias', 'kf', 'shrink']
            val_scores = {c: [] for c in candidates}
            for b in data['val']:
                vp, _ = all_preds(b)
                for c in candidates:
                    val_scores[c].append(battery_rmse(vp[c], b['soh']))
            chosen = min(candidates, key=lambda c: np.mean(val_scores[c]))
            for bi, b in enumerate(data['test']):
                n, y = len(b['soh']), b['soh']
                idx = list(range(0, n, N))
                preds = {
                    'partial': b['y_p'],
                    'kf-partial': kalman(b['y_p'], b['z'], [], R_p, R_f, q_r_np, 0.0, use_checks=False, use_bias=False)[0],
                    'locf': locf(b['z'], idx, n),
                    'locf-trend': locf(b['z'], idx, n, trend=True),
                    'kf-nobias': kalman(b['y_p'], b['z'], idx, best[False][2] * R_p, best[False][3] * R_f,
                                        *best[False][:2], use_bias=False)[0],
                }
                s, sd = kalman(b['y_p'], b['z'], idx, best[True][2] * R_p, best[True][3] * R_f, *best[True][:2],
                               use_bias=True)
                preds['kf'] = s
                preds['shrink'] = shrink_est(b, lam_best, idx)
                preds['select'] = preds[chosen]
                not_check = np.ones(n, bool)
                not_check[idx] = False
                for est, p in preds.items():
                    rows.append({'group': group, 'window': wname, 'period': N, 'battery': bi, 'estimator': est,
                                 'RMSE': battery_rmse(p, y), 'RMSE_between_checks': battery_rmse(p, y, not_check),
                                 'RMSE_first20': battery_rmse(p, y, np.arange(n) < max(1, int(0.2 * n))),
                                 'chosen': chosen if est == 'select' else ''})
                inside = np.abs(y - s) <= 1.645 * np.sqrt(sd ** 2 + 0)
                rows[-1]['kf_cov90_raw'] = float(inside.mean())
                results[f'{wname}|{N}|{bi}'] = {'y': y, 'kf': s, 'kf_sd': sd, 'partial': b['y_p']}
    os.makedirs(args.out, exist_ok=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, f'{group}-seed{args.seed}.csv'), index=False)
    np.savez_compressed(os.path.join(args.out, f'{group}-seed{args.seed}.npz'),
                        **{f'{k}|{kk}': v for k, d in results.items() for kk, v in d.items()})
    summ = df.groupby(['window', 'period', 'estimator']).RMSE.median().unstack() * 1000
    print(group, '\n', summ.round(2).to_string())


if __name__ == '__main__':
    main()
