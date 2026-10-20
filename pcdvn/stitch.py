'''
SOH from field-like PARTIAL charges with a stitched charge-curve memory.

Each cycle of a battery exposes only one partial CC charge (a voltage window of its Q(V) curve; scenarios below). Because
the curve changes slowly with ageing, the charge increments dQ per voltage bin seen in past partial charges are kept
bin by bin ("stitched" memory: the latest observation of every bin, and its age in cycles), which approximates the full
curve once the bins have been visited. A full-grid charge is a near-label (charged capacity ~ discharge capacity), so
the memory carries most of the SOH information that a single window lacks. Strictly causal: cycle k uses cycles <= k.

Estimators (gradient boosting handles bins not seen yet as missing values; same model and features otherwise):
  current   binned dQ of the current window (16 voltage bins, missing outside), window ends, window charge, t
  hist      current + mean of the current-window features over the battery's previous 10 cycles (history control)
  hist5     current + the raw features of the previous 5 observed windows with their ages (lets the model learn the
            alignment itself; a stronger history control)
  stitch    current + stitched memory (16 binned dQ, bin ages, total stitched charge when all bins are seen)
  stitch-ema  stitch with each grid increment kept as an exponential moving average of its observations (weight 0.3
            on the newest) instead of the latest one, which averages out sensor noise
  stitch-lin  linear map of the total stitched charge to SOH (no learning beyond two coefficients)
Scenarios (each cycle):
  random    window start uniform on the grid, width uniform 0.1-0.3 V
  narrow    width uniform 0.05-0.15 V
  topup     the charge always ends at the top of the grid and starts at a uniform voltage (charging to full)
  sparse    random, but a partial charge is observed in only 30% of the cycles (no data in the others)
  noisy     random, with sensor errors: a per-charge gain error on the charge (sd 1%) and additive noise on each
            grid increment (sd 2% of the mean increment)
Groups: the leak-free splits of harness.py (XJTU 2C/3C/R2.5, TJU 0/1, HUST, MIT) and the BatteryLife datasets
(bl:<DATASET>, every fifth cell sorted by name held out). Training batteries are simulated `reps` times.

  python pcdvn/stitch.py --group XJTU:2C --scenario random --seed 0 --out results/stitch
  python pcdvn/stitch.py --group bl:CALCE --bl_root /kaggle/tmp/bl_curves --scenario random --seed 0
'''
import argparse
import glob
import json
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

NB = 16
SCENARIOS = {'random': (0.1, 0.3, False, 1.0), 'narrow': (0.05, 0.15, False, 1.0), 'topup': (None, None, True, 1.0),
             'sparse': (0.1, 0.3, False, 0.3), 'noisy': (0.1, 0.3, False, 1.0)}
K_HIST = 5


def label_filter(soh):
    med = pd.Series(soh).rolling(11, center=True, min_periods=1).median().values
    return (soh > 0.5) & (soh < 1.1) & (np.abs(soh - med) < 0.03)


def load_bl(root, ds):
    files = sorted(glob.glob(os.path.join(root, ds, '*.npz')))
    cells, grid = [], None
    for f in files:
        d = np.load(f)
        soh = d['soh'].astype(np.float64)
        ok = label_filter(soh)
        if ok.sum() < 20:
            continue
        cells.append({'qv': d['qv'][ok].astype(np.float64), 'soh': soh[ok], 'cycle': np.arange(ok.sum(), dtype=float)})
        grid = d['v_grid'].astype(np.float64)
    test = [c for i, c in enumerate(cells) if i % 5 == 4]
    train = [c for i, c in enumerate(cells) if i % 5 != 4]
    return train, test, grid


def load(group, bl_root, curves):
    if group.startswith('bl:'):
        return load_bl(bl_root, group[3:])
    from fewshot import load_group
    t, g = group.split(':') if ':' in group else (group, None)
    return load_group(t, g, curves)


def simulate(b, grid, rng, scenario):
    '''Per-cycle feature blocks of one battery: current window, stitched memory, history; and the observed mask.'''
    wmin, wmax, topup, p_obs = SCENARIOS[scenario]
    qv = b['qv']
    L, step = qv.shape[1], grid[1] - grid[0]
    dq = np.diff(qv, axis=1)
    if scenario == 'noisy':
        dq = dq * (1 + 0.01 * rng.standard_normal((len(dq), 1))) + 0.02 * np.abs(dq).mean() * rng.standard_normal(dq.shape)
    edges = np.linspace(0, L - 1, NB + 1).round().astype(int)
    last, seen, ema = np.full(L - 1, np.nan), np.full(L - 1, np.nan), np.full(L - 1, np.nan)
    cur_f, mem_f, obs, past = [], [], [], []
    width = NB + 3
    for k in range(len(qv)):
        cur = np.full(L - 1, np.nan)
        lo = hi = np.nan
        if rng.random() < p_obs:
            if topup:
                i0 = rng.integers(0, L - 1 - 4)
                i1 = L - 1
            else:
                nw = min(L - 1, max(2, int(round(rng.uniform(wmin, wmax) / step))))
                i0 = rng.integers(0, L - nw)
                i1 = i0 + nw
            cur[i0:i1] = dq[k, i0:i1]
            last[i0:i1] = dq[k, i0:i1]
            seen[i0:i1] = k
            e = ema[i0:i1]
            ema[i0:i1] = np.where(np.isfinite(e), 0.7 * e + 0.3 * dq[k, i0:i1], dq[k, i0:i1])
            lo, hi = grid[i0], grid[i1]
            obs.append(True)
        else:
            obs.append(False)
        cb = [cur[a:z].sum() if np.isfinite(cur[a:z]).all() else np.nan for a, z in zip(edges[:-1], edges[1:])]
        mb = [last[a:z].sum() if np.isfinite(last[a:z]).all() else np.nan for a, z in zip(edges[:-1], edges[1:])]
        ag = [k - np.min(seen[a:z]) if np.isfinite(seen[a:z]).all() else np.nan for a, z in zip(edges[:-1], edges[1:])]
        tot = last.sum() if np.isfinite(last).all() else np.nan
        eb = [ema[a:z].sum() if np.isfinite(ema[a:z]).all() else np.nan for a, z in zip(edges[:-1], edges[1:])]
        etot = ema.sum() if np.isfinite(ema).all() else np.nan
        cf = np.r_[cb, lo, hi, np.nansum(cur) if np.isfinite(cur).any() else np.nan]
        h5 = []
        for j, kk in reversed(past[-K_HIST:]):
            h5.append(np.r_[j, k - kk])
        h5 = np.concatenate(h5) if h5 else np.zeros(0)
        h5 = np.r_[h5, np.full(K_HIST * (width + 1) - len(h5), np.nan)]
        if obs[-1]:
            past.append((cf, k))
        cur_f.append(np.r_[cf, h5])
        mem_f.append(np.r_[mb, ag, tot, eb, etot])
    cur_f, mem_f = np.array(cur_f), np.array(mem_f)
    h5 = cur_f[:, width:]
    cur_f = cur_f[:, :width]
    hist = pd.DataFrame(cur_f).shift(1).rolling(10, min_periods=1).mean().values     # previous 10 cycles only
    return cur_f, mem_f, hist, np.array(obs), h5


def build(bs, grid, reps, seed, scenario):
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ('cur', 'mem', 'hist', 'obs', 'h5', 't', 'y', 'w', 'b')}
    for _ in range(reps):
        for i, b in enumerate(bs):
            c, m, h, o, h5 = simulate(b, grid, rng, scenario)
            for k, v in zip(('cur', 'mem', 'hist', 'obs', 'h5'), (c, m, h, o, h5)):
                out[k].append(v)
            out['t'].append(b['cycle']); out['y'].append(b['soh'])
            out['w'].append(np.full(len(c), 1.0 / len(c))); out['b'].append(np.full(len(c), i))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', required=True)
    ap.add_argument('--scenario', default='random', choices=list(SCENARIOS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--n_labeled', type=int, nargs='+', default=[2, 4, 8])
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--curves', default='data/curves')
    ap.add_argument('--bl_root', default='/kaggle/tmp/bl_curves')
    ap.add_argument('--out', default='results/stitch')
    args = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingRegressor
    train, test_b, grid = load(args.group, args.bl_root, args.curves)
    test = build(test_b, grid, 1, 10_000 + args.seed, args.scenario)
    os.makedirs(args.out, exist_ok=True)
    rows, preds = [], {}
    ns = [n for n in args.n_labeled if n < len(train)] + [len(train)]
    for n in ns:
        for draw in range(1 if n == len(train) else args.draws):
            rng = np.random.default_rng(1000 * n + draw)
            lab = [train[i] for i in sorted(rng.choice(len(train), n, replace=False))]
            tr = build(lab, grid, args.reps, args.seed * 100 + draw, args.scenario)
            ts = tr['t'].max() + 1
            feats = {'current': lambda d: np.c_[d['cur'], d['t'] / ts],
                     'hist': lambda d: np.c_[d['cur'], d['hist'], d['t'] / ts],
                     'hist5': lambda d: np.c_[d['cur'], d['h5'], d['t'] / ts],
                     'stitch': lambda d: np.c_[d['cur'], d['mem'][:, :2 * NB + 1], d['t'] / ts],
                     'stitch-ema': lambda d: np.c_[d['cur'], d['mem'][:, 2 * NB + 1:], d['mem'][:, NB:2 * NB],
                                                   d['t'] / ts]}
            for name, f in feats.items():
                m = HistGradientBoostingRegressor(max_iter=300, random_state=args.seed).fit(f(tr), tr['y'],
                                                                                             sample_weight=tr['w'])
                preds[(n, draw, name)] = m.predict(f(test))
            tot, tot_t = tr['mem'][:, 2 * NB], test['mem'][:, 2 * NB]
            ok = np.isfinite(tot)
            p = np.full(len(tot_t), np.nan)
            if ok.sum() > 10:
                a, c = np.polyfit(tot[ok], tr['y'][ok], 1)
                p = a * tot_t + c
            preds[(n, draw, 'stitch-lin')] = p
            for name in ('current', 'hist', 'hist5', 'stitch', 'stitch-ema', 'stitch-lin'):
                p = preds[(n, draw, name)]
                for subset, mask in [('all', np.isfinite(p)), ('observed', np.isfinite(p) & test['obs'])]:
                    err = (p - test['y'])[mask]
                    bat = test['b'][mask]
                    rows.append({'group': args.group, 'scenario': args.scenario, 'seed': args.seed, 'n_labeled': n,
                                 'draw': draw, 'method': name, 'subset': subset, 'coverage': float(mask.mean()),
                                 'RMSE': float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan,
                                 'bRMSE': float(np.mean([np.sqrt(np.mean(err[bat == b] ** 2)) for b in np.unique(bat)]))
                                 if len(err) else np.nan})
    tag = f'{args.group.replace(":", "-")}-{args.scenario}-seed{args.seed}'
    pd.DataFrame(rows).to_csv(os.path.join(args.out, tag + '.csv'), index=False)
    np.savez_compressed(os.path.join(args.out, tag + '.npz'), y=test['y'], battery=test['b'], t=test['t'],
                        obs=test['obs'], **{f'{n}|{d}|{m}': p for (n, d, m), p in preds.items()})
    s = pd.DataFrame(rows)
    s = s[(s.subset == 'all') & (s.n_labeled == len(train))]
    print(tag, ' '.join(f'{m}={v * 100:.2f}' for m, v in zip(s.method, s.RMSE)), flush=True)


if __name__ == '__main__':
    main()
