'''
Why stitching works, and when: a staleness model of the stitched charge, checked against the simulations of
pcdvn/stitch.py (same test batteries, windows and seeds).

The stitched full-grid charge S~_k sums the most recent observation of every voltage increment. An increment last seen
a_j cycles ago carries the battery's state of a_j cycles ago, so with a local fade rate f (charge per cycle) and bin
charge shares w_j, the stitched charge is biased by about
    delta_k = S~_k - S_k  ~=  f_k * A_k,          A_k = sum_j w_j a_{k,j}   (charge-weighted memory age),
plus measurement noise. For random windows of width w on a grid of width W, observed in a fraction p_obs of cycles,
an increment is covered with probability p ~= p_obs * E[w] / W per cycle (edges are covered less often), so the
memory age is roughly geometric with mean (1 - p) / p. The staleness error relative to the spread of SOH over life
should then predict how much stitching gains over a single window.

Per group, scenario and seed this writes: simulated and analytic mean age, local fade rate, mean stitched-charge bias
and its prediction f*A, RMS bias, the life-time range of the full-grid charge and coverage.
  python pcdvn/stitch_theory.py --out results/stitch_theory --bl_root /kaggle/tmp/bl_curves
'''
import argparse
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import stitch as st

SCEN = ['random', 'narrow', 'topup', 'sparse', 'noisy']
GROUPS = ['XJTU:2C', 'XJTU:3C', 'XJTU:R2.5', 'TJU:0', 'TJU:1', 'HUST', 'MIT'] + \
         [f'bl:{d}' for d in ['CALCE', 'HNEI', 'ISU_ILCC', 'MICH', 'MICH_EXP', 'SDU', 'Stanford', 'Stanford_2', 'UL_PUR']]


def local_slope(y, half=25):
    '''Fade rate per cycle: minus the least-squares slope of y over a centred window of 2*half+1 cycles.'''
    n = len(y)
    out = np.full(n, np.nan)
    for k in range(n):
        a, b = max(0, k - half), min(n, k + half + 1)
        if b - a >= 10:
            x = np.arange(a, b)
            out[k] = -np.polyfit(x, y[a:b], 1)[0]
    return out


def analytic_age(scenario, grid):
    wmin, wmax, topup, p_obs = st.SCENARIOS[scenario]
    W = grid[-1] - grid[0]
    if topup:
        # windows end at the top and start uniformly: a bin at relative position u (0 bottom) is covered with prob u
        u = np.linspace(0.02, 1, 50)
        return float(np.mean((1 - u) / u))
    p = min(1.0, p_obs * 0.5 * (wmin + wmax) / W)
    return (1 - p) / p


def job(args):
    group, scenario, seed, bl_root, curves = args
    try:
        train, test_b, grid = st.load(group, bl_root, curves)
    except Exception as e:                                        # noqa: BLE001
        return [{'group': group, 'scenario': scenario, 'seed': seed, 'error': repr(e)[:200]}]
    d = st.build(test_b, grid, 1, 10_000 + seed, scenario)        # the exact test simulation of stitch.py
    true = np.concatenate([b['qv'][:, -1] - b['qv'][:, 0] for b in test_b])
    fade = np.concatenate([local_slope(b['qv'][:, -1] - b['qv'][:, 0]) for b in test_b])
    mb, ag, tot = d['mem'][:, :st.NB], d['mem'][:, st.NB:2 * st.NB], d['mem'][:, 2 * st.NB]
    w = mb / np.nansum(mb, axis=1, keepdims=True)
    A = np.nansum(w * ag, axis=1)
    ok = np.isfinite(tot) & np.isfinite(fade)
    delta = tot - true
    rows = []
    for b in np.unique(d['b']):
        m = ok & (d['b'] == b)
        if m.sum() < 10:
            continue
        rows.append({'group': group, 'scenario': scenario, 'seed': seed, 'battery': int(b),
                     'coverage': float(np.isfinite(tot[d['b'] == b]).mean()),
                     'age_sim': float(np.nanmean(ag[m])), 'age_weighted': float(np.mean(A[m])),
                     'age_analytic': analytic_age(scenario, grid), 'fade_per_cycle': float(np.mean(fade[m])),
                     'bias': float(np.mean(delta[m])), 'bias_pred': float(np.mean(fade[m] * A[m])),
                     'rms_delta': float(np.sqrt(np.mean(delta[m] ** 2))), 'range_true': float(np.ptp(true[d['b'] == b]))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/stitch_theory')
    ap.add_argument('--bl_root', default='/kaggle/tmp/bl_curves')
    ap.add_argument('--curves', default='data/curves')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(g, s, k, a.bl_root, a.curves) for g, s, k in itertools.product(GROUPS, SCEN, range(a.seeds))]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(job, jobs) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, 'theory.csv'), index=False)
    if 'error' in df:
        print('errors:', df[df.error.notna()][['group', 'scenario', 'error']].drop_duplicates().to_string())
        df = df[df.error.isna()]
    g = df.groupby(['scenario']).agg(age_sim=('age_sim', 'median'), age_analytic=('age_analytic', 'median'),
                                     bias=('bias', 'median'), bias_pred=('bias_pred', 'median'),
                                     rel_err=('rms_delta', 'median'))
    print(g.round(4).to_string())
    from scipy.stats import spearmanr
    print('battery-level Spearman(bias, f*A):', spearmanr(df.bias, df.bias_pred))


if __name__ == '__main__':
    main()
