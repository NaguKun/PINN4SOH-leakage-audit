'''
Independent recomputation of the PI10 headline numbers from the saved merged predictions (results/pi10/pred_<ds>.csv),
numpy / pandas only (no shrink / kshift_eval / pi10 import). Per-sample squared error -> per-cell RMSE x100 -> per-condition
mean -> geometric mean of per-condition ratios vs the best baseline; 95 % CI by 10,000-resample condition bootstrap (seed 0);
pooled RMSE; score per arm; the winner rule. Compares with results/pi10/ratios_<ds>.csv and verdict.json.

  python pcdvn/pi10_check.py --dir results/pi10
'''
import argparse
import json
import os
import numpy as np
import pandas as pd

BASE = ['current', 'hist', 'stitch', 'stitch-ir', 'kscalar']
ARMS = ['W1', 'C1', 'N1', 'D0', 'pi4-dlc', 'lodo-W1', 'lodo-C1', 'lodo-N1', 'lodo-D0', 'pool-lodo']
CAND = ['W1', 'C1', 'N1']
FIXED = {'ID': 'hist', 'LTO': 'stitch-ir', 'LRO': 'stitch-ir'}
UNSEEN = {'kit': ('LTO', 'LRO'), 'evtol': ('LCO',), 'far': ('LCO',)}

ap = argparse.ArgumentParser()
ap.add_argument('--dir', default='results/pi10')
ap.add_argument('--boot', type=int, default=10000)
a = ap.parse_args()
worst = 0.0
tabs = {}
for ds in ('kit', 'evtol', 'far'):
    d = pd.read_csv(os.path.join(a.dir, f'pred_{ds}.csv'))
    ref = pd.read_csv(os.path.join(a.dir, f'ratios_{ds}.csv'))
    ref = ref[ref.stratum == 'all'].set_index(['arm', 'split'])
    arms = [m for m in ARMS if m in d]
    rows = []
    for m in BASE + arms:
        e = d.assign(se=(d[m] - d.y) ** 2).groupby(['split', 'cell', 'cond_id']).se.mean().reset_index()
        e['rmse'] = np.sqrt(e.se) * 100
        e['m'] = m
        rows.append(e[['split', 'cell', 'cond_id', 'm', 'rmse']])
    e = pd.concat(rows)
    c = e.groupby(['split', 'cond_id', 'm']).rmse.mean().unstack('m')
    out = {}
    for s in sorted(d.split.unique()):
        t = c.loc[s]
        best = FIXED[s] if ds == 'kit' else min(BASE, key=lambda b: np.exp(np.log(t[b][t[b] > 0]).mean()))
        pooled = {m: float(np.sqrt(np.mean((d[d.split == s][m] - d[d.split == s].y) ** 2)) * 100) for m in BASE + arms}
        for m in arms:
            r = np.log((t[m] / t[best]).values)
            idx = np.random.default_rng(0).integers(0, len(r), (a.boot, len(r)))
            bs = np.exp(r[idx].mean(1))
            out[(m, s)] = (float(np.exp(r.mean())), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)),
                           pooled[m] / pooled[best], best)
            rr = ref.loc[(m, s)]
            worst = max(worst, abs(out[(m, s)][0] - rr.ratio), abs(out[(m, s)][3] - rr.pooled_ratio),
                        abs(out[(m, s)][1] - rr.lo), abs(out[(m, s)][2] - rr.hi))
    print(f'== {ds}')
    for (m, s), v in out.items():
        print(f'  {m:10s} {s:4s} ratio {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}] pooled/best {v[3]:.3f} (best {v[4]})')
    tabs[ds] = out
score = {}
for m in CAND + ['D0', 'pi4-dlc']:
    u = {ds: float(np.exp(np.mean([np.log(tabs[ds][(m, s)][0]) for s in UNSEEN[ds]]))) for ds in tabs}
    i = {ds: tabs[ds][(m, 'ID')][0] for ds in tabs}
    score[m] = (float(np.exp(np.mean(np.log(list(u.values()))))), all(v <= 1.05 for v in i.values()))
print('score / eligible:', {m: (round(v[0], 3), v[1]) for m, v in score.items()})
cand = [m for m in CAND if score[m][1]] or CAND
win = min(cand, key=lambda m: score[m][0])
print('winner (recomputed):', win)
V = json.load(open(os.path.join(a.dir, 'verdict.json')))
print('winner in verdict.json:', V['winner'], '| score diff max |.|:',
      max(abs(score[m][0] - V['scores'][m]['score']) for m in score))
print(f'max |difference| to pi10_eval ratios / CI / pooled ratio: {worst:.2e}')
