'''
Summarize PC-DVN results. The statistical unit is the test battery: for each model, a battery's RMSE is averaged
over seeds, and models are compared with paired Wilcoxon signed-rank tests over test batteries.
  python pcdvn/summary.py results/pcdvn [reference_model]
'''
import glob
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ORDER = ['XJTU-2C', 'XJTU-3C', 'XJTU-R2.5', 'XJTU-R3', 'XJTU-RW', 'XJTU-satellite', 'TJU-0', 'TJU-1', 'TJU-2',
         'HUST', 'MIT']
MODELS = ['cycle', 'ridge', 'gbm', 'abs', 'gru_abs', 'traj', 'concat', 'fixed', 'gate']


def battery_errors(root):
    '''One row per (group, model, seed, test battery, prefix): RMSE of that battery's cycles up to the prefix.'''
    rows = []
    for path in glob.glob(os.path.join(root, '*.npz')):
        group, model, seed = os.path.basename(path)[:-4].rsplit('-', 2)
        d = np.load(path)
        err2 = (d['pred'] - d['y']) ** 2
        for b in np.unique(d['battery']):
            m = d['battery'] == b
            for f in (0.2, 0.4, 1.0):
                mf = m & (d['frac'] <= f)
                rows.append({'group': group, 'model': model, 'seed': seed, 'battery': int(b), 'prefix': f,
                             'rmse': float(np.sqrt(err2[mf].mean()))})
    return pd.DataFrame(rows)


def main(root, ref):
    df = battery_errors(root)
    runs = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(root, '*.json'))])
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    models = [m for m in MODELS if m in set(df.model)]
    groups = [g for g in ORDER if g in set(df.group)]
    print('seeds per (group, model):', sorted(runs.groupby(['group', 'model']).size().unique()))

    print('\nPooled test RMSE (x1e-3), mean over seeds')
    t = runs.pivot_table(index='group', columns='model', values='RMSE').loc[groups, models] * 1000
    print(t.round(2).to_string())

    # battery-level: mean over seeds, then compare each model with the reference, paired by battery
    b = df.groupby(['group', 'model', 'battery', 'prefix']).rmse.mean().reset_index()
    for f in (1.0, 0.2):
        print(f'\nBattery-level comparison vs {ref}, prefix <= {int(f * 100)}% of life '
              '(median ratio of battery RMSE; Wilcoxon p over all test batteries; groups better/worse)')
        bf = b[b.prefix == f].pivot_table(index=['group', 'battery'], columns='model', values='rmse')
        lines = []
        for m in models:
            if m == ref:
                continue
            pair = bf[[m, ref]].dropna()
            ratio = (pair[m] / pair[ref]).median()
            p = wilcoxon(pair[m], pair[ref]).pvalue
            g = pair.groupby(level=0).mean()
            lines.append({'model': m, 'median ratio': round(ratio, 3), 'p': round(p, 4), 'n batteries': len(pair),
                          'groups better': int((g[m] < g[ref]).sum()), 'groups worse': int((g[m] > g[ref]).sum())})
        print(pd.DataFrame(lines).to_string(index=False))

    if 'gate' in set(runs.model):
        cols = [c for c in runs.columns if c.startswith('alpha@')]
        print('\nGate: mean alpha (weight of the absolute branch) by fraction of life')
        print(runs[runs.model == 'gate'].groupby('group')[cols].mean().loc[[g for g in groups]].round(3).to_string())


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results/pcdvn', sys.argv[2] if len(sys.argv) > 2 else 'abs')
