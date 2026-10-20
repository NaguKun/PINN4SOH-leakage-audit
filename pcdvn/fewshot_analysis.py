'''
Summarise pcdvn/fewshot.py results: RMSE (mean over evaluation windows, then over draws) per group x labeled
batteries x method, the share of (group, N, draw, window) cases each method wins, and paired battery-level
comparisons of a method against gradient boosting (Wilcoxon over test batteries x windows x draws).
  python pcdvn/fewshot_analysis.py results/fewshot [results/fewshot_small ...]
'''
import glob
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def rows(root):
    out = []
    for f in sorted(glob.glob(os.path.join(root, 'eval', '*.json'))):
        r = json.load(open(f))
        for k, v in r.items():
            if '|RMSE[' in k or '|bRMSE[' in k:
                m, rest = k.split('|')
                metric, w = rest.split('[')
                out.append({'run': os.path.basename(root.rstrip('/')), 'group': r['group'], 'n': r['n_labeled'],
                            'draw': r['draw'], 'method': m, 'metric': metric, 'window': w[:-1], 'value': v})
    return pd.DataFrame(out)


def battery_errors(root, a, b):
    '''Per test battery, window and draw: RMSE of method a and of method b.'''
    out = []
    for f in sorted(glob.glob(os.path.join(root, 'eval', '*.npz'))):
        d = np.load(f)
        r = json.load(open(f[:-4] + '.json'))
        for w in r['windows']:
            if f'{a}|{w}' not in d or f'{b}|{w}' not in d:
                continue
            for bat in np.unique(d['battery']):
                s = d['battery'] == bat
                out.append({'group': r['group'], 'n': r['n_labeled'], 'draw': r['draw'], 'window': w,
                            'a': np.sqrt(np.mean((d[f'{a}|{w}'][s] - d['y'][s]) ** 2)),
                            'b': np.sqrt(np.mean((d[f'{b}|{w}'][s] - d['y'][s]) ** 2))})
    return pd.DataFrame(out)


def main():
    pd.set_option('display.width', 250)
    for root in sys.argv[1:]:
        df = rows(root)
        if df.empty:
            print(root, 'no results')
            continue
        r = df[df.metric == 'RMSE']
        tab = r.groupby(['group', 'n', 'method']).value.mean().unstack('method') * 100
        print(f'\n=== {root}: RMSE x100, mean over windows and draws')
        print(tab.round(2).to_string())
        n_rel = r.assign(nl=np.where(r.n >= r.groupby('group').n.transform('max'), 'all', r.n.astype(str)))
        print('\nmean over groups (RMSE x100):')
        print((n_rel.groupby(['nl', 'method']).value.mean().unstack('method') * 100).round(2).to_string())
        best = r.loc[r.groupby(['group', 'n', 'draw', 'window']).value.idxmin()]
        print('\nwin share:', (best.method.value_counts(normalize=True) * 100).round(1).to_dict())
        for a in ['ccp-gb', 'ccp-ft', 'ccp-probe', 'ccp-lin', 'tssl']:
            if a not in r.method.unique():
                continue
            print(f'\n{a} vs gbmw (battery-level; ratio of mean RMSE, Wilcoxon p, share of batteries where {a} better):')
            be = battery_errors(root, a, 'gbmw')
            for (g, n), s in be.groupby(['group', 'n']):
                p = wilcoxon(s.a, s.b).pvalue if len(s) > 5 and (s.a != s.b).any() else np.nan
                print(f'  {g:10s} n={n:3d}  ratio {s.a.mean() / s.b.mean():.2f}  p={p:.1e}  better {np.mean(s.a < s.b):.2f}')


if __name__ == '__main__':
    main()
