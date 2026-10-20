'''
Does pooled training help, especially early in life? Each pooled variant (<model>@dataset+oh, <model>@all+oh,
<model>@all) is compared with the same model trained per group, battery by battery (battery RMSE averaged over seeds),
over the whole life and over the first 20% of life; Wilcoxon signed-rank per dataset, Holm over datasets.
  python pcdvn/pool_analysis.py results/pcdvn_v2 results/pcdvn_pool
'''
import glob
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

DATASETS = ['XJTU', 'TJU', 'HUST', 'MIT']


def battery_rmse(roots, prefix):
    rows = []
    for root in roots:
        for path in glob.glob(os.path.join(root, '*.npz')):
            group, model, seed = os.path.basename(path)[:-4].rsplit('-', 2)
            d = np.load(path)
            for b in np.unique(d['battery']):
                m = (d['battery'] == b) & (d['frac'] <= prefix)
                rows.append({'group': group, 'model': model, 'battery': int(b),
                             'rmse': float(np.sqrt(((d['pred'][m] - d['y'][m]) ** 2).mean()))})
    t = pd.DataFrame(rows).groupby(['group', 'battery', 'model']).rmse.mean().unstack()
    t = t.reset_index()
    t['dataset'] = t.group.str.split('-').str[0]
    return t


def main(roots):
    lines = []
    for prefix in (1.0, 0.2):
        t = battery_rmse(roots, prefix)
        pooled = sorted(c for c in t.columns if '@' in str(c))
        for m in pooled:
            base = m.split('@')[0]
            if base not in t.columns:
                continue
            row = {'prefix': f'{int(prefix * 100)}%', 'pooled': m, 'vs': base}
            ps, cells = [], {}
            for ds in DATASETS:
                s = t[(t.dataset == ds)][[m, base]].dropna()
                if len(s) < 6:
                    cells[ds] = None
                    continue
                cells[ds] = ((s[m] / s[base]).median(), len(s))
                ps.append((ds, wilcoxon(s[m], s[base]).pvalue))
            adj = dict(zip([d for d, _ in ps], multipletests([p for _, p in ps], method='holm')[1])) if ps else {}
            for ds in DATASETS:
                if cells[ds] is None:
                    row[ds] = '--'
                else:
                    r, n = cells[ds]
                    q = adj[ds]
                    row[ds] = f'{r:.2f}{"**" if q < 0.01 else "*" if q < 0.05 else ""}'
            s = t[[m, base]].dropna()
            row['all'] = f'{(s[m] / s[base]).median():.2f} (p={wilcoxon(s[m], s[base]).pvalue:.3g}, n={len(s)})'
            lines.append(row)
    out = pd.DataFrame(lines)
    pd.set_option('display.width', 250)
    print('median ratio of battery RMSE, pooled / per-group (below one: pooling helps); * p<0.05, ** p<0.01 Holm\n')
    print(out.to_string(index=False))
    # best model per dataset in the first 20% of life
    t = battery_rmse(roots, 0.2)
    models = [c for c in t.columns if c not in ('group', 'battery', 'dataset')]
    print('\nmedian battery RMSE (x1e-3) in the first 20% of life')
    print((t.groupby('dataset')[models].median() * 1000).round(2).T.to_string())
    out.to_csv(os.path.join(roots[-1], 'pool_vs_group.csv'), index=False)

    # early life on XJTU: dataset-pooled neural models against per-group gradient boosting
    x = t[t.dataset == 'XJTU']
    print('\nXJTU, first 20% of life: dataset-pooled neural model vs per-group gradient boosting')
    for m in ('abs@dataset+oh', 'gru_abs@dataset+oh', 'concat@dataset+oh'):
        for ref in ('gbm', 'gbmq'):
            if m in x and ref in x:
                s = x[[m, ref]].dropna()
                print(f'  {m} / {ref}: median ratio {(s[m] / s[ref]).median():.2f}, '
                      f'Wilcoxon p={wilcoxon(s[m], s[ref]).pvalue:.3f}, n={len(s)}')


if __name__ == '__main__':
    main(sys.argv[1:] if len(sys.argv) > 1 else ['results/pcdvn_v2', 'results/pcdvn_pool'])
