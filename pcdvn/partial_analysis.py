'''
Analysis of the partial-charge experiments (pcdvn/partial.py): per evaluation window and dataset, battery RMSE averaged
over seeds, median ratio of each model to the window-specific gradient-boosting baseline (gbmw), Wilcoxon signed-rank
paired by battery, and a bootstrap 95% interval over batteries of the ratio of mean battery RMSE.
  python pcdvn/partial_analysis.py results/partial
'''
import glob
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def battery_table(root, prefix=1.0):
    rows = []
    for path in glob.glob(os.path.join(root, '*.npz')):
        group, model, seed = os.path.basename(path)[:-4].rsplit('-', 2)
        d = np.load(path)
        for w in d['windows']:
            p = d[f'pred_{w}']
            for b in np.unique(d['battery']):
                m = (d['battery'] == b) & (d['frac'] <= prefix)
                rows.append({'group': group, 'dataset': group.split('-')[0], 'model': model, 'window': str(w),
                             'battery': int(b), 'rmse': float(np.sqrt(np.mean((p[m] - d['y'][m]) ** 2)))})
    df = pd.DataFrame(rows)
    return df.groupby(['dataset', 'group', 'window', 'battery', 'model']).rmse.mean().unstack()


def boot_ratio(a, b, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    r = a.values[idx].mean(1) / b.values[idx].mean(1)
    return a.mean() / b.mean(), np.percentile(r, 2.5), np.percentile(r, 97.5)


def main(root, prefix=1.0):
    t = battery_table(root, prefix)
    models = [m for m in ('dq', 'gbmw', 'gbmh', 'wcnn', 'wtrans') if m in t.columns]
    wins = sorted(t.index.get_level_values('window').unique(), key=lambda w: (float(w.split('V')[0]), w))
    pd.set_option('display.width', 250)
    print(f'median battery RMSE (x1e-3), prefix <= {int(prefix * 100)}% of life')
    print((t.groupby(['dataset', 'window'])[models].median() * 1000).round(2).unstack('dataset').to_string())
    rows = []
    for ds in t.index.get_level_values('dataset').unique():
        for w in wins:
            s = t.xs((ds, w), level=('dataset', 'window'))
            for m in models:
                if m == 'gbmw':
                    continue
                pair = s[[m, 'gbmw']].dropna()
                r, lo, hi = boot_ratio(pair[m], pair['gbmw'])
                p = wilcoxon(pair[m], pair['gbmw']).pvalue if len(pair) >= 6 else np.nan
                rows.append({'dataset': ds, 'window': w, 'model': m, 'ratio': r, 'lo': lo, 'hi': hi, 'p': p, 'n': len(pair)})
    r = pd.DataFrame(rows)
    r['sig'] = np.where(r.hi < 1, 'better', np.where(r.lo > 1, 'worse', ''))
    out = os.path.join(root, f'partial_vs_gbmw_prefix{int(prefix * 100)}.csv')
    r.to_csv(out, index=False)
    print(f'\nratio of mean battery RMSE to gbmw with 95% bootstrap interval ({out})')
    view = r.assign(cell=r.apply(lambda x: f"{x.ratio:.2f}{'+' if x.sig == 'better' else '-' if x.sig == 'worse' else ''}", axis=1))
    print(view.pivot_table(index=['dataset', 'window'], columns='model', values='cell', aggfunc='first').to_string())
    print('\ncount of windows where the model is better / worse than gbmw (CI excludes 1):')
    print(r.groupby(['dataset', 'model']).sig.value_counts().unstack(fill_value=0).to_string())


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results/partial', float(sys.argv[2]) if len(sys.argv) > 2 else 1.0)
