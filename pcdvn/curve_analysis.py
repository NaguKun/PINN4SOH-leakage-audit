'''
Curves from the raw data versus the 16 summary features, in the same leak-free harness. Only groups whose SOH labels
agree between the raw data and the preprocessed files are compared (XJTU 2C, 3C, R2.5 and the three TJU batches; see
rawcurves/check_alignment.py). Battery RMSE is averaged over seeds; Wilcoxon signed-rank paired by battery.
  python pcdvn/curve_analysis.py results/pcdvn_v2 results/pcdvn_curves
'''
import glob
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

GROUPS = ['XJTU-2C', 'XJTU-3C', 'XJTU-R2.5', 'TJU-0', 'TJU-1', 'TJU-2']


def battery_rmse(roots, prefix):
    rows = []
    for root in roots:
        for path in glob.glob(os.path.join(root, '*.npz')):
            group, model, seed = os.path.basename(path)[:-4].rsplit('-', 2)
            if group not in GROUPS or '@' in model:
                continue
            d = np.load(path)
            for b in np.unique(d['battery']):
                m = (d['battery'] == b) & (d['frac'] <= prefix)
                rows.append({'group': group, 'model': model, 'battery': int(b),
                             'rmse': float(np.sqrt(((d['pred'][m] - d['y'][m]) ** 2).mean()))})
    return pd.DataFrame(rows).groupby(['group', 'battery', 'model']).rmse.mean().unstack()


def main(roots):
    pd.set_option('display.width', 250)
    for prefix in (1.0, 0.2):
        t = battery_rmse(roots, prefix)
        curve_models = [c for c in t.columns if c.endswith('#curves')]
        feat_models = [c for c in ('gbm', 'gbmq', 'abs', 'gru_abs', 'concat') if c in t.columns]
        print(f'\n=== prefix <= {int(prefix * 100)}% of life; median battery RMSE (x1e-3) per group')
        print((t.groupby(level=0)[feat_models + curve_models].median() * 1000).loc[[g for g in GROUPS if g in t.index.get_level_values(0)]].round(2).to_string())
        print('\nmedian ratio of battery RMSE, curve model / feature model (below one: curves better); Wilcoxon p; n')
        lines = []
        for cm in curve_models:
            for fm in feat_models:
                s = t[[cm, fm]].dropna()
                x = s.reset_index()
                x['dataset'] = x.group.str.split('-').str[0]
                row = {'curve model': cm, 'vs feature model': fm,
                       'all': f'{(s[cm] / s[fm]).median():.2f} (p={wilcoxon(s[cm], s[fm]).pvalue:.3g}, n={len(s)})'}
                for ds in ('XJTU', 'TJU'):
                    y = x[x.dataset == ds]
                    row[ds] = f'{(y[cm] / y[fm]).median():.2f} (p={wilcoxon(y[cm], y[fm]).pvalue:.3g}, n={len(y)})'
                lines.append(row)
        print(pd.DataFrame(lines).to_string(index=False))


if __name__ == '__main__':
    main(sys.argv[1:] if len(sys.argv) > 1 else ['results/pcdvn_v2', 'results/pcdvn_curves'])
