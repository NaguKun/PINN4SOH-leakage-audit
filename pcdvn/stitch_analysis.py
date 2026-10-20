'''
Summarise pcdvn/stitch.py: RMSE (mean over simulation seeds) per scenario x group x method with all training batteries
labeled, ratios of stitch to current and to hist with a battery-level Wilcoxon test (test batteries x seeds), and the
label-scarce results (mean over groups and draws).
  python pcdvn/stitch_analysis.py results/stitch
'''
import glob
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def battery_rmse(root):
    rows = []
    for f in glob.glob(os.path.join(root, '*.npz')):
        d = np.load(f)
        group, scenario, seed = os.path.basename(f)[:-4].rsplit('-', 2)
        n_all = max(int(k.split('|')[0]) for k in d.files if '|' in k)
        for m in ('current', 'hist', 'hist5', 'stitch', 'stitch-ema', 'stitch-lin'):
            if f'{n_all}|0|{m}' not in d.files:
                continue
            p = d[f'{n_all}|0|{m}']
            for b in np.unique(d['battery']):
                s = (d['battery'] == b) & np.isfinite(p)
                if s.sum():
                    rows.append({'group': group, 'scenario': scenario, 'seed': seed, 'battery': b, 'method': m,
                                 'rmse': np.sqrt(np.mean((p[s] - d['y'][s]) ** 2))})
    return pd.DataFrame(rows).pivot_table(index=['scenario', 'group', 'seed', 'battery'], columns='method',
                                          values='rmse').reset_index()


def main(root):
    pd.set_option('display.width', 250)
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(root, '*.csv'))])
    full = df[(df.subset == 'all') & (df.n_labeled == df.groupby('group').n_labeled.transform('max'))]
    tab = full.groupby(['scenario', 'group', 'method']).RMSE.mean().unstack('method') * 100
    tab['stitch/current'] = tab['stitch'] / tab['current']
    tab['stitch/hist'] = tab['stitch'] / tab['hist']
    print('=== RMSE x100, all training batteries labeled, mean over seeds')
    if 'hist5' in tab:
        tab['stitch/hist5'] = tab['stitch'] / tab['hist5']
    if 'stitch-ema' in tab:
        tab['ema/hist'] = tab['stitch-ema'] / tab['hist']
    print(tab[[c for c in ['current', 'hist', 'hist5', 'stitch', 'stitch-lin', 'stitch-ema', 'stitch/current', 'stitch/hist', 'stitch/hist5', 'ema/hist'] if c in tab]].round(3).to_string())
    print('\ngeometric mean ratio over groups:')
    print(tab.groupby(level=0)[[c for c in ['stitch/current', 'stitch/hist', 'stitch/hist5', 'ema/hist'] if c in tab]].apply(lambda x: np.exp(np.log(x).mean())).round(3))
    br = battery_rmse(root)
    print('\nbattery-level: stitch vs current / vs hist (ratio of mean, Wilcoxon p, groups where stitch better)')
    for sc, s in br.groupby('scenario'):
        out = []
        if 'stitch-ema' in s and s['stitch-ema'].notna().any():
            g = s.groupby('group')[['stitch-ema', 'hist']].mean()
            out.append(f"ema vs hist: {s['stitch-ema'].mean() / s['hist'].mean():.3f} "
                       f"(p={wilcoxon(s['stitch-ema'], s['hist']).pvalue:.0e}, {(g['stitch-ema'] < g['hist']).sum()}/{len(g)} groups)")
        for ref in [r for r in ('current', 'hist', 'hist5') if r in s]:
            if s[ref].isna().all():
                continue
            g = s.groupby('group')[['stitch', ref]].mean()
            out.append(f'vs {ref}: {s.stitch.mean() / s[ref].mean():.3f} (p={wilcoxon(s.stitch, s[ref]).pvalue:.0e}, '
                       f'{(g.stitch < g[ref]).sum()}/{len(g)} groups)')
        print(f'  {sc:7s}', ' | '.join(out))
    few = df[df.subset == 'all'].copy()
    few['nl'] = np.where(few.n_labeled == few.groupby('group').n_labeled.transform('max'), 'all',
                         few.n_labeled.astype(str))
    print('\n=== label-scarce: RMSE x100, mean over groups, draws and seeds')
    print((few.groupby(['scenario', 'nl', 'method']).RMSE.mean().unstack('method') * 100).round(3).to_string())


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results/stitch')
