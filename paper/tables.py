'''
LaTeX tables for the manuscript, generated from the benchmark CSVs so no number is copied by hand.
Run from the repository root: python paper/tables.py  ->  paper/tables/*.tex
'''
import os
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

RUNS = 'results/benchmark/all_runs.csv'
PROBE = 'results/benchmark/leakage_probe.csv'
OUT = 'paper/tables'
ORDER = ['XJTU-2C', 'XJTU-3C', 'XJTU-R2.5', 'XJTU-R3', 'XJTU-RW', 'XJTU-satellite',
         'TJU-0', 'TJU-1', 'TJU-2', 'HUST', 'MIT']


def cell(x):
    return f'{1000 * x.mean():.2f} $\\pm$ {1000 * x.std():.2f}'


def stars(p):
    return '$^{**}$' if p < 0.01 else '$^{*}$' if p < 0.05 else ''


def holm(ps):
    '''Holm-adjusted p-values for one family of tests (one table column).'''
    return list(multipletests(ps, method='holm')[1])


def write(name, body):
    with open(os.path.join(OUT, name), 'w') as f:
        f.write(body)


def table_protocol(df):
    '''Mean +- std test RMSE (x1e-3) of the MLP-F PINN under each protocol; stars: Mann-Whitney vs P0.'''
    m = df[df.model == 'mlp']
    r = {d: {p: m[(m.data == d) & (m.protocol == p)].RMSE for p in ('P0', 'P1', 'P2')} for d in ORDER}
    p1 = holm([mannwhitneyu(r[d]['P0'], r[d]['P1']).pvalue for d in ORDER])
    p2 = holm([mannwhitneyu(r[d]['P0'], r[d]['P2']).pvalue for d in ORDER])
    lines = [f"{d} & {cell(r[d]['P0'])} & {cell(r[d]['P1'])}{stars(a)} & {cell(r[d]['P2'])}{stars(b)} & "
             f"{r[d]['P2'].mean() / r[d]['P0'].mean():.2f} \\\\" for d, a, b in zip(ORDER, p1, p2)]
    write('protocol.tex', '\n'.join(lines) + '\n')


def table_probe(df_probe, df):
    '''Gradient-boosting probe RMSE (x1e-3) with the cycle index only, next to the MLP-F PINN under P0.'''
    p = df_probe.pivot_table(index='data', columns=['input', 'protocol'], values='RMSE')
    pinn = df[(df.model == 'mlp') & (df.protocol == 'P0')].groupby('data').RMSE.mean()
    lines = []
    for d in ORDER:
        t0, t2 = p.loc[d, ('t only', 'P0')], p.loc[d, ('t only', 'P2')]
        f0 = p.loc[d, ('features only', 'P0')]
        best = ' \\textbf{yes}' if t0 <= pinn[d] else ' no'
        lines.append(f'{d} & {1000 * pinn[d]:.2f} & {1000 * t0:.2f} & {1000 * f0:.2f} & {1000 * t2:.2f} &{best} \\\\')
    write('probe.tex', '\n'.join(lines) + '\n')


def table_ranking(df):
    '''Gray-box / MLP RMSE ratio per protocol; stars: Mann-Whitney between the two models.'''
    cols = {}
    for p in ('P0', 'P1', 'P2'):
        ratios, ps = [], []
        for d in ORDER:
            g = df[(df.data == d) & (df.protocol == p)]
            a, b = g[g.model == 'graybox'].RMSE, g[g.model == 'mlp'].RMSE
            ratios.append(a.mean() / b.mean())
            ps.append(mannwhitneyu(a, b).pvalue)
        cols[p] = [f'{r:.2f}{stars(q)}' for r, q in zip(ratios, holm(ps))]
    lines = [f'{d} & ' + ' & '.join(cols[p][i] for p in ('P0', 'P1', 'P2')) + ' \\\\' for i, d in enumerate(ORDER)]
    write('ranking.tex', '\n'.join(lines) + '\n')


def table_ablation(df):
    '''MLP-F PINN versus the same network trained without physics losses (alpha = beta = 0).'''
    if not (df.model == 'mlp-nophys').any():
        return
    cols = {}
    for p in ('P0', 'P2'):
        pairs = []
        for d in ORDER:
            g = df[(df.data == d) & (df.protocol == p)]
            pairs.append((g[g.model == 'mlp'].RMSE, g[g.model == 'mlp-nophys'].RMSE))
        adj = holm([mannwhitneyu(a, b).pvalue for a, b in pairs])
        cols[p] = [[cell(a), cell(b), f'{a.mean() / b.mean():.2f}{stars(q)}'] for (a, b), q in zip(pairs, adj)]
    lines = [f'{d} & ' + ' & '.join(cols['P0'][i] + cols['P2'][i]) + ' \\\\' for i, d in enumerate(ORDER)]
    write('ablation.tex', '\n'.join(lines) + '\n')


def table_relative(df):
    '''MLP-F PINN with causal relative features (P3) and dual-view features (P4); stars: Mann-Whitney vs P2.'''
    m = df[df.model == 'mlp']
    r = {d: {p: m[(m.data == d) & (m.protocol == p)].RMSE for p in ('P0', 'P2', 'P3', 'P4')} for d in ORDER}
    adj = {p: holm([mannwhitneyu(r[d][p], r[d]['P2']).pvalue for d in ORDER]) for p in ('P3', 'P4')}
    lines = [f"{d} & {cell(r[d]['P0'])} & {cell(r[d]['P2'])} & {cell(r[d]['P3'])}{stars(adj['P3'][i])} & "
             f"{cell(r[d]['P4'])}{stars(adj['P4'][i])} & {r[d]['P4'].mean() / r[d]['P2'].mean():.2f} \\\\"
             for i, d in enumerate(ORDER)]
    write('relative.tex', '\n'.join(lines) + '\n')


def table_identifiability(df):
    '''Learned knee exponent p (mean +- std over 10 runs) for each initial value, gray-box F under P2.'''
    g = df[(df.protocol == 'P2') & df.model.str.startswith('graybox') & ~df.data.str.startswith(('TJU', 'MIT'))].copy()
    init = {'graybox-p2': 2.0, 'graybox-p5': 5.0}
    g['p_init'] = g.apply(lambda r: init.get(r.model, 3.0 if r.data == 'HUST' else 3.5), axis=1)
    lines = []
    for d in [o for o in ORDER if o in set(g.data)]:
        h = g[g.data == d]
        cells = []
        for p0 in sorted(h.p_init.unique()):
            x = h[h.p_init == p0]
            cells.append(f'{p0:g} $\\to$ {x.p.mean():.2f} $\\pm$ {x.p.std():.2f} ({1000 * x.RMSE.mean():.2f})')
        lines.append(f'{d} & ' + ' & '.join(cells) + ' \\\\')
    write('identifiability.tex', '\n'.join(lines) + '\n')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(RUNS)
    table_protocol(df)
    table_probe(pd.read_csv(PROBE), df)
    table_ranking(df)
    table_ablation(df)
    table_relative(df)
    table_identifiability(df)
    print('tables written to', OUT)


# ------------------------------------------------------------------ leak-free prefix-causal re-benchmark
PCDVN = 'results/pcdvn'
PC_MODELS = ['cycle', 'gbm', 'abs', 'gru_abs', 'traj', 'concat', 'fixed', 'gate']


def pcdvn_battery_rmse(prefix):
    '''Battery-level RMSE averaged over seeds: index (group, battery), one column per model.'''
    import glob
    import numpy as np
    rows = []
    for path in glob.glob(os.path.join(PCDVN, '*.npz')):
        group, model, seed = os.path.basename(path)[:-4].rsplit('-', 2)
        d = np.load(path)
        for b in np.unique(d['battery']):
            m = (d['battery'] == b) & (d['frac'] <= prefix)
            rows.append({'group': group, 'model': model, 'battery': int(b),
                         'rmse': float(np.sqrt(((d['pred'][m] - d['y'][m]) ** 2).mean()))})
    return pd.DataFrame(rows).groupby(['group', 'battery', 'model']).rmse.mean().unstack()


def table_rebenchmark():
    '''Per-group test RMSE (x1e-3, mean +- std over 5 seeds) of the leak-free harness models.'''
    import glob
    import json
    runs = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(PCDVN, '*.json'))])
    lines = []
    for d in ORDER:
        g = runs[runs.group == d]
        means = g.groupby('model').RMSE.mean()
        best = means[[m for m in PC_MODELS if m != 'cycle']].idxmin()
        cells = []
        for m in PC_MODELS:
            x = g[g.model == m].RMSE
            c = f'{1000 * x.mean():.2f}'
            cells.append(f'\\textbf{{{c}}}' if m == best else c)
        lines.append(f'{d} & ' + ' & '.join(cells) + ' \\\\')
    write('rebenchmark.tex', '\n'.join(lines) + '\n')


def table_rebenchmark_tests():
    '''Battery-level paired comparisons (Wilcoxon) against the MLP and against gradient boosting.'''
    from scipy.stats import wilcoxon
    names = {'cycle': 'Cycle index only (GB)', 'gbm': 'Gradient boosting', 'abs': 'MLP, current cycle',
             'gru_abs': 'GRU, absolute history', 'traj': 'GRU, relative history', 'concat': 'Dual view, concatenated',
             'fixed': 'Dual view, fixed fusion', 'gate': 'Dual view, gated fusion'}
    tabs = {f: pcdvn_battery_rmse(f) for f in (1.0, 0.2)}
    cols = []
    for f in (1.0, 0.2):
        for ref in ('abs', 'gbm'):
            others = [m for m in PC_MODELS if m != ref]
            t = tabs[f]
            ratios = {m: (t[m] / t[ref]).median() for m in others}
            adj = dict(zip(others, holm([wilcoxon(t[m], t[ref]).pvalue for m in others])))
            cols.append({m: ('--' if m == ref else f'{ratios[m]:.2f}{stars(adj[m])}') for m in PC_MODELS})
    lines = [' & '.join([names[m]] + [c[m] for c in cols]) + ' \\\\' for m in PC_MODELS]
    write('rebenchmark_tests.tex', '\n'.join(lines) + '\n')


def table_rebenchmark_datasets():
    '''Per-dataset battery-level comparisons: median ratio, Holm-adjusted over the 4 datasets of each row.'''
    from scipy.stats import wilcoxon
    rows = [('GRU, absolute history', 'MLP', 'gru_abs', 'abs', 1.0), ('Dual view, concatenated', 'MLP', 'concat', 'abs', 1.0),
            ('Dual view, gated', 'Dual view, fixed', 'gate', 'fixed', 1.0), ('GB', 'MLP', 'gbm', 'abs', 1.0),
            ('GB', 'MLP', 'gbm', 'abs', 0.2), ('GRU, absolute history', 'GB', 'gru_abs', 'gbm', 0.2)]
    tabs = {f: pcdvn_battery_rmse(f).reset_index() for f in (1.0, 0.2)}
    lines = []
    for name, ref_name, m, ref, f in rows:
        x = tabs[f]
        x['dataset'] = x.group.str.split('-').str[0]
        ds = ['XJTU', 'TJU', 'HUST', 'MIT']
        sub = [x[x.dataset == d] for d in ds]
        adj = holm([wilcoxon(s[m], s[ref]).pvalue for s in sub])
        cells = [f'{(s[m] / s[ref]).median():.2f}{stars(q)}' for s, q in zip(sub, adj)]
        span = 'whole life' if f == 1.0 else 'first 20\\%'
        lines.append(f'{name} vs {ref_name} ({span}) & ' + ' & '.join(cells) + ' \\\\')
    write('rebenchmark_datasets.tex', '\n'.join(lines) + '\n')


if __name__ == '__main__' and os.path.isdir(PCDVN):
    table_rebenchmark()
    table_rebenchmark_tests()
    table_rebenchmark_datasets()
    print('re-benchmark tables written')


# ------------------------------------------------------------------ revision: robustness checks
REV = 'results/benchmark/revision'


def table_valbat():
    '''Battery-level ratios with bootstrap CIs (from "results analysis/revision analysis.py").'''
    import re
    t = pd.read_csv(os.path.join(REV, 'battery_level.csv'))
    names = {'P2 / P0, PINN, battery-split validation': 'P2 / P0',
             'PINN / no physics, P0, battery-split validation': 'PINN / no physics, P0',
             'PINN / no physics, P2, battery-split validation': 'PINN / no physics, P2'}
    lines = []
    for _, row in t.iterrows():
        if row.comparison not in names:
            continue
        cells = []
        for c in ['all', 'XJTU', 'TJU', 'HUST', 'MIT']:
            m = re.match(r'([\d.]+) \[([\d.]+), ([\d.]+)\] \(n=(\d+), p(?:_Holm)?=([\d.e-]+)\)', row[c])
            r, lo, hi, n, p = m.groups()
            cells.append(f'{r} [{lo}, {hi}]{stars(float(p))}')
        lines.append(f'{names[row.comparison]} & ' + ' & '.join(cells) + ' \\\\')
    write('valbat.tex', '\n'.join(lines) + '\n')


def table_factorial():
    '''2x2 normalization design: ratios of mean test RMSE of the MLP-F PINN (sample validation, 10 runs).'''
    f = pd.read_csv(os.path.join(REV, 'factorial.csv'), index_col=0)
    lines = []
    for d in ORDER:
        r = f.loc[d]
        lines.append(f"{d} & {r['cycle effect (feat per-battery) P1/P0']:.2f} & {r['cycle effect (feat train) P2/P5']:.2f} & "
                     f"{r['feature effect (cycle per-battery) P5/P0']:.2f}{stars(r['p_Holm feature effect P5 vs P0'])} & "
                     f"{r['feature effect (cycle global) P2/P1']:.2f} \\\\")
    write('factorial.tex', '\n'.join(lines) + '\n')


if __name__ == '__main__' and os.path.isdir(REV):
    table_valbat()
    table_factorial()
    print('revision tables written')


# ------------------------------------------------------------------ uncertainty and pooled training
UQ_ROOT = 'results/pcdvn_v2'
POOL_ROOT = 'results/pcdvn_pool'


def uq_battery_coverage(model, method, a=0.1):
    '''Per-test-battery coverage of one interval method (pooled calibration falls back to per-group for HUST/MIT).'''
    import sys
    from collections import defaultdict
    import numpy as np
    sys.path.insert(0, 'pcdvn')
    import uq
    runs = {k: v for k, v in uq.load(UQ_ROOT).items() if k[1] == model}
    pooled = {}
    if method == 'conformal-pooled':
        members = defaultdict(list)
        for (g, m), seeds in runs.items():
            members[g.split('-')[0]].append((g, seeds))
        for mem in members.values():
            ens = {g: uq.ensemble(s) for g, s in mem}
            q = uq.conformal_q(np.concatenate([np.abs(s[0]['val_y'] - ens[g][2]) for g, s in mem]), a)
            for g, s in mem:
                pooled[g] = (ens[g][0] - q, ens[g][0] + q)
    rows = []
    for (g, m), seeds in runs.items():
        mu, y, bat, frac, bands = uq.intervals(seeds, a)
        lo, hi = pooled[g] if method == 'conformal-pooled' else bands[method]
        inside = (y >= lo) & (y <= hi)
        for b in np.unique(bat):
            sel = bat == b
            early = sel & (frac <= 0.2)
            rows.append({'cov': inside[sel].mean(), 'cov20': inside[early].mean(), 'width': (hi - lo)[sel].mean()})
    return pd.DataFrame(rows)


def table_uq():
    import numpy as np
    rng = np.random.default_rng(0)
    spec = [('GRU, absolute history', 'gru_abs', [('gauss', 'Ensemble spread (Gaussian)'), ('conformal', 'Split conformal'),
                                                  ('conformal-pooled', 'Split conformal, pooled calibration')]),
            ('MLP, current cycle', 'abs', [('gauss', 'Ensemble spread (Gaussian)'), ('conformal', 'Split conformal'),
                                           ('conformal-pooled', 'Split conformal, pooled calibration')]),
            ('Gradient boosting', 'gbmq', [('quantile', 'Quantile regression 5--95\\%'), ('cqr', 'Conformalized quantile regression'),
                                           ('conformal-pooled', 'Split conformal, pooled calibration')])]
    lines = []
    for name, model, methods in spec:
        for i, (method, label) in enumerate(methods):
            c = uq_battery_coverage(model, method)
            boot = [c['cov'].values[rng.integers(0, len(c), len(c))].mean() for _ in range(5000)]
            first = f'\\multirow{{3}}{{*}}{{{name}}}' if i == 0 else ''
            lines.append(f"{first} & {label} & {c['cov'].mean():.2f} [{np.percentile(boot, 2.5):.2f}, {np.percentile(boot, 97.5):.2f}] & "
                         f"{c['cov20'].mean():.2f} & {1000 * c['width'].mean():.1f} & {int((c['cov'] < 0.5).sum())} \\\\")
        lines.append('\\addlinespace')
    write('uq.tex', '\n'.join(lines[:-1]) + '\n')


def table_pool():
    import re
    t = pd.read_csv(os.path.join(POOL_ROOT, 'pool_vs_group.csv'))
    names = {'abs@dataset+oh': 'MLP, within dataset', 'gru_abs@dataset+oh': 'GRU, within dataset',
             'gbm@dataset+oh': 'GB, within dataset', 'abs@all+oh': 'MLP, all datasets',
             'gru_abs@all+oh': 'GRU, all datasets', 'gbm@all+oh': 'GB, all datasets'}
    lines = []
    for m, label in names.items():
        cells = []
        for prefix in ('100%', '20%'):
            r = t[(t.pooled == m) & (t.prefix == prefix)].iloc[0]
            for ds in ('XJTU', 'TJU', 'HUST', 'MIT'):
                v = re.sub(r'(\*+)$', lambda mm: f'$^{{{mm.group(1)}}}$', str(r[ds])) if r[ds] != '--' else '--'
                cells.append(v)
        lines.append(f'{label} & ' + ' & '.join(cells) + ' \\\\')
    write('pool.tex', '\n'.join(lines) + '\n')


if __name__ == '__main__' and os.path.isdir(UQ_ROOT):
    table_uq()
    table_pool()
    print('uq / pool tables written')


# ------------------------------------------------------------------ raw curves: label proxy and partial windows
CURVE_ROOTS = {'XJTU': 'results/pcdvn_curves_xjtu', 'TJU': 'results/pcdvn_curves2'}
CURVE_GROUPS = {'XJTU': ['XJTU-2C', 'XJTU-3C', 'XJTU-R2.5'], 'TJU': ['TJU-0', 'TJU-1']}


def curve_battery_rmse(roots, groups, prefix=1.0):
    import glob
    import numpy as np
    rows = []
    for root in roots:
        for path in glob.glob(os.path.join(root, '*.npz')):
            group, model, seed = os.path.basename(path)[:-4].rsplit('-', 2)
            if group not in groups or '@' in model:
                continue
            d = np.load(path)
            for b in np.unique(d['battery']):
                m = (d['battery'] == b) & (d['frac'] <= prefix)
                rows.append({'group': group, 'model': model, 'battery': int(b),
                             'rmse': float(np.sqrt(((d['pred'][m] - d['y'][m]) ** 2).mean()))})
    return pd.DataFrame(rows).groupby(['group', 'battery', 'model']).rmse.mean().unstack()


def table_proxy():
    '''Median battery RMSE (x1e-3) by input on the raw-label groups; XJTU also against the 16 summary features.'''
    from scipy.stats import wilcoxon
    spec = [('16 summary features', 'GB', 'gbm', True),
            ('Total charged capacity + cycle index', 'GB', 'qc#curves', False),
            ('Full CC curve + charged capacity + CC time', 'GB', 'gbm#curves', False),
            ('', 'GRU', 'gru_abs#curves', False), ('', 'CNN', 'cnn#curves', False),
            ('Full CC curve only', 'GB', 'gbm#curves+noscalar', False), ('', 'CNN', 'cnn#curves+noscalar', False),
            ('Window 3.9--4.1 V', 'GB', 'gbm#curves[3.9,4.1]+noscalar', False),
            ('', 'CNN', 'cnn#curves[3.9,4.1]+noscalar', False),
            ('Window 4.0--4.15 V', 'GB', 'gbm#curves[4,4.15]+noscalar', False),
            ('', 'CNN', 'cnn#curves[4,4.15]+noscalar', False)]
    tabs = {ds: curve_battery_rmse([CURVE_ROOTS[ds]] + (['results/pcdvn_v2'] if ds == 'XJTU' else []), CURVE_GROUPS[ds])
            for ds in ('XJTU', 'TJU')}
    lines = []
    for label, model_name, col, features in spec:
        cells = [label, model_name]
        for ds in ('XJTU', 'TJU'):
            t = tabs[ds]
            if features and ds == 'TJU':
                cells.append('--')          # preprocessed labels differ from raw labels for part of TJU
                continue
            cells.append(f'{1000 * t[col].median():.2f}')
        x = tabs['XJTU']
        if col != 'gbm':
            pair = x[[col, 'gbm']].dropna()
            cells.append(f"{(pair[col] / pair['gbm']).median():.2f}{stars(wilcoxon(pair[col], pair['gbm']).pvalue)}")
        else:
            cells.append('--')
        lines.append(' & '.join(cells) + ' \\\\')
    write('proxy.tex', '\n'.join(lines) + '\n')


def table_partial():
    '''Partial windows: per dataset and model, number of the 12 windows where it is worse / indistinguishable /
    better than window-specific gradient boosting (95% bootstrap interval of the ratio), and the range of ratios.'''
    r = pd.read_csv('results/partial/partial_vs_gbmw_prefix100.csv')
    names = {'dq': 'Charge in window ($\\Delta Q$), GB', 'wcnn': 'CNN, random windows', 'wtrans': 'Transformer, random windows',
             'gbmh': 'GB with history'}
    lines = []
    for ds in ('XJTU', 'TJU'):
        for m in ('dq', 'wcnn', 'wtrans'):
            g = r[(r.dataset == ds) & (r.model == m)]
            if g.empty:
                continue
            worse, better = int((g.lo > 1).sum()), int((g.hi < 1).sum())
            lines.append(f'{ds} & {names[m]} & {worse} & {len(g) - worse - better} & {better} & '
                         f'{g.ratio.min():.2f}--{g.ratio.max():.2f} \\\\')
    write('partial.tex', '\n'.join(lines) + '\n')


if __name__ == '__main__' and os.path.isdir('results/partial') and os.path.isdir(CURVE_ROOTS['XJTU']):
    table_proxy()
    table_partial()
    print('raw-curve tables written')


# ------------------------------------------------------------------ fusion of full-charge checks and partial charges
FUSION = 'results/fusion'


def fusion_frame():
    import glob
    df = pd.concat([pd.read_csv(p) for p in glob.glob(os.path.join(FUSION, '*.csv'))])
    df['dataset'] = df.group.str.split('-').str[0]
    return df


def table_fusion():
    '''Median battery RMSE (x1e-3) of the selected fusion estimator and the single-source baselines per dataset,
    window and check period; ratio to the better single source with Wilcoxon p (paired by battery, Holm per dataset).'''
    from scipy.stats import wilcoxon
    df = fusion_frame()
    p = df.pivot_table(index=['dataset', 'window', 'period', 'group', 'battery'], columns='estimator', values='RMSE')
    lines = []
    for ds in ('XJTU', 'TJU'):
        sub = p.xs(ds, level='dataset')
        cells, pvals = [], []
        for (w, N), g in sub.groupby(level=['window', 'period']):
            single = 'kf-partial' if g['kf-partial'].median() <= g['locf-trend'].median() else 'locf-trend'
            ratio = (g['select'] / g[single]).median()
            pv = wilcoxon(g['select'], g[single]).pvalue if (g['select'] != g[single]).any() else 1.0
            cells.append((w, N, g, single, ratio))
            pvals.append(pv)
        for (w, N, g, single, ratio), q in zip(cells, holm(pvals)):
            name = {'kf-partial': 'partial', 'locf-trend': 'checks'}[single]
            lines.append(f"{ds} & {w.replace('V-', ' V ')} & {N} & {1000 * g['partial'].median():.2f} & "
                         f"{1000 * g['kf-partial'].median():.2f} & {1000 * g['locf-trend'].median():.2f} & "
                         f"{1000 * g['select'].median():.2f} & {ratio:.2f}{stars(q)} ({name}) \\\\")
    write('fusion.tex', '\n'.join(lines) + '\n')


if __name__ == '__main__' and os.path.isdir(FUSION):
    table_fusion()
    print('fusion table written')


# ------------------------------------------------------------------ label proxy across datasets, stitching, pretraining
def table_proxy_corr():
    '''Within-cell correlation between the full-grid charge and SOH, one row per dataset.'''
    s = pd.read_csv('results/proxy_corr.csv')
    s['order'] = s.dataset.str.startswith('BatteryLife')
    lines = []
    for _, r in s.sort_values(['order', 'dataset']).iterrows():
        name = r.dataset.replace('BatteryLife ', '').replace('_', '\\_')
        src = 'BatteryLife' if r.order else 'benchmark'
        lines.append(f'{name} & {src} & {int(r.cells)} & {int(r.cycles):,} & {r.r_median:.3f} & '
                     f'[{r.r_q25:.3f}, {r.r_q75:.3f}] \\\\')
    write('proxy_corr.tex', '\n'.join(lines) + '\n')


def table_partial4():
    '''Partial windows on the four benchmark datasets (XJTU/TJU from results/partial, HUST/MIT from results/partial_hm).'''
    r = pd.concat([pd.read_csv(f) for f in ('results/partial/partial_vs_gbmw_prefix100.csv',
                                            'results/partial_hm/partial_vs_gbmw_prefix100.csv') if os.path.exists(f)])
    names = {'dq': 'Charge in window ($\\Delta Q$), GB', 'wcnn': 'CNN, random windows',
             'wtrans': 'Transformer, random windows', 'gbmh': 'GB with history'}
    lines = []
    for ds in ('XJTU', 'TJU', 'HUST', 'MIT'):
        for m in ('dq', 'wcnn', 'wtrans', 'gbmh'):
            g = r[(r.dataset == ds) & (r.model == m)]
            if g.empty:
                continue
            worse, better = int((g.lo > 1).sum()), int((g.hi < 1).sum())
            lines.append(f'{ds} & {names[m]} & {worse} & {len(g) - worse - better} & {better} & '
                         f'{g.ratio.min():.2f}--{g.ratio.max():.2f} \\\\')
    write('partial.tex', '\n'.join(lines) + '\n')


STITCH = 'results/stitch3'
STITCH_FALLBACK = 'results/stitch2'      # same seeds and simulation; used for scenarios not yet rerun with the EMA memory


def stitch_files(pattern):
    import glob
    files = {os.path.basename(f): f for f in glob.glob(os.path.join(STITCH_FALLBACK, pattern))}
    files.update({os.path.basename(f): f for f in glob.glob(os.path.join(STITCH, pattern))})
    return sorted(files.values())
SCEN = [('random', 'Random window, 0.1--0.3 V'), ('narrow', 'Narrow window, 0.05--0.15 V'),
        ('topup', 'Charge to full from a random start'), ('sparse', 'Random window in 30\\% of cycles'),
        ('noisy', 'Random window with sensor noise')]


def stitch_battery():
    import sys
    import shutil
    import tempfile
    sys.path.insert(0, 'pcdvn')
    from stitch_analysis import battery_rmse
    tmp = tempfile.mkdtemp()
    for f in stitch_files('*.npz'):
        os.symlink(os.path.abspath(f), os.path.join(tmp, os.path.basename(f)))
    out = battery_rmse(tmp)
    shutil.rmtree(tmp)
    return out


def table_stitch():
    '''Per scenario: battery-level ratio of the stitched estimators to each control, Wilcoxon over test batteries x
    seeds (Holm over the table), groups (of 16) where the stitched estimator has the lower mean battery RMSE.'''
    import numpy as np
    from scipy.stats import wilcoxon
    br = stitch_battery()
    cells, pvals = [], []
    for sc, label in SCEN:
        s = br[br.scenario == sc]
        if s.empty:
            continue
        best = 'stitch-ema' if sc == 'noisy' and 'stitch-ema' in s and s['stitch-ema'].notna().any() else 'stitch'
        row = [label, f'{1000 * s.groupby("group")[best].mean().median():.2f}']
        for ref in ('current', 'hist', 'hist5'):
            g = s.groupby('group')[[best, ref]].mean()
            row.append((s[best].mean() / s[ref].mean(), int((g[best] < g[ref]).sum()), len(g)))
            pvals.append(wilcoxon(s[best], s[ref]).pvalue)
        cells.append((row, best))
    q = iter(holm(pvals))
    lines = []
    for row, best in cells:
        txt = [row[0] + (' (EMA memory)' if best == 'stitch-ema' else ''), row[1]]
        for ratio, won, n in row[2:]:
            txt.append(f'{ratio:.2f}{stars(next(q))} ({won}/{n})')
        lines.append(' & '.join(txt) + ' \\\\')
    write('stitch.tex', '\n'.join(lines) + '\n')


def table_stitch_groups():
    '''Mean RMSE (x1e-3, over seeds) per group in the random-window scenario, all training batteries labeled.'''
    import glob
    df = pd.concat([pd.read_csv(f) for f in stitch_files('*-random-*.csv')])
    full = df[(df.subset == 'all') & (df.n_labeled == df.groupby('group').n_labeled.transform('max'))]
    t = full.groupby(['group', 'method']).RMSE.mean().unstack() * 1000
    lines = []
    for g in t.index:
        r = t.loc[g]
        name = g.replace('bl:', '').replace('_', '\\_').replace(':', '-')
        vals = [r.get(m, float('nan')) for m in ('current', 'hist', 'hist5', 'stitch', 'stitch-ema', 'stitch-lin')]
        b = min(v for v in vals[:5] if v == v)
        lines.append(name + ' & ' + ' & '.join('--' if v != v else (f'\\textbf{{{v:.2f}}}' if v == b else f'{v:.2f}')
                                               for v in vals) + ' \\\\')
    write('stitch_groups.tex', '\n'.join(lines) + '\n')


def table_stitch_scarce():
    '''Mean RMSE (x1e-3) over groups, draws and seeds by number of labeled training batteries.'''
    import glob
    import numpy as np
    df = pd.concat([pd.read_csv(f) for f in stitch_files('*.csv')])
    df = df[df.subset == 'all'].copy()
    df['nl'] = np.where(df.n_labeled == df.groupby('group').n_labeled.transform('max'), 'all', df.n_labeled.astype(str))
    lines = []
    for sc, label in SCEN:
        s = df[df.scenario == sc]
        if s.empty:
            continue
        t = s.groupby(['nl', 'method']).RMSE.mean().unstack() * 1000
        for i, nl in enumerate(['2', '4', '8', 'all']):
            r = t.loc[nl]
            vals = [r[m] for m in ('current', 'hist', 'stitch', 'stitch-lin')]
            b = min(vals)
            lines.append((label if i == 0 else '') + f' & {nl} & ' +
                         ' & '.join((f'\\textbf{{{v:.2f}}}' if v == b else f'{v:.2f}') for v in vals) + ' \\\\')
        lines.append('\\addlinespace')
    write('stitch_scarce.tex', '\n'.join(lines[:-1]) + '\n')


def table_pretrain():
    '''Charge-curve completion pretraining and its controls: mean RMSE (x1e-3) over the 7 benchmark groups, 12
    windows and draws, by number of labeled training batteries.'''
    import sys
    import numpy as np
    sys.path.insert(0, 'pcdvn')
    from fewshot_analysis import rows
    r = pd.concat([rows('results/fewshot_a_merged'), rows('results/fewshot_b_merged')])
    r = r[r.metric == 'RMSE']
    r['nl'] = np.where(r.n >= r.groupby('group').n.transform('max'), 'all', r.n.astype(str))
    t = r.groupby(['nl', 'method']).value.mean().unstack() * 1000
    spec = [('gbmw', 'GB on the window (reference)'), ('scratch', 'Network, labels only'),
            ('tssl', 'Network, completion on target curves'), ('ccp-ft', 'Network, pretrained (CCP) + fine-tuned'),
            ('ccp-probe', 'Pretrained embedding, ridge probe'), ('rand-gb', 'GB + features of a random network'),
            ('tgt-gb', 'GB + features, target-only pretraining'), ('ccp-gb', 'GB + features, CCP pretraining')]
    cols = ['1', '2', '4', '8', 'all']
    lines = []
    for m, label in spec:
        if m not in t:
            continue
        lines.append(label + ' & ' + ' & '.join(f'{t.loc[c, m]:.2f}' for c in cols) + ' \\\\')
    write('pretrain.tex', '\n'.join(lines) + '\n')


if __name__ == '__main__':
    if os.path.exists('results/proxy_corr.csv'):
        table_proxy_corr()
    if os.path.isdir('results/partial_hm'):
        table_partial4()
    if os.path.isdir(STITCH):
        table_stitch()
        table_stitch_scarce()
        if stitch_files('*-random-*.csv'):
            table_stitch_groups()
    if os.path.isdir('results/fewshot_b_merged'):
        table_pretrain()
    print('proxy / stitch / pretraining tables written')


# ------------------------------------------------------------------ Vietnamese versions of the new tables (labels translated)
VI_LABELS = {
    'Random window, 0.1--0.3 V': 'Cửa sổ ngẫu nhiên 0,1--0,3 V',
    'Narrow window, 0.05--0.15 V': 'Cửa sổ hẹp 0,05--0,15 V',
    'Charge to full from a random start': 'Sạc tới đầy từ điểm bất kỳ',
    'Random window in 30\\% of cycles': 'Cửa sổ ngẫu nhiên ở 30\\% chu kỳ',
    'Random window with sensor noise (EMA memory)': 'Có nhiễu cảm biến (bộ nhớ EMA)',
    'Random window with sensor noise': 'Có nhiễu cảm biến',
    'GB on the window (reference)': 'GB trên cửa sổ (tham chiếu)',
    'Network, labels only': 'Mạng, chỉ học từ nhãn',
    'Network, completion on target curves': 'Mạng, hoàn thiện đường cong trên dữ liệu đích',
    'Network, pretrained (CCP) + fine-tuned': 'Mạng tiền huấn luyện (CCP) + tinh chỉnh',
    'Pretrained embedding, ridge probe': 'Embedding tiền huấn luyện + ridge',
    'GB + features of a random network': 'GB + đặc trưng từ mạng ngẫu nhiên',
    'GB + features, target-only pretraining': 'GB + đặc trưng, tiền huấn luyện chỉ trên đích',
    'GB + features, CCP pretraining': 'GB + đặc trưng, tiền huấn luyện CCP',
    'benchmark': 'benchmark',
}


def vi_copy(name):
    import re
    src = open(os.path.join(OUT, name)).read()
    for en, vi in sorted(VI_LABELS.items(), key=lambda kv: -len(kv[0])):
        src = src.replace(en, vi)
    src = re.sub(r'(?<=\d),(?=\d{3}\b)', '\\,', src)    # thousands separator -> thin space
    src = re.sub(r'(?<=\d)\.(?=\d)', '{,}', src)          # decimal comma
    src = re.sub(r'\[([^\]]*?), ', r'[\1; ', src)           # interval [a; b]
    write('vi_' + name, src)


if __name__ == '__main__':
    for n in ('proxy_corr.tex', 'stitch.tex', 'stitch_scarce.tex', 'pretrain.tex'):
        if os.path.exists(os.path.join(OUT, n)):
            vi_copy(n)
    print('Vietnamese tables written')


def table_stitch_nasa():
    '''Real partial charges (NASA randomized usage, leave-one-cell-out; one Kaggle run with all estimators): mean RMSE
    (x1e-3) over held-out cells and ratios of the rest-anchored stitched estimator to its controls.'''
    from scipy.stats import wilcoxon
    root = 'results/stitch_nasa_ocv' if os.path.isdir('results/stitch_nasa_ocv') else 'results/stitch_nasa'
    lines = []
    names = {'topup': 'Charge to full, 2 A (24 cells)', 'walk': 'Random walk, 0.75--4.5 A (4 cells)'}
    for g in ('topup', 'walk'):
        f = os.path.join(root, f'{g}.csv')
        if not os.path.exists(f):
            continue
        t = pd.read_csv(f).pivot_table(index='cell', columns='method', values='RMSE')
        cells = [names[g]] + [f'{1000 * t[m].mean():.1f}' for m in ('thr', 'current', 'hist', 'stitch-ir', 'ocv')]
        for a, ref in (('ocv', 'current'), ('ocv', 'hist'), ('ocv+R', 'current+R')):
            p = wilcoxon(t[a], t[ref]).pvalue if len(t) > 5 else float('nan')
            cells.append(f"{t[a].mean() / t[ref].mean():.2f}{stars(p) if p == p else ''} "
                         f"({int((t[a] < t[ref]).sum())}/{len(t)})")
        lines.append(' & '.join(cells) + ' \\\\')
    write('stitch_nasa.tex', '\n'.join(lines) + '\n')


def table_stitch_theory():
    '''Per scenario (medians over the 16 groups): memory age, fade rate, bias of the stitched charge and its
    prediction fade x age, and the stitched / history-average error ratio.'''
    import glob
    th = pd.read_csv('results/stitch_theory/theory.csv')
    if 'error' in th:
        th = th[th.error.isna()]
    th['group'] = th.group.str.replace(':', '-')
    g = th.groupby(['group', 'scenario']).agg(age=('age_sim', 'mean'), fade=('fade_per_cycle', 'mean'),
                                             bias=('bias', 'mean'), pred=('bias_pred', 'mean')).reset_index()
    df = pd.concat([pd.read_csv(f) for f in stitch_files('*.csv')])
    full = df[(df.subset == 'all') & (df.n_labeled == df.groupby('group').n_labeled.transform('max'))]
    t = full.groupby(['group', 'scenario', 'method']).RMSE.mean().unstack().reset_index()
    t['group'] = t.group.str.replace(':', '-')
    t['ratio_h'] = t['stitch'] / t['hist']
    m = g.merge(t[['group', 'scenario', 'ratio_h']], on=['group', 'scenario'])
    lines = []
    for sc, label in SCEN:
        s = m[m.scenario == sc]
        if s.empty:
            continue
        lines.append(f'{label} & {s.age.median():.1f} & {1e4 * s.fade.median():.1f} & {100 * s.bias.median():.2f} & '
                     f'{100 * s.pred.median():.2f} & {s.ratio_h.median():.2f} \\\\')
    write('stitch_theory.tex', '\n'.join(lines) + '\n')


if __name__ == '__main__' and os.path.isdir('results/stitch_nasa'):
    table_stitch_nasa()
    if os.path.exists('results/stitch_theory/theory.csv'):
        table_stitch_theory()
    print('NASA stitching table written')


# ------------------------------------------------------------------ v2 tables for the paper-1 review (2026-11-10)
# New files only (paper/tables/v2_*.tex); existing tables are not touched. Notes: research_notes/paper1/analysis_v2.md.
# Run only these:  python -c "import runpy; runpy.run_path('paper/tables.py')['tables_v2']()"
def _gm(x):
    import numpy as np
    return float(np.exp(np.log(np.asarray(x, dtype=float)).mean()))


def _gm_ci(x, reps=10000, seed=0):
    '''Percentile bootstrap (over groups) 95% interval of the geometric-mean ratio.'''
    import numpy as np
    lx = np.log(np.asarray(x, dtype=float))
    rng = np.random.default_rng(seed)
    b = np.exp(lx[rng.integers(0, len(lx), (reps, len(lx)))].mean(1))
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def _sign_p(wins, n):
    from scipy.stats import binomtest
    return float(binomtest(int(wins), int(n), 0.5).pvalue) if n else float('nan')


def stitch_group_frame(root=None):
    '''Group-level unit of the simulated stitching runs (as pre-registered for kstitch, GRAYBOX_NOTES 19): bRMSE (mean
    battery RMSE over the test batteries), all training batteries labeled, mean over the 3 seeds.'''
    import glob
    files = sorted(glob.glob(os.path.join(root, '*.csv'))) if root else stitch_files('*.csv')
    df = pd.concat([pd.read_csv(f) for f in files if 'svd' not in f])
    full = df[(df.subset == 'all') & (df.n_labeled == df.groupby('group').n_labeled.transform('max'))]
    return full.groupby(['scenario', 'group', 'method']).bRMSE.mean().unstack('method')


def table_v2_stitch_group():
    '''Simulated stitching re-aggregated at group level (review item 8). Per scenario, BOTH memories (latest observation
    and EMA, no per-scenario choice): median group bRMSE (x1e-3) and, against each control, the geometric mean over the
    16 groups of the per-group ratio, groups won, two-sided sign test over groups (Holm over the table).'''
    tab = stitch_group_frame()
    rows, pvals, csv = [], [], []
    for sc, label in SCEN:
        if sc not in tab.index.get_level_values(0):
            continue
        t = tab.loc[sc]
        for mem, mname in (('stitch', 'latest'), ('stitch-ema', 'EMA')):
            cells = [label, mname, f'{1000 * t[mem].median():.2f}']
            for ref in ('current', 'hist', 'hist5'):
                r = t[mem] / t[ref]
                won, n = int((r < 1).sum()), int((r != 1).sum())
                p = _sign_p(won, n)
                lo, hi = _gm_ci(r)
                cells.append((_gm(r), won, len(r)))
                pvals.append(p)
                csv.append({'scenario': sc, 'memory': mem, 'ref': ref, 'gm_ratio': _gm(r), 'ci_lo': lo, 'ci_hi': hi,
                            'median_ratio': float(r.median()), 'wins': won, 'groups': len(r), 'p_sign': p})
            rows.append(cells)
    q = iter(holm(pvals))
    lines = ['% scenario & memory & median group bRMSE x1e-3 & vs current & vs hist & vs hist5: geometric-mean ratio '
             'over groups (groups won / 16); stars: two-sided sign test over groups, Holm over the table']
    for i, cells in enumerate(rows):
        txt = [cells[0] if i % 2 == 0 else '', cells[1], cells[2]]
        for gm, won, n in cells[3:]:
            txt.append(f'{gm:.2f}{stars(next(q))} ({won}/{n})')
        lines.append(' & '.join(txt) + ' \\\\')
    out = pd.DataFrame(csv)
    out['p_holm'] = holm(list(out.p_sign))
    os.makedirs('results/v2', exist_ok=True)
    out.to_csv('results/v2/stitch_group.csv', index=False)
    write('v2_stitch_group.tex', '\n'.join(lines) + '\n')
    return out


def table_v2_kscalar():
    '''Scalar Kalman capacity filter (kscalar, Zheng 2019 / Lai 2021 style: every partial charge -> capacity estimate,
    scalar KF with a fade trend, GB on current window + filtered capacity) against the stitched estimators, from the
    kstitch runs (results/kstitch; same simulated charges as results/stitch3). Unit = group (bRMSE, mean over seeds);
    geometric-mean ratio over the 16 groups (groups where the row estimator beats kscalar); stars: sign test over groups,
    Holm over the table. kstitch itself was NO-GO overall (GRAYBOX_NOTES 19) and is shown for reference only.'''
    tab = stitch_group_frame('results/kstitch')
    rows, pvals, csv = [], [], []
    ests = [('hist', 'History average (10 charges)'), ('stitch', 'Stitched, latest observation'),
            ('stitch-ema', 'Stitched, EMA'), ('kstitch', 'Curve-state Kalman (kstitch, NO-GO)')]
    for sc, label in SCEN:
        if sc not in tab.index.get_level_values(0):
            continue
        t = tab.loc[sc]
        cells = [label, f'{1000 * t.kscalar.median():.2f}']
        for m, _ in ests:
            r = t[m] / t.kscalar
            won = int((r < 1).sum())
            p = _sign_p(won, int((r != 1).sum()))
            lo, hi = _gm_ci(r)
            cells.append((_gm(r), won, len(r)))
            pvals.append(p)
            csv.append({'scenario': sc, 'estimator': m, 'gm_ratio_vs_kscalar': _gm(r), 'ci_lo': lo, 'ci_hi': hi,
                        'wins': won, 'groups': len(r), 'p_sign': p,
                        'median_bRMSE': float(t[m].median()), 'median_bRMSE_kscalar': float(t.kscalar.median())})
        rows.append(cells)
    q = iter(holm(pvals))
    lines = ['% scenario & median group bRMSE of kscalar x1e-3 & ratio to kscalar of: ' +
             ' & '.join(n for _, n in ests) + ' (geometric mean over groups, groups better than kscalar / 16; '
             'stars: sign test over groups, Holm)']
    for cells in rows:
        txt = cells[:2] + [f'{gm:.2f}{stars(next(q))} ({won}/{n})' for gm, won, n in cells[2:]]
        lines.append(' & '.join(txt) + ' \\\\')
    out = pd.DataFrame(csv)
    out['p_holm'] = holm(list(out.p_sign))
    os.makedirs('results/v2', exist_ok=True)
    out.to_csv('results/v2/kscalar.csv', index=False)
    write('v2_kscalar.tex', '\n'.join(lines) + '\n')
    return out


def table_v2_proxy_detrend(root='results/proxy_detrend'):
    '''Label proxy vs comparators (review item 12), per dataset: median [IQR] over cells of r(grid charge, SOH),
    r(-cycle index, SOH), r of first differences, r of residuals from a per-cell cubic trend in the cycle index; share
    of cells where the grid charge correlates more with SOH than the cycle index does (pcdvn/proxy_detrend.py).'''
    if not os.path.exists(os.path.join(root, 'summary.csv')):
        root = 'results/proxy_detrend_bench'
    s = pd.read_csv(os.path.join(root, 'summary.csv'))
    s['order'] = s.dataset.str.startswith('BatteryLife')
    lines = ['% dataset & source & cells & r(Q_grid, SOH) & r(-cycle, SOH) & r(dQ, dSOH) first differences & '
             'r after cubic detrending & share of cells r(Q) > r(cycle); median [q25, q75] over cells']
    for _, r in s.sort_values(['order', 'dataset']).iterrows():
        name = r.dataset.replace('BatteryLife ', '').replace('_', '\\_')
        src = 'BatteryLife' if r.order else 'benchmark'
        cells = [name, src, str(int(r.cells))]
        for k in ('r_q', 'r_cyc', 'r_diff', 'r_res'):
            cells.append(f"{r[k + '_median']:.2f} [{r[k + '_q25']:.2f}, {r[k + '_q75']:.2f}]")
        cells.append(f'{r.frac_q_gt_cyc:.2f}')
        lines.append(' & '.join(cells) + ' \\\\')
    write('v2_proxy_detrend.tex', '\n'.join(lines) + '\n')


def table_v2_stitch_nasa(root='results/stitch_nasa_v2', mode='fold'):
    '''NASA re-analysis (pcdvn/stitch_nasa_v2.py). v2_stitch_nasa.tex: per group, label SD, mean RMSE (x1e-3) over
    held-out cells of the mean predictor and the main-text estimators, grids from training cells only (mode "fold");
    v2_stitch_nasa_full.tex: the same for every estimator (supplement).
    v2_stitch_nasa_tests.tex: paired comparisons over cells (ratio of means, wins, sign and Wilcoxon p).
    v2_stitch_nasa_walk.tex: per-cell RMSE of the 4 walk cells.'''
    import numpy as np
    if not os.path.isdir(root):
        return
    sfx = '' if mode == 'fold' else f'_{mode}'          # group mode (transductive grids, as in the paper) for attribution
    lab = pd.read_csv(os.path.join(root, 'labels.csv')).set_index(['group', 'mode'])
    # v2_stitch_nasa.tex (main text): reduced column set; v2_stitch_nasa_full.tex (supplement): every estimator.
    # stitch-lin (two-coefficient map of the stitched total) is undefined at references where the memory does not
    # yet cover the grid (the same holds for dqdocv-lin and ocv-lin); its RMSE is over the defined references.
    main_cols = ['mean', 'thr', 'current', 'hist', 'hist-w', 'hist-w+pairs', 'stitch', 'stitch-ir', 'stitch-lin', 'ocv']
    cols = ['mean', 'thr', 'current', 'hist', 'hist-w', 'hist-w+pairs', 'stitch', 'stitch-ir', 'stitch-lin', 'dqdocv',
            'dqdocv-lin', 'ocv', 'ocv-lin']
    names = {'topup': 'Charge to full, 2 A', 'walk': 'Random walk, 0.75--4.5 A'}
    lines = ['% group & cells & label SD (pooled) x1e-3 & ' + ' & '.join(main_cols) + ' (mean RMSE x1e-3 over '
             f'held-out cells; {mode} grids)']
    flines = ['% group & cells & label SD (pooled) x1e-3 & ' + ' & '.join(cols) + ' (mean RMSE x1e-3 over held-out '
              f'cells; {mode} grids)']
    tlines = ['% group & comparison & ratio of means & cells won & sign-test p & Wilcoxon p (over held-out cells)']
    for g in ('topup', 'walk'):
        f = os.path.join(root, f'{g}_{mode}.csv')
        if not os.path.exists(f):
            continue
        t = pd.read_csv(f).pivot_table(index='cell', columns='method', values='RMSE') * 1000
        L = lab.loc[(g, mode)]
        lines.append(f'{names[g]} & {len(t)} & {1000 * L.sd_pooled:.1f} & ' +
                     ' & '.join(f'{t[c].mean():.1f}' if c in t else '--' for c in main_cols) + ' \\\\')
        flines.append(f'{names[g]} & {len(t)} & {1000 * L.sd_pooled:.1f} & ' +
                      ' & '.join(f'{t[c].mean():.1f}' if c in t else '--' for c in cols) + ' \\\\')
        te = pd.read_csv(os.path.join(root, f'{g}_{mode}_tests.csv'))
        for _, r in te.iterrows():
            pw = '--' if not np.isfinite(r.p_wilcoxon) else f'{r.p_wilcoxon:.2g}'
            tlines.append(f'{names[g]} & {r.a} vs {r.ref} & {r.ratio:.2f} & {int(r.wins)}/{int(r.n)} & '
                          f'{r.p_sign:.2g} & {pw} \\\\')
        if g == 'walk':
            wl = ['% cell & ' + ' & '.join(cols) + ' (RMSE x1e-3)']
            for c in t.index:
                wl.append(f'{c} & ' + ' & '.join(f'{t.loc[c, m]:.1f}' if m in t else '--' for m in cols) + ' \\\\')
            write(f'v2_stitch_nasa_walk{sfx}.tex', '\n'.join(wl) + '\n')
    write(f'v2_stitch_nasa{sfx}.tex', '\n'.join(lines) + '\n')
    write(f'v2_stitch_nasa_full{sfx}.tex', '\n'.join(flines) + '\n')
    write(f'v2_stitch_nasa_tests{sfx}.tex', '\n'.join(tlines) + '\n')


def table_v2_kit_stitch(root='results/kit_stitch'):
    """KIT operational charges (pcdvn/kit_stitch.py, pre-registration research_notes/paper1/kit_stitch_prereg.md).
    v2_kit_stitch.tex: geometric mean over conditions of the per-condition ratio [cluster-bootstrap 95% CI over
    conditions], conditions where the numerator is better / conditions; stars: two-sided sign test over conditions
    (uncorrected), per split (S5 5-fold by cell, ST leave-temperature-out, SR leave-rate-out) and stratum.
    v2_kit_errors.tex: median over the 60 conditions of the mean per-cell RMSE (SOH x100) of every estimator, per split."""
    if not os.path.isdir(root):
        return
    r = pd.read_csv(os.path.join(root, 'ratios.csv'))
    rows = [('stitch', 'hist', 'all'), ('stitch', 'hist', 'cyclic'), ('stitch', 'hist', 'profile'),
            ('stitch', 'hist', 'lowvar'), ('stitch', 'current', 'all'), ('stitch', 'kscalar', 'all'),
            ('stitch-ir', 'hist', 'all'), ('hist', 'current', 'all')]
    strata = {'all': 'all (60)', 'cyclic': 'cyclic (48)', 'profile': 'profile (12)', 'lowvar': 'least-varying windows (20)'}
    lines = ['% comparison & conditions & S5 & ST & SR: geometric-mean ratio [95% CI] wins/conditions; stars: sign test']
    for num, den, st in rows:
        cells = [f'{num} / {den}', strata[st]]
        for sp in ('S5', 'ST', 'SR'):
            x = r[(r.split == sp) & (r.num == num) & (r.den == den) & (r.stratum == st)].iloc[0]
            cells.append(f'{x.ratio:.2f} [{x.lo:.2f}, {x.hi:.2f}] {int(x.better)}/{int(x.n_cond)}{stars(x.sign_p)}')
        lines.append(' & '.join(cells) + ' \\\\')
    write('v2_kit_stitch.tex', '\n'.join(lines) + '\n')
    c = pd.read_csv(os.path.join(root, 'conditions.csv'))
    meths = ['mean', 'thr', 'carry', 'current', 'hist', 'kscalar', 'stitch', 'stitch-ir']
    el = ['% split & ' + ' & '.join(meths) + ' (median over conditions of the mean per-cell RMSE, SOH x100)']
    for sp, name in (('S5', '5-fold by cell'), ('ST', 'leave-temperature-out'), ('SR', 'leave-rate-out')):
        t = c[c.split == sp]
        el.append(name + ' & ' + ' & '.join(f'{t[m].median():.2f}' for m in meths) + ' \\\\')
    write('v2_kit_errors.tex', '\n'.join(el) + '\n')


def tables_v2():
    table_v2_stitch_group()
    if os.path.isdir('results/kstitch'):
        table_v2_kscalar()
    if os.path.isdir('results/proxy_detrend') or os.path.isdir('results/proxy_detrend_bench'):
        table_v2_proxy_detrend()
    table_v2_stitch_nasa()
    table_v2_stitch_nasa(mode='group')
    table_v2_kit_stitch()
    table_v2_rwth()
    print('v2 tables written')



def table_v2_rwth(root='results/rwth_stitch'):
    """Home storage field data (pcdvn/rwth_stitch.py, pre-registration research_notes/paper1/rwth_stitch_prereg.md).
    v2_rwth.tex: mean over systems of the per-system RMSE (pp of the first-test capacity) per set, with 'no fade'
    (prediction 1, the scale of the labels; computed here from predictions.csv, not part of the pre-specification).
    v2_rwth_ratios.tex: the pre-specified ratios (geometric mean over systems [bootstrap CI], wins, sign test).
    v2_rwth_systems.tex: per-system RMSE."""
    if not os.path.isdir(root):
        return
    s = pd.read_csv(os.path.join(root, 'systems_rmse.csv'))
    p = pd.read_csv(os.path.join(root, 'predictions.csv'))
    nf = p.assign(e=(1 - p.y) ** 2).groupby(['set', 'sid']).e.mean().pow(0.5).mul(100).rename('rmse').reset_index()
    s = pd.concat([s, nf.assign(method='nofade')])
    w = s.pivot_table(index=['set', 'sid'], columns='method', values='rmse')
    n = p.groupby(['set', 'sid']).size()
    meths = ['nofade', 'carry', 'time', 'thr', 'current', 'hist', 'hist-w', 'stitch', 'stitch-ir', 'kscalar',
             'stitch-lin', 'hist-w-lin']
    names = {'P': 'LMO/NMC (primary)', 'L': 'LFP (secondary)'}
    lines = ['% set & systems & tests & ' + ' & '.join(meths) + ' (mean over systems of per-system RMSE, pp)']
    for st in ('P', 'L'):
        t = w.loc[st]
        lines.append(f'{names[st]} & {len(t)} & {int(n.loc[st].sum())} & '
                     + ' & '.join(f'{t[m].mean():.1f}' for m in meths) + ' \\\\')
    write('v2_rwth.tex', '\n'.join(lines) + '\n')
    sl = ['% set & system & tests & ' + ' & '.join(meths)]
    for (st, sid), r in w.iterrows():
        sl.append(f'{st} & {sid} & {int(n.loc[(st, sid)])} & '
                  + ' & '.join('--' if pd.isna(r[m]) else f'{r[m]:.1f}' for m in meths) + ' \\\\')
    write('v2_rwth_systems.tex', '\n'.join(sl) + '\n')
    r = pd.read_csv(os.path.join(root, 'ratios.csv'))
    rl = ['% set & comparison & systems & tests & ratio [95% CI] & wins & sign p & Wilcoxon p']
    for _, x in r.iterrows():
        rl.append(f'{x.set} & {x.num} / {x.den} & {int(x.n_sys)} & {int(x.n_samples)} & {x.ratio:.2f} '
                  f'[{x.lo:.2f}, {x.hi:.2f}] & {int(x.better)}/{int(x.n_sys)} & {x.sign_p:.3f} & {x.wilcoxon_p:.3f} \\\\')
    write('v2_rwth_ratios.tex', '\n'.join(rl) + '\n')


if __name__ == '__main__':
    tables_v2()
