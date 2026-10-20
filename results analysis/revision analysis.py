'''
Analyses added for the revision (run from the repository root after merging the revision runs into results/benchmark):
  1. battery-level comparisons with battery-split validation: per-battery RMSE averaged over seeds, bootstrap 95% CI
     over batteries of the ratio of mean battery RMSE, Wilcoxon signed-rank per dataset (Holm over datasets);
  2. validation-based selection of (alpha, beta);
  3. the 2x2 normalization design P0 / P1 / P5 / P2 (cycle scaling x feature scaling);
  4. P2 with and without the per-battery 3-sigma filter.
  python "results analysis/revision analysis.py" results/benchmark
'''
import glob
import os
import re
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu
from statsmodels.stats.multitest import multipletests

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'results/benchmark'
ORDER = ['XJTU-2C', 'XJTU-3C', 'XJTU-R2.5', 'XJTU-R3', 'XJTU-RW', 'XJTU-satellite', 'TJU-0', 'TJU-1', 'TJU-2',
         'HUST', 'MIT']
FOLDER = re.compile(r'^(?P<data>XJTU-[^-]+|TJU-\d|HUST|MIT)-(?P<model>(?:mlp|graybox)(?:-[\w.]+)*)-c_(?P<c>\w+?)-f_(?P<f>\w+)$')
PROTOCOL = {('per_battery', 'per_battery'): 'P0', ('global', 'per_battery'): 'P1', ('global', 'train'): 'P2',
            ('global', 'causal'): 'P3', ('global', 'dual'): 'P4', ('per_battery', 'train'): 'P5'}
VALID = re.compile(r'\[Valid\] epoch:\d+, MSE: ([\d.e-]+)')
TEST = re.compile(r'RMSE: ([\d.e-]+)')
OUT = os.path.join(ROOT, 'revision')


def runs():
    '''One row per run: group, model, protocol, test RMSE, best validation MSE, per-battery RMSE (if saved).'''
    rows = []
    for folder in sorted(os.listdir(ROOT)):
        m = FOLDER.match(folder)
        if m is None:
            continue
        for exp in sorted(glob.glob(os.path.join(ROOT, folder, 'Experiment*'))):
            log = os.path.join(exp, 'logging.txt')
            if not os.path.exists(log):
                continue
            text = open(log).read()
            tests = re.findall(r'\[Test\].*RMSE: ([\d.e-]+)', text)
            valids = [float(v) for v in VALID.findall(text)]
            if not tests or not valids:
                continue
            row = {'group': m['data'], 'model': m['model'], 'protocol': PROTOCOL[(m['c'], m['f'])],
                   'experiment': os.path.basename(exp), 'RMSE': float(tests[-1]), 'best_valid_mse': min(valids)}
            bfile = os.path.join(exp, 'test_battery.npy')
            if os.path.exists(bfile) and os.path.exists(os.path.join(exp, 'pred_label.npy')):
                b = np.load(bfile)
                err2 = (np.load(os.path.join(exp, 'pred_label.npy')).ravel()
                        - np.load(os.path.join(exp, 'true_label.npy')).ravel()) ** 2
                row['battery_rmse'] = {int(i): float(np.sqrt(err2[b == i].mean())) for i in np.unique(b)}
            rows.append(row)
    return pd.DataFrame(rows)


def battery_table(df, model, protocol):
    '''Per-battery RMSE averaged over seeds: Series indexed by (group, battery).'''
    sel = df[(df.model == model) & (df.protocol == protocol) & df.battery_rmse.notna()]
    rows = [{'group': r.group, 'battery': b, 'rmse': v} for r in sel.itertuples() for b, v in r.battery_rmse.items()]
    if not rows:
        return None
    return pd.DataFrame(rows).groupby(['group', 'battery']).rmse.mean()


def bootstrap_ratio(a, b, n=10000, seed=0):
    '''95% CI over batteries of mean(a) / mean(b), resampling batteries (paired).'''
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), (n, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1)
    return a.mean() / b.mean(), np.percentile(r, 2.5), np.percentile(r, 97.5)


def compare(df, name, m_a, p_a, m_b, p_b, lines):
    a, b = battery_table(df, m_a, p_a), battery_table(df, m_b, p_b)
    if a is None or b is None:
        lines.append(f'{name}: missing runs')
        return None
    j = pd.concat([a.rename('a'), b.rename('b')], axis=1).dropna().reset_index()
    j['dataset'] = j.group.str.split('-').str[0]
    out = {'comparison': name}
    r, lo, hi = bootstrap_ratio(j.a, j.b)
    out['all'] = f'{r:.2f} [{lo:.2f}, {hi:.2f}] (n={len(j)}, p={wilcoxon(j.a, j.b).pvalue:.3g})'
    ps, cells = [], {}
    for d in ['XJTU', 'TJU', 'HUST', 'MIT']:
        s = j[j.dataset == d]
        r, lo, hi = bootstrap_ratio(s.a, s.b)
        ps.append(wilcoxon(s.a, s.b).pvalue)
        cells[d] = (r, lo, hi, len(s))
    adj = multipletests(ps, method='holm')[1]
    for (d, (r, lo, hi, n)), q in zip(cells.items(), adj):
        out[d] = f'{r:.2f} [{lo:.2f}, {hi:.2f}] (n={n}, p_Holm={q:.3g})'
    lines.append(out)
    return j


def main():
    os.makedirs(OUT, exist_ok=True)
    df = runs()
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 60)
    print('runs:', len(df), ' with battery predictions:', int(df.battery_rmse.notna().sum()))
    print(df.groupby(['model', 'protocol']).size().to_string())

    # 1. battery-level comparisons with battery-split validation
    lines = []
    compare(df, 'P2 / P0, PINN, battery-split validation', 'mlp-valbat', 'P2', 'mlp-valbat', 'P0', lines)
    compare(df, 'PINN / no physics, P0, battery-split validation', 'mlp-valbat', 'P0', 'mlp-nophys-valbat', 'P0', lines)
    compare(df, 'PINN / no physics, P2, battery-split validation', 'mlp-valbat', 'P2', 'mlp-nophys-valbat', 'P2', lines)
    compare(df, 'P2 no filter / P2, PINN', 'mlp-nofilter', 'P2', 'mlp', 'P2', lines)
    t1 = pd.DataFrame([l for l in lines if isinstance(l, dict)])
    print('\n1. Battery-level ratios (mean battery RMSE), bootstrap 95% CI over batteries\n', t1.to_string(index=False))
    t1.to_csv(os.path.join(OUT, 'battery_level.csv'), index=False)

    # group-level P2/P0 with battery validation versus sample validation (does the validation scheme matter?)
    g = df.groupby(['group', 'model', 'protocol']).RMSE.mean().unstack(['model', 'protocol'])
    cols = [('mlp', 'P0'), ('mlp', 'P2'), ('mlp-valbat', 'P0'), ('mlp-valbat', 'P2')]
    if all(c in g.columns for c in cols):
        v = pd.DataFrame({'P2/P0 sample val': g[('mlp', 'P2')] / g[('mlp', 'P0')],
                          'P2/P0 battery val': g[('mlp-valbat', 'P2')] / g[('mlp-valbat', 'P0')]}).loc[ORDER]
        print('\nP2/P0 under the two validation schemes\n', v.round(2).to_string())
        print('same direction in', int((np.sign(np.log(v.iloc[:, 0])) == np.sign(np.log(v.iloc[:, 1]))).sum()), 'of 11')
        v.to_csv(os.path.join(OUT, 'validation_scheme.csv'))

    # 2. validation-based selection of (alpha, beta), battery-split validation
    cfg = {'mlp-valbat': '0.7/0.2', 'mlp-nophys-valbat': '0/0', 'mlp-a0.1b0.05-valbat': '0.1/0.05',
           'mlp-a2b1-valbat': '2/1'}
    sw = df[df.model.isin(cfg)].copy()
    if sw.model.nunique() == len(cfg):
        sw['config'] = sw.model.map(cfg)
        agg = sw.groupby(['group', 'protocol', 'config']).agg(val=('best_valid_mse', 'mean'), test=('RMSE', 'mean'))
        pick = agg.reset_index().loc[lambda x: x.groupby(['group', 'protocol']).val.idxmin()]
        nophys = agg.xs('0/0', level='config').test
        pick = pick.set_index(['group', 'protocol'])
        pick['test/no-physics'] = pick.test / nophys
        print('\n2. Configuration chosen on validation (alpha/beta) and its test RMSE relative to no physics')
        print(pick.config.groupby(level='protocol').value_counts().to_string())
        print(pick[['config', 'test/no-physics']].round(3).to_string())
        pick.to_csv(os.path.join(OUT, 'alpha_beta_selection.csv'))

    # 3. 2x2 design: cycle scaling (per battery / global) x feature scaling (per battery / train)
    m = df[df.model == 'mlp'].groupby(['group', 'protocol']).RMSE.mean().unstack()
    if {'P0', 'P1', 'P2', 'P5'} <= set(m.columns):
        f = pd.DataFrame({
            'cycle effect (feat per-battery) P1/P0': m.P1 / m.P0,
            'cycle effect (feat train) P2/P5': m.P2 / m.P5,
            'feature effect (cycle per-battery) P5/P0': m.P5 / m.P0,
            'feature effect (cycle global) P2/P1': m.P2 / m.P1,
            'interaction': (m.P2 / m.P5) / (m.P1 / m.P0)}).loc[ORDER]
        print('\n3. 2x2 design (ratios of mean RMSE, MLP-F PINN, sample validation)\n', f.round(2).to_string())
        ps = []
        for d in ORDER:
            sel = lambda p: df[(df.group == d) & (df.model == 'mlp') & (df.protocol == p)].RMSE
            ps.append(mannwhitneyu(sel('P5'), sel('P0')).pvalue)
        f['p_Holm feature effect P5 vs P0'] = multipletests(ps, method='holm')[1]
        f.to_csv(os.path.join(OUT, 'factorial.csv'))
        print(f['p_Holm feature effect P5 vs P0'].round(4).to_string())


if __name__ == '__main__':
    main()
