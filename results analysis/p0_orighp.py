'''
P0 with the original per-dataset hyperparameters (pre-registration: research_notes/paper1/p0_orighp_prereg.md).
Merges the all_runs.csv of the Kaggle kernels pinn4soh-p0orig-*, compares with the published runs
(results/benchmark/all_runs.csv, model mlp) and the cycle-index probe (results/benchmark/leakage_probe.csv),
evaluates H1/H2 and the secondary checks, writes results/p0_orighp/{runs,table,checks}.csv and summary.md.
Run from the repository root: python "results analysis/p0_orighp.py" <dir with all_runs.csv> [<dir> ...]
'''
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

OUT = 'results/p0_orighp'
ORDER = ['XJTU-2C', 'XJTU-3C', 'XJTU-R2.5', 'XJTU-R3', 'XJTU-RW', 'XJTU-satellite', 'TJU-0', 'TJU-1', 'TJU-2', 'HUST', 'MIT']
HP = {'XJTU': (256, 20, 1e-3, 0.7, 0.2), 'TJU': (512, 20, 1e-3, 1, 0.05),
      'HUST': (512, 20, 5e-4, 0.5, 0.2), 'MIT': (512, 10, 1e-3, 1, 0.02)}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main(dirs):
    new = pd.concat([pd.read_csv(os.path.join(d, 'all_runs.csv')) for d in dirs], ignore_index=True)
    new = new[(new.model == 'mlp') & new.protocol.isin(['P0', 'P1', 'P2'])]
    old = pd.read_csv('results/benchmark/all_runs.csv')
    old = old[(old.model == 'mlp') & old.protocol.isin(['P0', 'P1', 'P2'])]
    probe = pd.read_csv('results/benchmark/leakage_probe.csv')
    probe = probe[(probe.protocol == 'P0') & (probe.input == 't only')].set_index('data').RMSE
    probe2 = pd.read_csv('results/benchmark/leakage_probe.csv')
    probe2 = probe2[(probe2.protocol == 'P2') & (probe2.input == 't only')].set_index('data').RMSE
    os.makedirs(OUT, exist_ok=True)
    new.to_csv(os.path.join(OUT, 'runs.csv'), index=False)

    rows = []
    for g in ORDER:
        r = {'group': g}
        nn, oo = new[new.data == g], old[old.data == g]
        r['n_runs'] = int(nn.groupby('protocol').size().min()) if len(nn) else 0
        for p in ['P0', 'P1', 'P2']:
            a = nn[nn.protocol == p].RMSE.values * 1e3
            b = oo[oo.protocol == p].RMSE.values * 1e3
            r[f'{p}_mean'], r[f'{p}_std'] = (a.mean(), a.std(ddof=1)) if len(a) else (np.nan, np.nan)
            r[f'{p}_ref'] = b.mean()
        for p in ['P1', 'P2']:
            r[f'{p}/P0'] = r[f'{p}_mean'] / r['P0_mean']
            r[f'{p}/P0_ref'] = r[f'{p}_ref'] / r['P0_ref']
            a = nn[nn.protocol == p].RMSE.values
            b = nn[nn.protocol == 'P0'].RMSE.values
            r[f'{p}_p'] = mannwhitneyu(a, b, alternative='two-sided').pvalue if len(a) and len(b) else np.nan
        r['probe_t_P0'] = probe[g] * 1e3
        r['probe_t_P2'] = probe2[g] * 1e3
        r['probe<=PINN'] = r['probe_t_P0'] <= r['P0_mean']
        r['probe<=PINN_ref'] = r['probe_t_P0'] <= r['P0_ref']
        r['probe_gap'] = r['probe_t_P0'] / r['P0_mean']
        r['P0/P0_ref'] = r['P0_mean'] / r['P0_ref']
        rows.append(r)
    t = pd.DataFrame(rows)
    for p in ['P1', 'P2']:
        t[f'{p}_p_holm'] = holm(t[f'{p}_p'].values)
    t.to_csv(os.path.join(OUT, 'table.csv'), index=False)

    sg = lambda x: np.sign(np.log(x))
    c = {}
    c['H1_sign_P1/P0_agree'] = int((sg(t['P1/P0']) == sg(t['P1/P0_ref'])).sum())
    non_mit = t.group != 'MIT'
    c['S5_sign_P1/P0_agree_excl_MIT'] = int((sg(t['P1/P0']) == sg(t['P1/P0_ref']))[non_mit].sum())
    c['H2_probe<=PINN_new_P0'] = int(t['probe<=PINN'].sum())
    c['ref_probe<=PINN_published_P0'] = int(t['probe<=PINN_ref'].sum())
    c['S1_sign_P2/P0_agree'] = int((sg(t['P2/P0']) == sg(t['P2/P0_ref'])).sum())
    big = t[(t['P2/P0_ref'] > 1.5) | (t['P2/P0_ref'] < 1 / 1.5)]
    ok = (sg(big['P2/P0']) == sg(big['P2/P0_ref'])) & ((big['P2/P0'] / big['P2/P0_ref']).between(1 / 1.5, 1.5))
    c['S2_large_effect_groups_ok'] = f'{int(ok.sum())}/{len(big)} ({", ".join(big.group[ok])})'
    c['S3_P2/P0_range_new'] = f'{t["P2/P0"].min():.2f}-{t["P2/P0"].max():.2f}'
    c['S3_P1/P0_range_new'] = f'{t["P1/P0"].min():.2f}-{t["P1/P0"].max():.2f}'
    c['S3_spearman_log_P2/P0'] = float(spearmanr(np.log(t['P2/P0']), np.log(t['P2/P0_ref'])).statistic)
    c['S3_spearman_log_P1/P0'] = float(spearmanr(np.log(t['P1/P0']), np.log(t['P1/P0_ref'])).statistic)
    c['S4_P2vsP0_significant_holm05'] = int((t['P2_p_holm'] < 0.05).sum())
    c['S4_P1vsP0_significant_holm05'] = int((t['P1_p_holm'] < 0.05).sum())
    c['S7_probe_within7pct_but_not_beating'] = ', '.join(t.group[(~t['probe<=PINN']) & (t.probe_gap <= 1.07)])
    c['probe_P2_worse_than_P0 (groups)'] = int((t.probe_t_P2 > t.probe_t_P0).sum())
    c['H1_pass(>=9)'] = c['H1_sign_P1/P0_agree'] >= 9
    c['H2_pass(>=5)'] = c['H2_probe<=PINN_new_P0'] >= 5
    c['verdict'] = {2: 'HOLDS', 1: 'PARTIAL', 0: 'DOES NOT HOLD'}[int(c['H1_pass(>=9)']) + int(c['H2_pass(>=5)'])]
    pd.Series(c).to_csv(os.path.join(OUT, 'checks.csv'), header=['value'])

    pd.set_option('display.width', 250)
    print(t[['group', 'n_runs', 'P0_mean', 'P1_mean', 'P2_mean', 'P1/P0', 'P2/P0', 'P1/P0_ref', 'P2/P0_ref',
             'P1_p_holm', 'P2_p_holm', 'probe_t_P0', 'probe<=PINN', 'P0_ref', 'P0/P0_ref']].round(3).to_string(index=False))
    for k, v in c.items():
        print(f'{k}: {v}')

    # table-ready LaTeX rows (same layout as paper/tables/protocol.tex)
    def star(p):
        return '$^{**}$' if p < 0.01 else '$^{*}$' if p < 0.05 else ''
    with open(os.path.join(OUT, 'protocol_orighp.tex'), 'w') as f:
        for _, r in t.iterrows():
            f.write(f"{r.group} & {r.P0_mean:.2f} $\\pm$ {r.P0_std:.2f} & {r.P1_mean:.2f} $\\pm$ {r.P1_std:.2f}{star(r.P1_p_holm)} & "
                    f"{r.P2_mean:.2f} $\\pm$ {r.P2_std:.2f}{star(r.P2_p_holm)} & {r['P2/P0']:.2f} \\\\\n")


if __name__ == '__main__':
    main(sys.argv[1:])
