'''
Figures for the manuscript, from results/benchmark/all_runs.csv (run "results analysis/benchmark summary.py" first).
Run from the repository root: python paper/figures.py  ->  paper/figs/*.pdf
'''
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

RUNS = 'results/benchmark/all_runs.csv'
OUT = 'paper/figs'
# validated categorical palette (dataviz reference, light mode), fixed order; markers are the secondary encoding
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
ORDER = ['XJTU-2C', 'XJTU-3C', 'XJTU-R2.5', 'XJTU-R3', 'XJTU-RW', 'XJTU-satellite',
         'TJU-0', 'TJU-1', 'TJU-2', 'HUST', 'MIT']

plt.rcParams.update({
    'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42,
})


def style(ax, axis='x'):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def ratio_plot(ax, ratios, labels, colors, markers, xlabel):
    y = np.arange(len(ORDER))[::-1]
    ax.axvline(1, color=MUTED, linewidth=0.8, linestyle='--')
    for (key, r), label, c, m in zip(ratios.items(), labels, colors, markers):
        ax.scatter(r.reindex(ORDER).values, y, s=28, color=c, marker=m, label=label, zorder=3,
                   edgecolors='white', linewidths=0.8)
    ax.set_xscale('log')
    ax.set_xlim(0.33, 2.4)
    ax.set_xticks([0.4, 0.5, 0.7, 1, 1.5, 2])
    ax.set_xticklabels(['0.4', '0.5', '0.7', '1', '1.5', '2'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(y)
    ax.set_yticklabels(ORDER)
    ax.set_xlabel(xlabel)
    style(ax)


def fig_protocol(df):
    '''RMSE of P1 and P2 relative to the original protocol P0, MLP-F PINN (as in the original paper).'''
    m = df[df.model == 'mlp'].groupby(['data', 'protocol']).RMSE.mean().unstack()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ratio_plot(ax, {'P1': m.P1 / m.P0, 'P2': m.P2 / m.P0},
               ['P1: cycle index rescaled globally', 'P2: P1 + training-set feature statistics'],
               [BLUE, ORANGE], ['o', 's'], '← better    RMSE relative to protocol P0 (log)    worse →')
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, 1.16), ncol=1)
    fig.savefig(f'{OUT}/protocol_ratio.pdf', bbox_inches='tight')


def fig_ranking(df):
    '''Gray-box / MLP RMSE ratio under P0 and P2: the protocol flips which model looks better.'''
    m = df[df.model.isin(['mlp', 'graybox'])].groupby(['data', 'protocol', 'model']).RMSE.mean().unstack()
    r = (m.graybox / m.mlp).unstack()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    y = np.arange(len(ORDER))[::-1]
    for yi, d in zip(y, ORDER):
        ax.plot([r.loc[d, 'P0'], r.loc[d, 'P2']], [yi, yi], color=GRID, linewidth=2, zorder=1)
    ratio_plot(ax, {'P0': r.P0, 'P2': r.P2}, ['P0 (original)', 'P2 (training-set statistics)'],
               [BLUE, ORANGE], ['o', 's'], '← gray-box better    RMSE ratio (log)    gray-box worse →')
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, 1.12), ncol=2)
    fig.savefig(f'{OUT}/ranking_flip.pdf', bbox_inches='tight')


def fig_identifiability(df):
    '''Learned knee exponent p versus its initialization (gray-box F, protocol P2).'''
    g = df[(df.protocol == 'P2') & df.model.str.startswith('graybox') & ~df.data.str.startswith(('TJU', 'MIT'))].copy()
    init = {'graybox-p2': 2.0, 'graybox-p5': 5.0}
    g['p_init'] = g.apply(lambda r: init.get(r.model, 3.0 if r.data == 'HUST' else 3.5), axis=1)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot([1.5, 5.5], [1.5, 5.5], color=MUTED, linewidth=0.8, linestyle='--', label='learned = initial')
    xjtu = g[g.data.str.startswith('XJTU')]
    hust = g[g.data == 'HUST']
    jitter = np.random.default_rng(0).uniform(-0.08, 0.08, len(xjtu))
    ax.scatter(xjtu.p_init + jitter - 0.1, xjtu.p, s=10, color=BLUE, marker='o', label='XJTU (6 batches)', alpha=0.7,
               edgecolors='none')
    jitter = np.random.default_rng(1).uniform(-0.08, 0.08, len(hust))
    ax.scatter(hust.p_init + jitter + 0.1, hust.p, s=14, color=ORANGE, marker='s', label='HUST', alpha=0.8,
               edgecolors='none')
    ax.set_xlabel('Initial value of the knee exponent p')
    ax.set_ylabel('Learned p (10 runs each)')
    ax.set_xticks([2, 3, 3.5, 5])
    style(ax, 'both')
    ax.legend(loc='upper left')
    fig.savefig(f'{OUT}/p_identifiability.pdf', bbox_inches='tight')


def fig_ablation(df):
    '''MLP-F PINN versus the same network without physics losses (alpha = beta = 0).'''
    if not (df.model == 'mlp-nophys').any():
        return
    m = df[df.model.isin(['mlp', 'mlp-nophys'])].groupby(['data', 'protocol', 'model']).RMSE.mean().unstack()
    r = (m['mlp'] / m['mlp-nophys']).unstack()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ratio_plot(ax, {'P0': r.P0, 'P2': r.P2}, ['P0 (original)', 'P2 (training-set statistics)'],
               [BLUE, ORANGE], ['o', 's'], '← physics helps    PINN / no-physics RMSE (log)    physics hurts →')
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, 1.12), ncol=2)
    fig.savefig(f'{OUT}/physics_ablation.pdf', bbox_inches='tight')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(RUNS)
    fig_protocol(df)
    fig_ranking(df)
    fig_identifiability(df)
    fig_ablation(df)
    print('figures written to', OUT)


# ------------------------------------------------------------------ stitched partial charges
STITCH = 'results/stitch3'


def fig_stitch():
    '''(a) one test battery, random-window scenario: SOH and the estimates from the current window and from the
    stitched memory; (b) per group, battery-level ratio of the stitched estimator to the current-window and the
    last-five-windows controls (random-window scenario, mean over seeds).'''
    import glob
    import sys
    sys.path.insert(0, 'pcdvn')
    from stitch_analysis import battery_rmse
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'width_ratios': [1.15, 1]})
    d = np.load(os.path.join(STITCH, 'TJU-0-random-seed0.npz'))
    n_all = max(int(k.split('|')[0]) for k in d.files if '|' in k)
    b = 0
    m = d['battery'] == b
    t = np.arange(m.sum())
    ax1.plot(t, d['y'][m], color=INK, linewidth=1.4, label='SOH (label)')
    ax1.plot(t, d[f'{n_all}|0|current'][m], color=ORANGE, linewidth=0.7, alpha=0.9, label='GB, current window')
    ax1.plot(t, d[f'{n_all}|0|stitch'][m], color=BLUE, linewidth=0.9, label='GB, stitched memory')
    ax1.set_xlabel('Cycle')
    ax1.set_ylabel('SOH')
    ax1.set_title('(a) TJU-0, one test battery, random windows', fontsize=8, loc='left')
    ax1.legend(loc='lower left', fontsize=7)
    style(ax1, 'y')
    br = battery_rmse(STITCH)
    s = br[br.scenario == 'random'].groupby('group')[['stitch', 'current', 'hist5', 'hist']].mean()
    r_cur, r_h5 = (s.stitch / s.current), (s.stitch / s.hist5)
    order = r_cur.sort_values().index[::-1]
    y = np.arange(len(order))
    ax2.axvline(1, color=MUTED, linewidth=0.8, linestyle='--')
    ax2.scatter(r_cur[order], y, s=26, color=BLUE, marker='o', label='vs current window', zorder=3,
                edgecolors='white', linewidths=0.8)
    ax2.scatter(r_h5[order], y, s=26, color=ORANGE, marker='s', label='vs last five windows', zorder=3,
                edgecolors='white', linewidths=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([g.replace('bl-', '').replace('bl:', '').replace(':', '-') for g in order], fontsize=7)
    ax2.set_xscale('log')
    ax2.set_xlim(0.25, 1.25)
    ax2.set_xticks([0.3, 0.5, 0.7, 1])
    ax2.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel('RMSE ratio, stitched / control (log)')
    ax2.set_title('(b) random windows, 16 groups', fontsize=8, loc='left')
    ax2.legend(loc='upper right', fontsize=7, handletextpad=0.2, borderaxespad=0.2)
    style(ax2, 'x')
    fig.tight_layout()
    fig.savefig(f'{OUT}/stitch.pdf', bbox_inches='tight')
    fig.savefig(f'{OUT}/stitch.png', dpi=160, bbox_inches='tight')


if __name__ == '__main__' and os.path.isdir(STITCH):
    fig_stitch()
    print('stitch figure written')


def fig_stitch_theory():
    '''(a) mean bias of the stitched charge against fade rate x charge-weighted memory age, per group and scenario;
    (b) stitched / history-average error ratio against mean memory age.'''
    import glob
    th = pd.read_csv('results/stitch_theory/theory.csv')
    if 'error' in th:
        th = th[th.error.isna()]
    th['group'] = th.group.str.replace(':', '-')
    g = th.groupby(['group', 'scenario']).agg(age=('age_sim', 'mean'), bias=('bias', 'mean'),
                                             pred=('bias_pred', 'mean')).reset_index()
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(STITCH, '*.csv'))])
    full = df[(df.subset == 'all') & (df.n_labeled == df.groupby('group').n_labeled.transform('max'))]
    t = full.groupby(['group', 'scenario', 'method']).RMSE.mean().unstack().reset_index()
    t['group'] = t.group.str.replace(':', '-')
    t['ratio_h'] = t['stitch'] / t['hist']
    m = g.merge(t[['group', 'scenario', 'ratio_h']], on=['group', 'scenario'])
    colors = {'random': BLUE, 'narrow': ORANGE, 'topup': AQUA, 'sparse': '#8a5cd0', 'noisy': MUTED}
    marks = {'random': 'o', 'narrow': 's', 'topup': '^', 'sparse': 'D', 'noisy': 'v'}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for sc, s in m.groupby('scenario'):
        a1.scatter(100 * s.pred, 100 * s.bias, s=22, color=colors[sc], marker=marks[sc], label=sc, zorder=3,
                   edgecolors='white', linewidths=0.6)
        a2.scatter(s.age, s.ratio_h, s=22, color=colors[sc], marker=marks[sc], zorder=3, edgecolors='white',
                   linewidths=0.6)
    xs = np.linspace(0, 7, 10)
    a1.plot(xs, xs, color=MUTED, lw=0.8, ls='--')
    a1.text(3.1, 3.35, 'bias = fade x age', fontsize=7, color=MUTED, ha='left')
    a1.set_xlim(-0.2, 7)
    a1.set_ylim(-0.8, 3.6)
    off = m[100 * m.pred > 7]
    for _, r in off.iterrows():
        a1.annotate(f'off scale: ({100 * r.pred:.0f}, {100 * r.bias:.1f})', xy=(6.95, min(100 * r.bias, 3.5)),
                    xytext=(4.2, 2.2), fontsize=7, color=MUTED, arrowprops=dict(arrowstyle='->', color=MUTED, lw=0.6))
    a1.set_xlabel('fade rate x memory age (% of nominal)')
    a1.set_ylabel('bias of stitched charge (% of nominal)')
    a1.set_title('(a) staleness bias', fontsize=8, loc='left')
    a1.legend(fontsize=7, loc='upper left')
    a2.axhline(1, color=MUTED, lw=0.8, ls='--')
    a2.set_xscale('log')
    a2.set_xlabel('mean memory age (cycles, log)')
    a2.set_ylabel('RMSE ratio, stitched / history average')
    a2.set_title('(b) gain over history vs memory age', fontsize=8, loc='left')
    a2.set_xticks([5, 10, 20, 40])
    a2.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
    a2.xaxis.set_minor_formatter(NullFormatter())
    for ax in (a1, a2):
        style(ax, 'both')
    fig.tight_layout()
    fig.savefig(f'{OUT}/stitch_theory.pdf', bbox_inches='tight')
    fig.savefig(f'{OUT}/stitch_theory.png', dpi=160, bbox_inches='tight')


if __name__ == '__main__' and os.path.exists('results/stitch_theory/theory.csv'):
    fig_stitch_theory()
    print('stitch theory figure written')
