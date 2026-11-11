'''Forest plot of the real-data evaluation (paper/figs/realdata_ratios.pdf): error ratios with 95% intervals.
  python paper/fig_realdata.py [png_preview_path]
Sources (all read from the result CSVs, nothing re-fitted):
  NASA charges to full  results/stitch_nasa_v2/topup_fold.csv  (per-cell RMSE, leave-one-cell-out, fold grids; the
                        point estimate is the ratio of mean RMSE over the 24 cells as in Table 5 / S18; the 95% interval is
                        a percentile bootstrap over cells, seed 0, 10,000 resamples, of that ratio of means)
  KIT                   results/kit_stitch/ratios.csv  split S5, stratum all (geometric mean over 60 conditions,
                        cluster-bootstrap interval over conditions, as in Table 7)
  Home storage          results/rwth_stitch/ratios.csv  set P (geometric mean over systems, bootstrap over systems)
'''
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'paper/figs/realdata_ratios.pdf')
PNG = sys.argv[1] if len(sys.argv) > 1 else '/tmp/realdata_ratios.png'
NB, SEED = 10000, 0


def nasa_rows():
    t = pd.read_csv(os.path.join(ROOT, 'results/stitch_nasa_v2/topup_fold.csv'))
    p = t.pivot_table(index='cell', columns='method', values='RMSE')
    te = pd.read_csv(os.path.join(ROOT, 'results/stitch_nasa_v2/topup_fold_tests.csv')).set_index(['a', 'ref'])
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(p), size=(NB, len(p)))       # same resamples for every comparison
    out = []
    for a, r in [('stitch', 'current'), ('stitch', 'hist'), ('stitch-ir', 'hist')]:
        x, y = p[a].values, p[r].values
        est = x.mean() / y.mean()
        bs = x[idx].mean(1) / y[idx].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        w = int((x < y).sum())
        ref = te.loc[(a, r)]                                 # cross-check with the tabulated test
        assert abs(ref.ratio - est) < 1e-9 and int(ref.wins) == w, (a, r)
        out.append(dict(data='NASA', num=a, den=r, ratio=est, lo=lo, hi=hi, wins=w, n=len(p), unit='cells',
                        gm=float(np.exp(np.log(x / y).mean())), src='topup_fold.csv/_tests.csv'))
    return out


def csv_rows(path, data, sel, unit, extra):
    r = pd.read_csv(os.path.join(ROOT, path))
    for k, v in extra.items():
        r = r[r[k] == v]
    out = []
    for a, b in sel:
        x = r[(r.num == a) & (r.den == b)]
        assert len(x) == 1, (data, a, b)
        x = x.iloc[0]
        n = int(x['n_cond'] if 'n_cond' in x else x['n_sys'])
        out.append(dict(data=data, num=a, den=b, ratio=x.ratio, lo=x.lo, hi=x.hi, wins=int(x.better), n=n,
                        unit=unit, gm=np.nan, src=path.split('/', 1)[1]))
    return out


rows = nasa_rows()
rows += csv_rows('results/kit_stitch/ratios.csv', 'KIT',
                 [('stitch', 'current'), ('stitch', 'hist'), ('stitch-ir', 'hist')], 'conditions',
                 dict(split='S5', stratum='all'))
rows += csv_rows('results/rwth_stitch/ratios.csv', 'Home storage',
                 [('stitch', 'current'), ('stitch', 'hist'), ('stitch', 'hist-w'), ('stitch-ir', 'hist-w-ir')],
                 'systems', dict(set='P'))
df = pd.DataFrame(rows)

PRIMARY = {('KIT', 'stitch', 'hist'), ('Home storage', 'stitch', 'hist-w')}
POSTHOC = {('NASA', 'stitch-ir', 'hist')}
COL = {'NASA': '#0072B2', 'KIT': '#D55E00', 'Home storage': '#009E73'}   # Okabe-Ito
TITLE = {'NASA': 'NASA charges to full, random start (24 cells)',
         'KIT': 'KIT operational charges, 5-fold by cell (60 conditions)',
         'Home storage': 'Home storage field data, LMO/NMC (10 systems)'}
NAME = {'stitch': 'stitch', 'stitch-ir': 'stitch-IR', 'current': 'current', 'hist': 'hist', 'hist-w': 'hist-w',
        'hist-w-ir': 'hist-w-IR'}


def label(r):
    s = f"{NAME[r.num]} / {NAME[r.den]}"
    if (r.data, r.num, r.den) in POSTHOC:
        s += r' $^{\dagger}$'
    return s


# vertical layout: header row, then comparisons, gap between groups
y, ypos, ylab, heads = 0.0, [], [], []
for d in ['NASA', 'KIT', 'Home storage']:
    heads.append((y, d))
    y -= 1.0
    for i in df.index[df.data == d]:
        ypos.append((i, y))
        y -= 1.0
    y -= 0.45
ypos = dict(ypos)

fig, ax = plt.subplots(figsize=(7.2, 4.1))
ax.axvline(1, color='0.25', lw=0.9, zorder=1)
ax.axvspan(0.1, 1, color='0.5', alpha=0.07, lw=0, zorder=0)
for i, r in df.iterrows():
    yy, c = ypos[i], COL[r.data]
    prim = (r.data, r.num, r.den) in PRIMARY
    ax.plot([r.lo, r.hi], [yy, yy], color=c, lw=1.6 if prim else 1.2, solid_capstyle='butt', zorder=2)
    if prim:
        ax.plot(r.ratio, yy, 'D', ms=7, mfc=c, mec='k', mew=0.8, zorder=3)
    else:
        ax.plot(r.ratio, yy, 'o', ms=5, mfc='white', mec=c, mew=1.4, zorder=3)
ax.set_xscale('log')
ax.set_xlim(0.14, 4.2)
ax.set_ylim(y + 0.55, 0.75)
ticks = [0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3]
ax.set_xticks(ticks)
ax.set_xticklabels([str(t) for t in ticks], fontsize=7.5)
ax.minorticks_off()
ax.set_yticks([ypos[i] for i in df.index])
ax.set_yticklabels([label(r) for _, r in df.iterrows()], fontsize=7.8)
ax.tick_params(axis='y', length=0)
ax.tick_params(axis='x', labelsize=7.5)
for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
ax.set_xlabel('Error ratio (first estimator / second); below 1 favours the first', fontsize=8)
for yy, d in heads:
    ax.text(-0.58, yy, TITLE[d], transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=8,
            fontweight='bold', color=COL[d], clip_on=False)
# wins column (axes-fraction x, data y)
ax.text(1.015, 0.75, 'better in', transform=ax.get_yaxis_transform(), ha='left', va='bottom', fontsize=7, color='0.3')
for i, r in df.iterrows():
    ax.text(1.015, ypos[i], f'{r.wins}/{r.n}', transform=ax.get_yaxis_transform(), ha='left', va='center',
            fontsize=7.8, fontweight='bold' if (r.data, r.num, r.den) in PRIMARY else 'normal')
# legend
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='D', ls='', ms=6, mfc='0.6', mec='k', label='pre-specified primary'),
     Line2D([], [], marker='o', ls='', ms=5, mfc='white', mec='0.35', mew=1.3, label='other comparison')]
ax.legend(handles=h, fontsize=7, frameon=False, loc='upper right', bbox_to_anchor=(1.0, 0.99), handletextpad=0.3)
fig.subplots_adjust(left=0.33, right=0.90, top=0.97, bottom=0.12)
fig.savefig(OUT)
fig.savefig(PNG, dpi=150)

pd.set_option('display.width', 200)
t = df.assign(ci=lambda d: d.apply(lambda r: f'[{r.lo:.3f}, {r.hi:.3f}]', axis=1),
              primary=[(r.data, r.num, r.den) in PRIMARY for _, r in df.iterrows()])
print(t[['data', 'num', 'den', 'ratio', 'ci', 'wins', 'n', 'unit', 'primary', 'gm', 'src']].to_string(
    float_format=lambda v: f'{v:.3f}'))
print('wrote', OUT, PNG)
