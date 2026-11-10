'''Schematic of the stitched partial-charge memory (paper/figs/stitch_schematic.pdf). Illustration only: three recorded
CC charge curves of one TJU cell, with hand-picked voltage windows standing in for partial charges; no model is fitted.
  python paper/fig_stitch_schematic.py
'''
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELL = os.path.join(ROOT, 'data/curves/TJU/Dataset_1_NCA_battery/CY25-025_1-#1.npz')
OUT = os.path.join(ROOT, 'paper/figs/stitch_schematic.pdf')

d = np.load(CELL)
v, qv, cyc = d['v_grid'], d['qv'], d['cycle']
rows = [50, 250, 450]                          # shown far apart so that ageing is visible
names = ['$k-2$', '$k-1$', '$k$']
cols = ['#9ecae1', '#4292c6', '#08306b']       # older -> newer
age_cols = {2: cols[0], 1: cols[1], 0: cols[2]}
win = [(3.50, 3.78), (3.66, 3.96), (3.88, 4.12)]   # illustrative windows of the three partial charges

fig = plt.figure(figsize=(7.2, 6.2))
gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.0, 0.75], hspace=0.55)

# (a) successive partial charges on a slowly ageing curve
ax = fig.add_subplot(gs[0])
for r, n, c, (lo, hi) in zip(rows, names, cols, win):
    q = qv[r]
    ax.plot(v, q, color=c, lw=0.8, alpha=0.45)
    m = (v >= lo) & (v <= hi)
    ax.plot(v[m], q[m], color=c, lw=2.6, label=f'charge {n} (cycle {cyc[r]})')
    ax.axvspan(lo, hi, color=c, alpha=0.08, lw=0)
ax.set_xlabel('Voltage (V)')
ax.set_ylabel('$Q(V)$ / nominal')
ax.set_title('(a) Each partial charge exposes a different window of a slowly ageing $Q(V)$ curve', fontsize=9, loc='left')
ax.legend(fontsize=7, frameon=False, loc='upper left')

# (b) per-increment memory after charge k: latest increment, colour = age
ax = fig.add_subplot(gs[1])
dq = np.diff(qv[rows], axis=1)                 # increments of the three charges
vm = 0.5 * (v[1:] + v[:-1])
w = np.diff(v)
mem = np.full(len(vm), np.nan)
age = np.full(len(vm), -1)
for a, (r, (lo, hi)) in zip((2, 1, 0), zip(range(3), win)):
    cov = (v[:-1] >= lo) & (v[1:] <= hi)
    mem[cov] = dq[r][cov]                      # overwrite covered increments, newest last
    age[cov] = a
for a in (2, 1, 0):
    s = age == a
    ax.bar(vm[s], mem[s], width=w[s], color=age_cols[a], edgecolor='none',
           label=f'age {a} (seen in charge {names[2 - a]})')
uns = age < 0
ax.bar(vm[uns], np.nanmax(mem) * np.ones(uns.sum()), width=w[uns], color='none', edgecolor='0.6', hatch='///', lw=0,
       label='not yet seen (missing)')
ax.set_xlim(v[0], v[-1])
ax.set_xlabel('Voltage (V)')
ax.set_ylabel(r'$m_{k,j}=\Delta Q$')
ax.set_title(r'(b) Memory after charge $k$: latest increment $m_{k,j}$ and its age $a_{k,j}$ per grid increment $j$',
             fontsize=9, loc='left')
ax.set_ylim(0, 1.9 * np.nanmax(mem))
ax.legend(fontsize=6.5, frameon=False, ncol=2, loc='upper left', handlelength=1.2, columnspacing=0.8)

# (c) memory -> features -> estimator
ax = fig.add_subplot(gs[2])
ax.set_xlim(0, 10)
ax.set_ylim(0, 2)
ax.axis('off')
ax.set_title('(c) From memory to SOH', fontsize=9, loc='left')
boxes = [(0.1, 'memory $m_{k,j}$, ages $a_{k,j}$\n($2G$ numbers per battery,\n$O(G)$ update per charge)'),
         (3.55, 'features: 16 bin charges,\n16 bin ages, stitched total\n$S_k$ = sum of $m_{k,j}$, current window'),
         (7.0, 'gradient boosting (missing bins\nallowed) or, with two labeled\ncells, stitch-lin: SOH $\\approx\\alpha+\\beta S_k$')]
for x, t in boxes:
    ax.add_patch(FancyBboxPatch((x, 0.25), 2.9, 1.5, boxstyle='round,pad=0.05', fc='#f0f4fa', ec='#4292c6', lw=0.8))
    ax.text(x + 1.45, 1.0, t, ha='center', va='center', fontsize=7.2)
for x in (3.05, 6.5):
    ax.annotate('', xy=(x + 0.45, 1.0), xytext=(x, 1.0), arrowprops=dict(arrowstyle='->', lw=1.0, color='0.3'))

fig.savefig(OUT, bbox_inches='tight')
print('written', OUT)
