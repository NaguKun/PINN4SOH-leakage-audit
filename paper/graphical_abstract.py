'''
Graphical abstract (Energy Reports: at least 1328 x 531 px, readable at that size): (1) a full charge measures the
label, (2) a partial charge sees one window, (3) stitching past windows rebuilds the curve -> SOH.
Run from the repository root: python paper/graphical_abstract.py -> paper/figs/graphical_abstract.{png,pdf}
'''
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

BLUE, ORANGE, AQUA, INK, MUTED = '#2a78d6', '#eb6834', '#1baf7a', '#0b0b0b', '#52514e'
plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42, 'axes.edgecolor': MUTED})
v = np.linspace(3.4, 4.2, 200)
q = lambda s: s * (0.5 * (1 + np.tanh((v - 3.62) / 0.06)) * 0.35 + 0.65 * (v - 3.4) / 0.8)

fig = plt.figure(figsize=(13.3, 4.8), dpi=100)
axes = [fig.add_axes([0.04 + 0.33 * i, 0.17, 0.25, 0.68]) for i in range(3)]
titles = ['1  The full charge is the label', '2  A field charge sees one window', '3  Stitch past windows']
for ax, t in zip(axes, titles):
    ax.set_title(t, loc='left', fontsize=13, color=INK, pad=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel('Voltage', color=MUTED); ax.set_ylabel('Charge Q(V)', color=MUTED)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
ax = axes[0]
for s, c in ((1.0, BLUE), (0.85, ORANGE)):
    ax.plot(v, q(s), color=c, lw=2.2)
ax.annotate('', xy=(4.22, q(0.85)[-1]), xytext=(4.22, q(1.0)[-1]),
            arrowprops=dict(arrowstyle='<->', color=INK, lw=1.2))
ax.text(3.42, 0.93, 'within-cell r = 0.89-1.00\n13 datasets, 852 cells', fontsize=10.5, color=INK, va='top')
ax.text(4.0, q(1.0)[-1] + 0.03, 'new', color=BLUE, fontsize=10.5)
ax.text(4.0, q(0.85)[-1] - 0.11, 'aged', color=ORANGE, fontsize=10.5)
ax.text(4.24, (q(1.0)[-1] + q(0.85)[-1]) / 2, 'SOH', color=INK, fontsize=10.5, va='center')
ax = axes[1]
ax.plot(v, q(0.9), color='#c9c8c4', lw=2)
m = (v > 3.72) & (v < 3.86)
ax.plot(v[m], q(0.9)[m], color=ORANGE, lw=4)
ax.text(3.42, 0.93, 'deep models and pretraining\ndo not beat gradient boosting', fontsize=10.5, color=INK, va='top')
ax = axes[2]
ax.plot(v, q(0.9), color='#c9c8c4', lw=2)
for (a, b), c in zip([(3.45, 3.6), (3.58, 3.75), (3.73, 3.95), (3.92, 4.2)], [AQUA, BLUE, ORANGE, AQUA]):
    m = (v >= a) & (v <= b)
    ax.plot(v[m], q(0.9)[m], color=c, lw=4)
ax.text(3.42, 0.93, 'per-voltage-bin memory\nof recent partial charges', fontsize=10.5, color=INK, va='top')
fig.text(0.04, 0.04, 'Result: SOH error -41 to -61% in 5 simulated field scenarios (16 groups); '
         '-27 to -29% on real partial charges (24 cells)', fontsize=12.5, color=INK)
for x in (0.305, 0.635):
    fig.patches.append(FancyArrowPatch((x, 0.47), (x + 0.04, 0.47), transform=fig.transFigure,
                                       arrowstyle='-|>', mutation_scale=22, color=MUTED, lw=1.5))
fig.savefig('paper/figs/graphical_abstract.png', dpi=150)
fig.savefig('paper/figs/graphical_abstract.pdf')
print('graphical abstract written')
