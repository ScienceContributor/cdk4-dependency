"""Figure: test-set performance of regression models with patient-group bootstrap 95% intervals."""
import sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from figs_common import *

X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl')
te, br = pd.Index(sp['test']), pd.Index(sp['breast'])
P = pd.read_pickle(W + 'preds_regression.pkl')
order = ['Training mean', 'Lineage mean', 'CDK4-only linear regression', 'Genomic elastic net', 'Four-gene elastic net',
         'Genomic + four-gene elastic net', '5,000-gene lasso', 'Genomic + 5,000-gene lasso']
label = {'Training mean': 'Training mean', 'Lineage mean': 'Lineage mean', 'CDK4-only linear regression': 'CDK4 only',
         'Genomic elastic net': 'Genomic (CN + mutations)', 'Four-gene elastic net': 'Four-gene EN',
         'Genomic + four-gene elastic net': 'Genomic + four-gene EN', '5,000-gene lasso': '5,000-gene lasso',
         'Genomic + 5,000-gene lasso': 'Genomic + 5,000-gene lasso'}
cls = {'Training mean': GRAY, 'Lineage mean': GRAY, 'CDK4-only linear regression': BLUE, 'Genomic elastic net': ORANGE,
       'Four-gene elastic net': BLUE, 'Genomic + four-gene elastic net': AQUA, '5,000-gene lasso': BLUE,
       'Genomic + 5,000-gene lasso': AQUA}

try:
    ci = pd.read_pickle(W + 'ci_regression.pkl')
except FileNotFoundError:
    rows = []
    for mod in order:
        for sname, ids in [('test', te), ('breast', br)]:
            pt = metrics(y[ids], P.loc[ids, mod])
            c = boot_ci(y[ids].values, P.loc[ids, mod].values, m.loc[ids, 'PatientID'].values)
            for k in ['R2', 'RMSE', 'rho', 'AP']:
                rows.append({'model': mod, 'set': sname, 'metric': k, 'value': pt[k], 'lo': c[k][0], 'hi': c[k][1]})
    ci = pd.DataFrame(rows)
    ci.to_pickle(W + 'ci_regression.pkl')

fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
sets = [('test', 'test 1 (new patients)'), ('breast', 'test 2 (breast)')]
mets = [('R2', 'R²'), ('AP', 'AP')]
ypos = np.arange(len(order))[::-1]
k = 0
for mk, mlab in mets:
    for sk, slab in sets:
        ax = axes[k]
        d = ci[(ci.set == sk) & (ci.metric == mk)].set_index('model').loc[order]
        ax.hlines(ypos, d.lo, d.hi, color=[cls[o] for o in order], lw=1.4)
        ax.scatter(d.value, ypos, s=26, color=[cls[o] for o in order], edgecolor='white', linewidth=0.8, zorder=3)
        if mk == 'AP':
            base = (y[te if sk == 'test' else br] < DEP_THRESH).mean()
            ax.axvline(base, color=MID, lw=0.7, ls=(0, (3, 2)))
            ax.set_xlim(0.55, 1.0)
        else:
            ax.axvline(0, color=MID, lw=0.7, ls=(0, (3, 2)))
            ax.set_xlim(-0.8 if sk == 'breast' else -0.15, 0.5)
        ax.set_title(f'{"ABCD"[k]}   {mlab}, {slab}', fontsize=7.5, loc='left')
        ax.grid(axis='x', color=LIGHT, lw=0.6); ax.set_axisbelow(True)
        k += 1
axes[0].set_yticks(ypos); axes[0].set_yticklabels([label[o] for o in order])
for ax in axes:
    ax.tick_params(axis='y', length=0)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', ls='-', color=c, label=l, markersize=5) for c, l in
     [(GRAY, 'Baseline'), (BLUE, 'Expression'), (ORANGE, 'Genomic'), (AQUA, 'Genomic + expression')]]
h.append(Line2D([], [], ls=(0, (3, 2)), color=MID, label='Zero / constant prediction'))
fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.55, -0.08))
fig.tight_layout(w_pad=0.8)
fig.savefig('figs/fig_regression.pdf'); fig.savefig('figs/fig_regression.png', dpi=200)
print(ci[ci.metric.isin(['R2', 'RMSE', 'AP'])].round(3).to_string())
