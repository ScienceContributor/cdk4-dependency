"""Figure: what the lasso learned (selection stability, 12q13-15 amplicon) and breast subtype behaviour."""
import sys, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from figs_common import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl')
tr, te, br = pd.Index(sp['train']), pd.Index(sp['test']), pd.Index(sp['breast'])
P = pd.read_pickle(W + 'preds_regression.pkl')
st = pd.read_pickle(W + 'lasso_stability.pkl')
A = json.load(open(W + 'analysis.json'))
cellcycle = {'CDK4', 'CDK6', 'CCND1', 'RB1', 'CCNE1', 'CDKN1C'}
region = set(A['amplicon']['region_genes_selected']) - {'CDK4'}

fig = plt.figure(figsize=(7.0, 2.42))
gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.1], wspace=0.42)

# A: selection frequency
ax = fig.add_subplot(gs[0])
top = st[st.full_coef != 0].sort_values('freq', ascending=False).head(24)[::-1]
col = [BLUE if g in cellcycle else ORANGE if g in region else GRAY for g in top.index]
ax.barh(np.arange(len(top)), top.freq, color=col, height=0.72, edgecolor='white', linewidth=0.6)
ax.set_yticks(np.arange(len(top)))
ax.set_yticklabels([f'{g} {"+" if s > 0 else "−"}' for g, s in zip(top.index, top.full_coef)], fontsize=6.2)
ax.tick_params(axis='y', length=0)
ax.set_xlim(0, 1.5); ax.set_xticks([0, 0.5, 1.0]); ax.set_xlabel('Selection frequency\n(100 bootstrap refits)')
ax.spines['bottom'].set_bounds(0, 1.0)
ax.grid(axis='x', color=LIGHT, lw=0.6); ax.set_axisbelow(True)
ax.set_title('A   Lasso genes', loc='left', fontsize=8)
ax.legend(handles=[Patch(color=BLUE, label='G1/S regulator'), Patch(color=ORANGE, label='12q13–15'), Patch(color=GRAY, label='Other')],
          loc='lower right', bbox_to_anchor=(1.03, -0.01), ncol=1, frameon=False, fontsize=6.0, handlelength=0.9, handletextpad=0.3, borderpad=0.3)

# B: CDK4 copy number vs dependency (training)
ax = fig.add_subplot(gs[1])
cn = pd.read_pickle(W + 'cn.pkl').loc[tr]
amp = cn['CDK4'] >= 2.0
xcn = np.log2(cn['CDK4'] + 1)
ax.scatter(xcn[~amp], y[tr][~amp], s=7, color=GRAY, alpha=0.55, linewidth=0, label=f'Not amplified (n = {int((~amp).sum())})')
ax.scatter(xcn[amp], y[tr][amp], s=16, color=ORANGE, edgecolor='white', linewidth=0.5, label=f'CDK4 amplified (n = {int(amp.sum())})', zorder=3)
ax.axhline(DEP_THRESH, color=MID, lw=0.7, ls=(0, (3, 2)))
ax.set_xlabel('CDK4 copy number, log$_2$(relative CN + 1)'); ax.set_ylabel('CDK4 gene effect (Chronos)')
ax.set_title('B   Training lines', loc='left', fontsize=8)
ax.legend(loc='lower right', frameon=False, fontsize=6.3, handletextpad=0.2, borderaxespad=0.1)
ax.grid(color=LIGHT, lw=0.6); ax.set_axisbelow(True)

# C: breast measured vs predicted
ax = fig.add_subplot(gs[2])
f = m.loc[br, 'ModelSubtypeFeatures'].fillna('')
lum = f.str.contains(r'ER\+') | (f.str.contains('luminal') & ~f.str.contains('TNBC'))
lab = np.where(lum, 'Luminal/ER+', np.where(f.str.contains(r'HER2\+'), 'HER2+', np.where(f.str.contains('TNBC'), 'TNBC', 'Unlabeled')))
pal = {'Luminal/ER+': BLUE, 'HER2+': ORANGE, 'TNBC': AQUA, 'Unlabeled': GRAY}
pr = P.loc[br, '5,000-gene lasso']
lims = (-3.8, 0.6)
ax.plot(lims, lims, color=MID, lw=0.7)
for k2 in ['TNBC', 'HER2+', 'Luminal/ER+', 'Unlabeled']:
    mk = lab == k2
    if mk.sum():
        ax.scatter(pr[mk], y[br][mk], s=16, color=pal[k2], edgecolor='white', linewidth=0.5, label=f'{k2} ({mk.sum()})', zorder=3)
ax.axhline(DEP_THRESH, color=MID, lw=0.7, ls=(0, (3, 2)))
ax.set_xlim(lims); ax.set_ylim(lims[0], 1.05)
ax.set_xlabel('Predicted gene effect (lasso)'); ax.set_ylabel('Measured gene effect')
ax.set_title('C   Breast test lines', loc='left', fontsize=8)
ax.legend(loc='upper left', frameon=False, fontsize=6.3, handletextpad=0.2, borderaxespad=0.1)
ax.grid(color=LIGHT, lw=0.6); ax.set_axisbelow(True)
fig.savefig('figs/fig_interp.pdf'); fig.savefig('figs/fig_interp.png', dpi=200)
print(pd.Series(lab).value_counts())
