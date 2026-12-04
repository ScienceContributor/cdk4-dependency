"""Larger-font figures for the presentation slides."""
import sys, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from figs_common import *
plt.rcParams.update({'font.size': 15, 'axes.titlesize': 16, 'axes.labelsize': 15, 'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 13})
X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl')
tr, te, br = pd.Index(sp['train']), pd.Index(sp['test']), pd.Index(sp['breast'])
S = 'slides/'

# slide 1: distribution of CDK4 gene effect
fig, ax = plt.subplots(figsize=(6.4, 4.2))
bins = np.round(np.arange(-3.8, 0.61, 0.1), 2)
cnt, edges = np.histogram(y.values, bins=bins)
ax.bar(edges[:-1], cnt, width=0.1, align='edge', color=[BLUE if e < DEP_THRESH - 1e-9 else GRAY for e in edges[:-1]], edgecolor='white', linewidth=0.8)
ax.axvline(DEP_THRESH, color=DARK, lw=1.4, ls=(0, (4, 3)))
frac = (y < DEP_THRESH).mean()
ax.text(-3.7, 120, f'Dependent\n(score < −0.5)\n{frac:.0%} of lines', ha='left', va='center', fontsize=15, color=BLUE, fontweight='bold')
ax.text(0.05, 120, f'Not\ndependent\n{1-frac:.0%}', ha='left', va='center', fontsize=15, color=MID, fontweight='bold')
ax.set_xlim(-3.9, 1.0)
ax.set_xlabel('CDK4 knockout effect (Chronos score)'); ax.set_ylabel('Cell lines')
ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
fig.savefig(S + 'slide1_distribution.png', dpi=220); fig.savefig(S + 'slide1_distribution.svg')
print('frac dependent all', round(frac, 3))

# ---------- slide 3: performance summary ----------
G = pd.read_pickle(W + 'graph_final.pkl'); gidx = pd.Index(G['index'])
P = pd.read_pickle(W + 'preds_regression.pkl')
ens = {v: pd.Series(G['preds'][v].mean(0), index=gidx) for v in ['string', 'self', 'shuffled']}
models = [('CDK4 only', lambda ids: P.loc[ids, 'CDK4-only linear regression'], BLUE),
          ('Genomic (CN + mutations)', lambda ids: P.loc[ids, 'Genomic elastic net'], ORANGE),
          ('Four-gene elastic net', lambda ids: P.loc[ids, 'Four-gene elastic net'], BLUE),
          ('5,000-gene lasso', lambda ids: P.loc[ids, '5,000-gene lasso'], BLUE),
          ('Lasso + genomic', lambda ids: P.loc[ids, 'Genomic + 5,000-gene lasso'], AQUA),
          ('Graph: STRING links', lambda ids: ens['string'][ids], BLUE),
          ('Graph: no links', lambda ids: ens['self'][ids], GRAY),
          ('Graph: shuffled links', lambda ids: ens['shuffled'][ids], ORANGE)]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
yp = np.arange(len(models))[::-1]
for ax, (ids, title) in zip(axes, [(te, 'New patients (210 lines)'), (br, 'Breast, unseen lineage (50 lines)')]):
    vals = [metrics(y[ids], f(ids))['R2'] for _, f, _ in models]
    ax.barh(yp, vals, color=[c for _, _, c in models], height=0.64, edgecolor='white', linewidth=1.5)
    for yy, v in zip(yp, vals):
        ax.text(v + (0.01 if v >= 0 else -0.01), yy, f'{v:.2f}'.replace('-', '−'), va='center', ha='left' if v >= 0 else 'right', fontsize=13, color=DARK)
    ax.axvline(0, color=MID, lw=1)
    ax.set_title(title, loc='left', fontsize=16)
    ax.set_xlim(-0.52, 0.42)
    ax.set_xlabel('Variance explained (R²)')
    ax.grid(axis='x', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    ax.axhspan(-0.5, 2.5, color='#f2f2f2', zorder=0)
axes[0].set_yticks(yp); axes[0].set_yticklabels([n for n, _, _ in models])
axes[0].tick_params(axis='y', length=0)
fig.tight_layout(w_pad=2)
fig.savefig(S + 'slide3_performance.png', dpi=200); fig.savefig(S + 'slide3_performance.svg')

# ---------- slide 4: what the lasso learned ----------
st = pd.read_pickle(W + 'lasso_stability.pkl')
A = json.load(open(W + 'analysis.json'))
cellcycle = {'CDK4', 'CDK6', 'CCND1', 'RB1', 'CCNE1', 'CDKN1C'}
region = set(A['amplicon']['region_genes_selected']) - {'CDK4'}
top = st[st.full_coef != 0].sort_values('freq', ascending=False).head(12)[::-1]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={'width_ratios': [1, 1.1]})
ax = axes[0]
ax.barh(np.arange(len(top)), top.freq, color=[BLUE if g in cellcycle else ORANGE if g in region else GRAY for g in top.index], height=0.7, edgecolor='white')
ax.set_yticks(np.arange(len(top))); ax.set_yticklabels(top.index, fontsize=13); ax.tick_params(axis='y', length=0)
ax.set_xlim(0, 1); ax.set_xlabel('How often the lasso picks it')
ax.set_title('Most reliable lasso genes', loc='left')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label='G1/S cell-cycle gene'), Patch(color=ORANGE, label='Next to CDK4 (12q13–15)'), Patch(color=GRAY, label='Other')],
          loc='upper center', bbox_to_anchor=(0.42, -0.17), ncol=3, frameon=False, fontsize=11, handlelength=1, columnspacing=0.8)
ax.grid(axis='x', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
ax = axes[1]
f = m.loc[br, 'ModelSubtypeFeatures'].fillna('')
lum = f.str.contains(r'ER\+') | (f.str.contains('luminal') & ~f.str.contains('TNBC'))
pr = P.loc[br, '5,000-gene lasso']
lims = (-3.8, 0.4)
ax.plot(lims, lims, color=MID, lw=1, label='Perfect prediction')
ax.scatter(pr[~lum], y[br][~lum], s=60, color=GRAY, edgecolor='white', linewidth=0.8, label=f'Other breast lines ({(~lum).sum()})')
ax.scatter(pr[lum], y[br][lum], s=70, color=BLUE, edgecolor='white', linewidth=0.8, label=f'Luminal / ER+ ({lum.sum()})', zorder=3)
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel('Predicted CDK4 effect'); ax.set_ylabel('Measured CDK4 effect')
ax.set_title('Breast: right order, too mild for luminal', loc='left')
ax.legend(loc='lower right', frameon=False, fontsize=12)
ax.grid(color=LIGHT, lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(w_pad=2.5)
fig.savefig(S + 'slide4_biology.png', dpi=200); fig.savefig(S + 'slide4_biology.svg')
