"""Appendix EDA figure: CDK4 target distribution by split, and a lineage-coloured PCA of expression."""
import sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from common import *
from figs_common import *

X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl')
tr, te, br = pd.Index(sp['train']), pd.Index(sp['test']), pd.Index(sp['breast'])

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={'width_ratios': [1, 1.25], 'wspace': 0.30})

# ---- A: target distribution by split ----
ax = axes[0]
sets = [('Train (831)', tr, GRAY), ('Test 1: new patients (210)', te, BLUE), ('Test 2: breast (50)', br, ORANGE)]
bins = np.linspace(-3.8, 0.8, 34)
for label, ids, color in sets:
    ax.hist(y[ids], bins=bins, density=True, histtype='step', lw=1.3, color=color,
            label=f'{label}\n{(y[ids] < DEP_THRESH).mean():.0%} dependent')
ax.axvline(DEP_THRESH, color=MID, lw=0.7, ls=(0, (3, 2)))
ax.text(DEP_THRESH - 0.08, ax.get_ylim()[1] * 0.97, 'dependent', ha='right', va='top', fontsize=7.0, color=MID)
ax.set_xlabel('CDK4 gene effect (Chronos)')
ax.set_ylabel('Density')
ax.set_title('A   Target by split', loc='left', fontsize=8)
ax.legend(loc='upper left', frameon=False, fontsize=7.0, handlelength=1.1, handletextpad=0.5, labelspacing=0.6)
ax.grid(color=LIGHT, lw=0.6); ax.set_axisbelow(True)

# ---- B: PCA of expression, coloured by lineage ----
# Genes and PCA are fit on training lines only, then test lines are projected.
cols = top_var_genes(X, tr)
sc = StandardScaler().fit(X.loc[tr, cols])
pca = PCA(n_components=2, random_state=SEED).fit(sc.transform(X.loc[tr, cols]))
ids_all = tr.append(te).append(br)
Z = pd.DataFrame(pca.transform(sc.transform(X.loc[ids_all, cols])), index=ids_all, columns=['PC1', 'PC2'])
var = pca.explained_variance_ratio_ * 100

ax = axes[1]
top_lin = m.loc[tr, 'OncotreeLineage'].value_counts().head(5).index.tolist()
palette = ['#257de0', '#f47230', '#00b894', '#9b59b6', '#e4b429']
ax.scatter(Z.loc[ids_all, 'PC1'], Z.loc[ids_all, 'PC2'], s=5, color=LIGHT, linewidth=0, zorder=1)
for lin, color in zip(top_lin, palette):
    sel = m.index[m.OncotreeLineage == lin].intersection(ids_all)
    ax.scatter(Z.loc[sel, 'PC1'], Z.loc[sel, 'PC2'], s=7, color=color, alpha=0.85, linewidth=0,
               label=f'{lin} ({len(sel)})', zorder=2)
ax.scatter(Z.loc[br, 'PC1'], Z.loc[br, 'PC2'], s=16, facecolor='none', edgecolor=DARK, linewidth=0.6,
           label=f'Breast, test 2 ({len(br)})', zorder=3)
ax.set_xlabel(f'PC1 ({var[0]:.1f}% of variance)')
ax.set_ylabel(f'PC2 ({var[1]:.1f}%)')
ax.set_title('B   Expression PCA by lineage', loc='left', fontsize=8)
ax.legend(loc='best', frameon=False, fontsize=6.8, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
ax.grid(color=LIGHT, lw=0.6); ax.set_axisbelow(True)

fig.savefig('figs/fig_eda.pdf'); fig.savefig('figs/fig_eda.png', dpi=200)

# numbers quoted in the text
print('explained variance %', var.round(2).tolist())
for label, ids, _ in sets:
    print(label, 'n', len(ids), 'median', round(float(y[ids].median()), 3),
          'frac dependent', round(float((y[ids] < DEP_THRESH).mean()), 3))
print('top lineages in training:', m.loc[tr, 'OncotreeLineage'].value_counts().head(5).to_dict())
