"""How much of the lasso's prediction is lineage identity rather than within-lineage signal?

Two checks on test 1 (new patients):
  1. Share of variance explained by lineage alone (one-way ANOVA R^2), for the measured
     target and for each model's predictions. A model that mostly reads lineage has a
     much more lineage-structured prediction than the target itself.
  2. Spearman correlation after centring both target and prediction within lineage, which
     removes the between-lineage component entirely.
Also reports the lineage mix of the training lines carrying a CDK4 amplification.
"""
import sys, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from common import *

X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl')
tr, te, br = pd.Index(sp['train']), pd.Index(sp['test']), pd.Index(sp['breast'])
P = pd.read_pickle(W + 'preds_regression.pkl')
out = {}


def anova_r2(values, groups):
    """Share of variance of `values` lying between `groups`."""
    v = pd.Series(np.asarray(values, dtype=float), index=groups.index)
    grand = v.mean()
    between = sum(len(g) * (g.mean() - grand) ** 2 for _, g in v.groupby(groups))
    total = ((v - grand) ** 2).sum()
    return float(between / total) if total > 0 else np.nan


def within_centred(values, groups):
    v = pd.Series(np.asarray(values, dtype=float), index=groups.index)
    return v - v.groupby(groups).transform('mean')


lin_te = m.loc[te, 'OncotreeLineage']
models = ['CDK4-only linear regression', 'Four-gene elastic net', '5,000-gene lasso',
          'Genomic + 5,000-gene lasso']

rows = []
rows.append({'series': 'Measured gene effect', 'lineage_R2': anova_r2(y[te], lin_te), 'within_rho': np.nan})
for mod in models:
    if mod not in P.columns:
        continue
    yc = within_centred(y[te], lin_te)
    pc = within_centred(P.loc[te, mod], lin_te)
    rows.append({'series': mod,
                 'lineage_R2': anova_r2(P.loc[te, mod], lin_te),
                 'raw_rho': float(spearmanr(y[te], P.loc[te, mod]).correlation),
                 'within_rho': float(spearmanr(yc, pc).correlation)})
tab = pd.DataFrame(rows).set_index('series')
pd.set_option('display.width', 200)
print('--- Test 1: lineage structure and within-lineage ordering ---')
print(tab.round(3))
out['test1'] = tab.round(4).to_dict(orient='index')

# Largest lineages in test 1, with within-lineage ordering for the lasso
big = lin_te.value_counts()
big = big[big >= 10]
per = []
for lin, n in big.items():
    ids = te[lin_te == lin]
    rho = spearmanr(y[ids], P.loc[ids, '5,000-gene lasso']).correlation
    per.append({'lineage': lin, 'n': int(n), 'rho_lasso': float(rho),
                'frac_dependent': float((y[ids] < DEP_THRESH).mean())})
per = pd.DataFrame(per).set_index('lineage')
print('\n--- Within each large test-1 lineage (lasso) ---')
print(per.round(3))
out['per_lineage_test1'] = per.round(4).to_dict(orient='index')

# Lineage mix of CDK4-amplified training lines (the soft-tissue question)
cn = pd.read_pickle(W + 'cn.pkl').loc[tr]
amp = cn['CDK4'] >= 2.0
mix = m.loc[tr[amp.values], 'OncotreeLineage'].value_counts()
print('\n--- Lineage of CDK4-amplified training lines (n = %d) ---' % int(amp.sum()))
print(mix)
out['amplified_training_lineages'] = {k: int(v) for k, v in mix.items()}
out['n_amplified_training'] = int(amp.sum())

# Does the lineage mean alone order test-1 lines?
lin_mean = y[tr].groupby(m.loc[tr, 'OncotreeLineage']).mean()
pred_lin = pd.Series([lin_mean.get(m.loc[i, 'OncotreeLineage'], y[tr].mean()) for i in te], index=te)
out['lineage_mean_rho_test1'] = float(spearmanr(y[te], pred_lin).correlation)
print('\nLineage-mean baseline rho on test 1:', round(out['lineage_mean_rho_test1'], 3))

json.dump(out, open(W + 'lineage_check.json', 'w'), indent=1)
