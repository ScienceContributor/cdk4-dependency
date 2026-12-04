import sys, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import spearmanr, hypergeom, mannwhitneyu
from common import *

X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl')
tr, te, br = pd.Index(sp['train']), pd.Index(sp['test']), pd.Index(sp['breast'])
P = pd.read_pickle(W + 'preds_regression.pkl')
out = {}

# ---- paired bootstrap comparisons (regression) ----
comps = [('5,000-gene lasso', 'Four-gene elastic net'),
         ('Genomic + four-gene elastic net', 'Four-gene elastic net'),
         ('Genomic + 5,000-gene lasso', '5,000-gene lasso'),
         ('Genomic elastic net', 'Training mean'),
         ('Four-gene elastic net', 'CDK4-only linear regression')]
out['boot'] = {}
for a, b in comps:
    for sname, ids in [('test', te), ('breast', br)]:
        r = boot_diff(y[ids].values, P.loc[ids, a].values, P.loc[ids, b].values, m.loc[ids, 'PatientID'].values)
        out['boot'][f'{a} | {b} | {sname}'] = r
        print(f'{a} minus {b} [{sname}]: dRMSE {r["RMSE"][0]:.3f} ({r["RMSE"][1]:.3f}, {r["RMSE"][2]:.3f}); dAP {r["AP"][0]:.3f} ({r["AP"][1]:.3f}, {r["AP"][2]:.3f}); dR2 {r["R2"][0]:.3f} ({r["R2"][1]:.3f}, {r["R2"][2]:.3f})')

# ---- 12q13-15 amplicon ----
g = pd.read_csv('data/Gene.csv', usecols=['symbol', 'location'], low_memory=False).drop_duplicates('symbol').set_index('symbol').location
st = pd.read_pickle(W + 'lasso_stability.pkl')
cand = st.index
inreg = g.reindex(cand).astype(str).str.match(r'^12q1[345]')
sel = st.full_coef != 0
k = int((inreg & sel).sum()); K = int(inreg.sum()); n = int(sel.sum()); N = len(cand)
pval = hypergeom.sf(k - 1, N, K, n)
out['amplicon'] = {'selected_in_region': k, 'candidates_in_region': K, 'n_selected': n, 'n_candidates': N, 'p_hyper': pval,
                   'region_genes_selected': list(st.index[inreg & sel])}
print('12q13-15:', k, 'of', n, 'selected vs', K, 'of', N, 'candidates; hypergeometric p =', pval)
cn = pd.read_pickle(W + 'cn.pkl').loc[tr]
cn4 = np.log2(cn['CDK4'] + 1)
for gname in ['CDK4', 'TSPAN31', 'MARCHF9', 'GLI1', 'MDM2', 'STAT6', 'PFKM']:
    r = spearmanr(cn4, X.loc[tr, gname]).correlation
    out['amplicon'][f'rho_CN_CDK4_vs_expr_{gname}'] = r
    print(f'  rho(CDK4 copy number, {gname} expression) = {r:.2f}')
amp = cn['CDK4'] >= 2.0  # relative copy number at least double the sample ploidy
out['amplicon']['n_amp_train'] = int(amp.sum())
out['amplicon']['median_dep_amp'] = float(y[tr][amp].median())
out['amplicon']['median_dep_nonamp'] = float(y[tr][~amp].median())
out['amplicon']['p_mwu'] = float(mannwhitneyu(y[tr][amp], y[tr][~amp]).pvalue)
out['amplicon']['amp_lineages'] = m.loc[tr][amp.values].OncotreeLineage.value_counts().head(5).to_dict()
print('CDK4 amplified (rel CN>=2) training lines:', int(amp.sum()), 'median dep', y[tr][amp].median(), 'vs', y[tr][~amp].median(),
      'p', out['amplicon']['p_mwu'], out['amplicon']['amp_lineages'])
r = spearmanr(cn4, y[tr]).correlation
out['amplicon']['rho_CN_CDK4_vs_dep'] = r
print('rho(CDK4 copy number, CDK4 dependency) =', round(r, 3))
# does adding region genes explain? correlation of amplicon-gene score with residual
# ---- breast subtypes ----
feat = m.loc[br, 'ModelSubtypeFeatures'].fillna('')
lum = feat.str.contains(r'ER\+') | (feat.str.contains('luminal') & ~feat.str.contains('TNBC'))
subs = {'Luminal/ER+': lum, 'HER2+': feat.str.contains(r'HER2\+'), 'TNBC': feat.str.contains('TNBC'),
        'HER2+ non-luminal': feat.str.contains(r'HER2\+') & ~lum}
rows = []
for sname, mask in subs.items():
    ids = br[mask.values]
    yy = y[ids]
    rows.append({'subtype': sname, 'n': len(ids), 'n_dependent': int((yy < DEP_THRESH).sum()),
                 'median_measured': float(yy.median()),
                 'median_pred_lasso': float(P.loc[ids, '5,000-gene lasso'].median()),
                 'rmse_lasso': float(np.sqrt(np.mean((P.loc[ids, '5,000-gene lasso'] - yy) ** 2))),
                 'rmse_4gene': float(np.sqrt(np.mean((P.loc[ids, 'Four-gene elastic net'] - yy) ** 2)))})
bt = pd.DataFrame(rows)
print(bt.round(3).to_string())
out['breast_subtypes'] = rows
out['breast_overall'] = {'n': len(br), 'n_dependent': int((y[br] < DEP_THRESH).sum())}
out['test_overall'] = {'n': len(te), 'n_dependent': int((y[te] < DEP_THRESH).sum())}
out['train_overall'] = {'n': len(tr), 'n_dependent': int((y[tr] < DEP_THRESH).sum()), 'median': float(y[tr].median())}
out['medians'] = {'train': float(y[tr].median()), 'test': float(y[te].median()), 'breast': float(y[br].median())}
json.dump(out, open(W + 'analysis.json', 'w'), indent=1, default=float)
