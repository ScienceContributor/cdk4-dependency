"""Is the lasso using 12q13-15 genes as a proxy for CDK4 amplification?

If it is, then giving the model CDK4 copy number directly should take weight off the
amplicon genes. This compares the genes selected by the plain 5,000-gene lasso with those
selected once the genomic features (now including CDK4 copy number) are available.
"""
import sys, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *

X, y, m, geno = load()
out = {}

g = pd.read_csv('data/Gene.csv', usecols=['symbol', 'location'], low_memory=False) \
      .drop_duplicates('symbol').set_index('symbol').location

plain = pd.read_pickle(W + 'coef_5000-gene_lasso.pkl')
combo = pd.read_pickle(W + 'coef_Genomic_plus_5000-gene_lasso.pkl')
gcols = list(geno.columns)


def region_mask(index):
    return g.reindex(pd.Index(index)).astype(str).str.match(r'^12q1[345]').fillna(False).values


for label, coef in [('5,000-gene lasso', plain), ('Genomic + 5,000-gene lasso', combo)]:
    genes_only = coef.drop(labels=[c for c in gcols if c in coef.index])
    sel = genes_only[genes_only != 0]
    inreg = region_mask(sel.index)
    rec = {'n_selected_genes': int(len(sel)),
           'region_genes': sorted(sel.index[inreg].tolist()),
           'n_region_genes': int(inreg.sum()),
           'abs_weight_region': float(np.abs(sel[inreg]).sum()),
           'abs_weight_all_genes': float(np.abs(sel).sum())}
    if label.startswith('Genomic'):
        rec['genomic_weights'] = {c: float(coef[c]) for c in gcols if c in coef.index}
    out[label] = rec
    print(f'--- {label} ---')
    print('  genes kept:', rec['n_selected_genes'], '| on 12q13-15:', rec['n_region_genes'], rec['region_genes'])
    print('  summed |weight| on 12q13-15 genes: %.4f of %.4f over all genes'
          % (rec['abs_weight_region'], rec['abs_weight_all_genes']))
    if 'genomic_weights' in rec:
        print('  genomic feature weights:', {k: round(v, 4) for k, v in rec['genomic_weights'].items()})

a = set(out['5,000-gene lasso']['region_genes'])
b = set(out['Genomic + 5,000-gene lasso']['region_genes'])
out['region_dropped_when_CN_available'] = sorted(a - b)
out['region_kept'] = sorted(a & b)
out['region_added'] = sorted(b - a)
print('\n12q13-15 genes dropped once CDK4 copy number is a feature:', out['region_dropped_when_CN_available'])
print('12q13-15 genes kept in both:', out['region_kept'])
print('12q13-15 genes only in the combined model:', out['region_added'])

json.dump(out, open(W + 'amplicon_proxy.json', 'w'), indent=1)
