import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import pandas as pd, numpy as np
from common import *
X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl'); te, br = pd.Index(sp['test']), pd.Index(sp['breast'])
P = pd.read_pickle(W + 'preds_regression.pkl')
ids = te.append(br)
d = pd.DataFrame({'line': m.loc[ids, 'CellLineName'], 'lineage': m.loc[ids, 'OncotreeLineage'],
                  'subtype': m.loc[ids, 'ModelSubtypeFeatures'].fillna(''), 'measured': y[ids], 'predicted': P.loc[ids, '5,000-gene lasso'],
                  'RB1_mut': geno.loc[ids, 'MUT_RB1'], 'set': ['Test 1' if i in te else 'Test 2' for i in ids]})
dep = d[(d.measured < -1.0) & (d.predicted < -0.9)].sort_values('predicted').head(8)
ctl = d[(d.measured > -0.3) & (d.predicted > -0.4)].sort_values('predicted', ascending=False).head(8)
print('agree dependent', ((d.measured < -1.0) & (d.predicted < -0.9)).sum(), 'agree control', ((d.measured > -0.3) & (d.predicted > -0.4)).sum())
print(dep.round(2).to_string()); print(ctl.round(2).to_string())
pd.to_pickle({'dep': dep, 'ctl': ctl}, W + 'candidates.pkl')
