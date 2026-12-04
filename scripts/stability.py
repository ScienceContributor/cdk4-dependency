import sys, json, warnings
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from common import *

warnings.filterwarnings('ignore', category=ConvergenceWarning)
X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl')
tr = pd.Index(sp['train'])
alpha = json.load(open(W + 'regression_info.json'))['5,000-gene lasso']['alpha']
cols = top_var_genes(X, tr)
groups = m.loc[tr, 'PatientID'].values
ug = np.unique(groups)
idx = {g: np.where(groups == g)[0] for g in ug}
rng = np.random.RandomState(7)
B = 100
counts = pd.Series(0, index=cols, dtype=float)
signs = pd.Series(0, index=cols, dtype=float)
for b in range(B):
    s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])
    ids = tr[s]
    Z = StandardScaler().fit_transform(X.loc[ids, cols])
    mdl = Lasso(alpha=alpha, max_iter=20000).fit(Z, y[ids].values)
    nz = mdl.coef_ != 0
    counts[nz] += 1
    signs += np.sign(mdl.coef_)
    if b % 20 == 0:
        print(b, nz.sum(), flush=True)
freq = counts / B
full = pd.read_pickle(W + 'coef_5000-gene_lasso.pkl')
out = pd.DataFrame({'freq': freq, 'mean_sign': signs / np.maximum(counts, 1), 'full_coef': full.reindex(cols).fillna(0)})
out.to_pickle(W + 'lasso_stability.pkl')
print('selected in full fit', (out.full_coef != 0).sum())
print('freq>=0.8', (out.freq >= 0.8).sum(), 'freq>=0.5', (out.freq >= 0.5).sum())
print(out.sort_values('freq', ascending=False).head(40).round(3).to_string())
