"""Check: dense L2 (ridge) readout on the same 5,000 genes, tuned with the same grouped folds."""
import sys, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from common import *
X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl'); tr, te, br = pd.Index(sp['train']), pd.Index(sp['test']), pd.Index(sp['breast'])
folds = cv_folds(tr, m)
alphas = np.logspace(1, 5, 17)
cv = []
for a in alphas:
    mse = []
    for ftr, fva in folds:
        g = top_var_genes(X, ftr); sc = StandardScaler().fit(X.loc[ftr, g])
        r = Ridge(alpha=a).fit(sc.transform(X.loc[ftr, g]), y[ftr])
        mse.append(np.mean((r.predict(sc.transform(X.loc[fva, g])) - y[fva]) ** 2))
    cv.append(np.mean(mse))
best = alphas[int(np.argmin(cv))]
g = top_var_genes(X, tr); sc = StandardScaler().fit(X.loc[tr, g])
r = Ridge(alpha=best).fit(sc.transform(X.loc[tr, g]), y[tr])
out = {'alpha': float(best), 'cv_mse': float(min(cv))}
for sname, ids in [('test', te), ('breast', br)]:
    out[sname] = metrics(y[ids], r.predict(sc.transform(X.loc[ids, g])))
print(json.dumps(out, indent=1, default=float))
json.dump(out, open(W + 'ridge_check.json', 'w'), default=float)
