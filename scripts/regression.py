import sys, json, warnings
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.exceptions import ConvergenceWarning
from common import *

warnings.filterwarnings('ignore', category=ConvergenceWarning)
X, y, m, geno = load()
tr, te, br = splits(m)
folds = cv_folds(tr, m)
print('train', len(tr), 'test', len(te), 'breast', len(br), 'train groups', m.loc[tr, 'PatientID'].nunique())
print('patient overlap train/test', len(set(m.loc[tr, 'PatientID']) & set(m.loc[te, 'PatientID'])),
      'train/breast', len(set(m.loc[tr, 'PatientID']) & set(m.loc[br, 'PatientID'])))
print('fold sizes', [(len(a), len(b)) for a, b in folds])
for name, ids in [('train', tr), ('test', te), ('breast', br)]:
    print(name, 'median CDK4', round(y[ids].median(), 3), 'frac dependent', round((y[ids] < DEP_THRESH).mean(), 3))

feat = pd.concat([X, geno], axis=1)


def design(cols_fn):
    """cols_fn(train_ids) -> list of feature columns (chosen using training lines only)."""
    def fit(train_ids, alpha, l1):
        cols = cols_fn(train_ids)
        imp = SimpleImputer(strategy='median').fit(feat.loc[train_ids, cols])
        sc = StandardScaler().fit(imp.transform(feat.loc[train_ids, cols]))
        Z = sc.transform(imp.transform(feat.loc[train_ids, cols]))
        mdl = (Lasso(alpha=alpha, max_iter=20000) if l1 == 1.0 else ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=20000))
        mdl.fit(Z, y[train_ids])
        pred = lambda ids: mdl.predict(sc.transform(imp.transform(feat.loc[ids, cols])))
        return pred, mdl, cols
    return fit


def tune(fit, alphas, l1s):
    best, grid = None, []
    for l1 in l1s:
        for a in alphas:
            mses = []
            for ftr, fva in folds:
                pred, _, _ = fit(ftr, a, l1)
                mses.append(np.mean((pred(fva) - y[fva]) ** 2))
            grid.append((l1, a, np.mean(mses)))
            if best is None or np.mean(mses) < best[2]:
                best = (l1, a, np.mean(mses))
    return best, grid


core = lambda ids: CORE4
gcols = list(geno.columns)
specs = {
    'Four-gene elastic net': (design(core), np.logspace(-3, 0, 16), [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]),
    'Genomic elastic net': (design(lambda ids: gcols), np.logspace(-3, 0, 16), [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]),
    'Genomic + four-gene elastic net': (design(lambda ids: gcols + CORE4), np.logspace(-3, 0, 16), [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]),
    '5,000-gene lasso': (design(lambda ids: top_var_genes(X, ids)), np.logspace(-2.5, -0.8, 18), [1.0]),
    'Genomic + 5,000-gene lasso': (design(lambda ids: gcols + top_var_genes(X, ids)), np.logspace(-2.5, -0.8, 18), [1.0]),
}

preds = pd.DataFrame(index=te.append(br))
info = {}
# baselines
mu = y[tr].mean()
preds['Training mean'] = mu
lin_mean = y[tr].groupby(m.loc[tr, 'OncotreeLineage']).mean()
preds['Lineage mean'] = [lin_mean.get(m.loc[i, 'OncotreeLineage'], mu) for i in preds.index]
lr = LinearRegression().fit(X.loc[tr, ['CDK4']], y[tr])
preds['CDK4-only linear regression'] = lr.predict(X.loc[preds.index, ['CDK4']])

for name, (fit, alphas, l1s) in specs.items():
    best, grid = tune(fit, alphas, l1s)
    pred, mdl, cols = fit(tr, best[1], best[0])
    preds[name] = pred(preds.index)
    coef = pd.Series(mdl.coef_, index=cols)
    info[name] = {'l1_ratio': best[0], 'alpha': best[1], 'cv_mse': best[2], 'n_nonzero': int((coef != 0).sum()),
                  'grid': grid}
    coef.to_pickle(W + 'coef_' + name.replace(' ', '_').replace(',', '').replace('+', 'plus') + '.pkl')
    print(f"{name}: l1={best[0]} alpha={best[1]:.4f} cvMSE={best[2]:.4f} nonzero={(coef != 0).sum()}")
    if len(cols) < 20:
        print(coef.round(4).to_dict())

preds.to_pickle(W + 'preds_regression.pkl')
json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'grid'} for k, v in info.items()}, open(W + 'regression_info.json', 'w'), indent=1)
pd.Series({'train': list(tr), 'test': list(te), 'breast': list(br)}).to_pickle(W + 'splits.pkl')

rows = []
for name in preds.columns:
    r = {'model': name}
    for sname, ids in [('test', te), ('breast', br)]:
        mm = metrics(y[ids], preds.loc[ids, name])
        r.update({f'{sname}_{k}': v for k, v in mm.items()})
    rows.append(r)
tab = pd.DataFrame(rows).set_index('model')
tab.to_pickle(W + 'table_regression.pkl')
pd.set_option('display.width', 200)
print(tab.round(3))
