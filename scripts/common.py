"""Shared data loading, splits, and metrics for the CDK4 dependency project."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import average_precision_score, r2_score, mean_squared_error
from scipy.stats import spearmanr

W = 'work/'
SEED = 0
DEP_THRESH = -0.5
CORE4 = ['CDK4', 'CDK6', 'CCNE1', 'RB1']
N_VAR = 4996  # top-variance genes added to the four core genes -> 5,000 features


def load():
    expr = pd.read_pickle(W + 'expr_raw.pkl')
    ge = pd.read_pickle(W + 'ge.pkl')
    model = pd.read_pickle(W + 'model.pkl').set_index('ModelID')
    sym = expr.columns.str.extract(r'^(.*) \((.*)\)$')
    dup = sym[1].duplicated(keep=False).values
    expr = expr.loc[:, ~dup]
    expr.columns = sym[0][~dup].values
    ids = expr.index.intersection(ge.index).intersection(model.index)
    m = model.loc[ids]
    m = m[m.OncotreePrimaryDisease != 'Non-Cancerous']
    ids = m.index.sort_values()
    m = m.loc[ids]
    X = expr.loc[ids]
    y = ge.loc[ids, 'CDK4']
    cn = pd.read_pickle(W + 'cn.pkl').loc[ids]
    dam = pd.read_pickle(W + 'dam.pkl').loc[ids]
    geno = pd.DataFrame({
        'CN_CDK4': np.log2(cn['CDK4'] + 1),
        'CN_CCND1': np.log2(cn['CCND1'] + 1),
        'CN_RB1': np.log2(cn['RB1'] + 1),
        'CN_CDKN2A': np.log2(cn['CDKN2A'] + 1),
        'MUT_RB1': (dam['RB1'] > 0).astype(float),
        'MUT_CDKN2A': (dam['CDKN2A'] > 0).astype(float),
    }, index=ids)
    return X, y, m, geno


def splits(m):
    """Breast held out; 20% of remaining patient groups held out; rest trains."""
    breast = m.index[m.OncotreeLineage == 'Breast']
    rest = m.index[m.OncotreeLineage != 'Breast']
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(gss.split(rest, groups=m.loc[rest, 'PatientID']))
    return rest[tr], rest[te], breast


def cv_folds(train_ids, m, k=3):
    gkf = GroupKFold(n_splits=k)
    groups = m.loc[train_ids, 'PatientID'].values
    # shuffle group order deterministically so folds are not alphabetical by patient
    rng = np.random.RandomState(SEED)
    ug = np.unique(groups)
    perm = dict(zip(ug, rng.permutation(len(ug))))
    g2 = np.array([perm[g] for g in groups])
    return [(train_ids[a], train_ids[b]) for a, b in gkf.split(train_ids, groups=g2)]


def top_var_genes(X, ids, n=N_VAR, core=CORE4):
    v = X.loc[ids].drop(columns=core).var(axis=0)
    return list(core) + list(v.sort_values(ascending=False).index[:n])


def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    out = {'R2': r2_score(y, p), 'RMSE': np.sqrt(mean_squared_error(y, p))}
    out['rho'] = np.nan if np.allclose(p, p[0]) else spearmanr(y, p).correlation
    out['AP'] = average_precision_score((y < DEP_THRESH).astype(int), -p)
    return out


def boot_diff(y, pa, pb, groups, B=2000, seed=1):
    """Paired patient-group bootstrap of metric(a) - metric(b). Returns dict metric -> (mean, lo, hi)."""
    rng = np.random.RandomState(seed)
    y = np.asarray(y); pa = np.asarray(pa); pb = np.asarray(pb); groups = np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    res = {k: [] for k in ['R2', 'RMSE', 'rho', 'AP']}
    for _ in range(B):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])
        if (y[s] < DEP_THRESH).all() or (y[s] >= DEP_THRESH).all():
            continue
        ma, mb = metrics(y[s], pa[s]), metrics(y[s], pb[s])
        for k in res:
            res[k].append(ma[k] - mb[k])
    full_a, full_b = metrics(y, pa), metrics(y, pb)
    # point estimate = difference on the full test set; interval = bootstrap percentiles
    return {k: (full_a[k] - full_b[k], np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in res.items()}


def boot_ci(y, p, groups, B=2000, seed=1):
    rng = np.random.RandomState(seed)
    y = np.asarray(y); p = np.asarray(p); groups = np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    res = {k: [] for k in ['R2', 'RMSE', 'rho', 'AP']}
    for _ in range(B):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)])
        if (y[s] < DEP_THRESH).all() or (y[s] >= DEP_THRESH).all():
            continue
        mm = metrics(y[s], p[s])
        for k in res:
            res[k].append(mm[k])
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in res.items()}
