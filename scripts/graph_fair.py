"""Give the graph a fairer chance (Prof. Knowles, interim feedback): rerun the graph model and its controls
with (a) a more permissive STRING network (physical links, combined score >= 400 instead of 700) and
(b) a connectivity-aware gene selection (the most variable genes among those with a STRING neighbor).
Training, tuning grid, splits and number of final runs are identical to graph.py.

Usage (from the repository root):
  python scripts/graph_fair.py <tag> <min_score> <genes: var|connected> <variant> [<variant> ...]
  e.g. python scripts/graph_fair.py s400 400 var string shuffled
       python scripts/graph_fair.py conn 700 connected string self shuffled
       python scripts/graph_fair.py s700 700 var string self      (reproduces the original runs)
Writes work/graph_fair_<tag>.pkl (tuning curves, choices, coverage and final predictions).
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import graph as G
from common import *
from sklearn.preprocessing import StandardScaler

tag, min_score, gene_mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
variants = sys.argv[4:]
G.EDGES = G.load_string(min_score)
LINKED_ANY = set(G.EDGES.a) | set(G.EDGES.b)


def connected_var_genes(X, ids, n=N_VAR, core=CORE4, iters=6):
    """Most variable STRING-linked genes, re-filtered up to `iters` times so that each gene links
    to another selected gene (core genes are always kept). The refinement can stop before every
    gene is linked (38 of 5,000 stayed unlinked in the project run); the count is printed."""
    v = X.loc[ids].drop(columns=core).var(axis=0).sort_values(ascending=False)
    pool = [g for g in v.index if g in LINKED_ANY]
    sel = list(core) + pool[:n]
    nb = G.EDGES.groupby('a').b.apply(set).to_dict()
    for b, a in zip(G.EDGES.b, G.EDGES.a):
        nb.setdefault(b, set()).add(a)
    for _ in range(iters):
        S = set(sel)
        keep = [g for g in pool if nb.get(g, set()) & (S - {g})]
        new = list(core) + keep[:n]
        if new == sel:
            break
        sel = new
    S = set(sel)
    n_un = sum(1 for g in sel if g not in core and not (nb.get(g, set()) & (S - {g})))
    if n_un:
        print('connected_var_genes: stopped after', iters, 'passes;', n_un,
              'genes have no link in the selection', flush=True)
    return sel


def prep(X, fit_ids, other_ids):
    genes = top_var_genes(X, fit_ids) if gene_mode == 'var' else connected_var_genes(X, fit_ids)
    sc = StandardScaler().fit(X.loc[fit_ids, genes])
    return genes, sc.transform(X.loc[fit_ids, genes]), [sc.transform(X.loc[o, genes]) for o in other_ids]


X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl')
tr, te, br = pd.Index(sp['train']), pd.Index(sp['test']), pd.Index(sp['breast'])
folds = cv_folds(tr, m)
wds = [3.0, 10.0, 30.0]; EP = 500; LR = 5e-4
out = {'tag': tag, 'min_score': min_score, 'genes': gene_mode, 'variants': variants, 'tune': [], 'coverage': []}

for k, (ftr, fva) in enumerate(folds):
    genes, Ztr, (Zva,) = prep(X, ftr, [fva])
    E = G.gene_edges(genes)
    cov = {'fold': k, 'edges': int(len(E)), 'linked_genes': int(len(set(E.ravel()))), 'n_genes': len(genes)}
    out['coverage'].append(cov); print(tag, 'fold', cov, flush=True)
    for v in variants:
        for wd in wds:
            t = time.time()
            _, curve, ne, _ = G.train(v, genes, Ztr, y[ftr].values, Zva, y[fva].values, lr=LR, wd=wd, epochs=EP, seed=0, shuffle_seed=100 * k)
            out['tune'].append({'fold': k, 'variant': v, 'wd': wd, 'curve': curve})
            print(tag, k, v, wd, 'best val', round(min(curve), 4), 'at', (int(np.argmin(curve)) + 1) * 25, f'{time.time()-t:.0f}s', flush=True)

df = pd.DataFrame(out['tune'])
choice = {}
for v in variants:
    best = None
    for wd in wds:
        mean_curve = np.array([c for c in df[(df.variant == v) & (df.wd == wd)].curve]).mean(0)
        i = int(np.argmin(mean_curve))
        if best is None or mean_curve[i] < best[2]:
            best = (wd, (i + 1) * 25, float(mean_curve[i]))
    choice[v] = best
    print(tag, v, 'chosen wd', best[0], 'epochs', best[1], 'cv mse', round(best[2], 4), flush=True)
out['choice'] = choice

genes, Ztr, (Zte, Zbr) = prep(X, tr, [te, br])
E = G.gene_edges(genes)
out['final_coverage'] = {'edges': int(len(E)), 'linked_genes': int(len(set(E.ravel()))), 'n_genes': len(genes)}
out['final_genes'] = genes
print(tag, 'final graph', out['final_coverage'], flush=True)
n_runs = {'string': 5, 'self': 5, 'shuffled': 10, 'string_sep': 5, 'shuffled_sep': 10}
preds = {}
for v in variants:
    wd, ep, _ = choice[v]
    P = []
    for s in range(n_runs[v]):
        _, _, ne, outs = G.train(v, genes, Ztr, y[tr].values, lr=LR, wd=wd, epochs=ep, seed=s, shuffle_seed=1000 + s, extra=(Zte, Zbr))
        P.append(np.concatenate(outs)); print(tag, v, s, 'done', flush=True)
    preds[v] = np.array(P)
out['preds'] = preds; out['index'] = list(te) + list(br)
pd.to_pickle(out, W + f'graph_fair_{tag}.pkl')
print(tag, 'saved', flush=True)
