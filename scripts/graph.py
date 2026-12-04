"""Graph models: STRING protein-interaction graph vs self-loop and degree-preserving shuffled controls.

Model: standardized expression x (genes) -> mix with neighbors using a symmetric-normalized adjacency
(A + I) -> shared per-gene MLP (1->8->1, or 2->8->1 for the 'separate' variant that keeps a gene's own
expression and its neighbors' expression as two inputs) -> per-gene learned weights -> sum + intercept.
"""
import sys, json, time, gzip
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from sklearn.preprocessing import StandardScaler
from common import *

torch.set_num_threads(2)
D = 'data/'


def load_string(min_score=700):
    info = pd.read_csv(D + 'string_info.txt.gz', sep='\t', usecols=[0, 1])
    info.columns = ['pid', 'sym']
    p2s = dict(zip(info.pid, info.sym))
    links = pd.read_csv(D + 'string_physical.txt.gz', sep=' ')
    links = links[links.combined_score >= min_score]
    a = links.protein1.map(p2s); b = links.protein2.map(p2s)
    e = pd.DataFrame({'a': a, 'b': b}).dropna()
    e = e[e.a != e.b]
    return e


EDGES = load_string()


def gene_edges(genes):
    pos = {g: i for i, g in enumerate(genes)}
    e = EDGES[EDGES.a.isin(pos) & EDGES.b.isin(pos)]
    u = e.a.map(pos).values; v = e.b.map(pos).values
    pairs = set()
    for i, j in zip(u, v):
        pairs.add((min(i, j), max(i, j)))
    return np.array(sorted(pairs))


def shuffle_edges(E, G, seed):
    """Degree-preserving double edge swap."""
    rng = np.random.RandomState(seed)
    E = E.copy(); S = set(map(tuple, E)); n = len(E)
    for _ in range(10 * n):
        i, j = rng.randint(n, size=2)
        if i == j:
            continue
        a, b = E[i]; c, d = E[j]
        if rng.rand() < 0.5:
            c, d = d, c
        if a == d or c == b:
            continue
        e1 = (min(a, d), max(a, d)); e2 = (min(c, b), max(c, b))
        if e1 in S or e2 in S:
            continue
        S.discard(tuple(E[i])); S.discard(tuple(E[j]))
        E[i] = e1; E[j] = e2; S.add(e1); S.add(e2)
    return E


def norm_adj(E, G, self_loops=True):
    if len(E):
        r = np.concatenate([E[:, 0], E[:, 1]]); c = np.concatenate([E[:, 1], E[:, 0]])
    else:
        r = c = np.array([], dtype=int)
    if self_loops:
        r = np.concatenate([r, np.arange(G)]); c = np.concatenate([c, np.arange(G)])
    deg = np.bincount(r, minlength=G).astype(float)
    w = 1.0 / np.sqrt(deg[r] * deg[c])
    return r, c, w, deg


class GraphModel(torch.nn.Module):
    """Mixing with the fixed normalized adjacency has no learned parameters, so it is precomputed
    (see features()). The model is a shared per-gene network with one hidden layer of 8 ReLU units
    (1->8->1, or 2->8->1 for the separate variant), written out unit by unit for speed (identical to
    two nn.Linear layers), followed by per-gene output weights and an intercept."""
    def __init__(self, G, separate=False, hidden=8, y0=0.0):
        super().__init__()
        k = 2 if separate else 1
        self.U = torch.nn.Parameter(torch.empty(hidden, k).uniform_(-1 / np.sqrt(k), 1 / np.sqrt(k)))
        self.c = torch.nn.Parameter(torch.empty(hidden).uniform_(-1 / np.sqrt(k), 1 / np.sqrt(k)))
        self.a = torch.nn.Parameter(torch.empty(hidden).uniform_(-1 / np.sqrt(hidden), 1 / np.sqrt(hidden)))
        self.d = torch.nn.Parameter(torch.zeros(()))
        self.w = torch.nn.Parameter(torch.randn(G) * 0.01)
        self.b = torch.nn.Parameter(torch.tensor(float(y0)))
        self.hidden, self.k = hidden, k

    def forward(self, H):  # H: n x G x k
        out = self.d * self.w.sum() + self.b
        for j in range(self.hidden):
            pre = H[..., 0] * self.U[j, 0] + self.c[j]
            if self.k == 2:
                pre = pre + H[..., 1] * self.U[j, 1]
            out = out + self.a[j] * (torch.relu(pre) @ self.w)
        return out


def features(Z, r, c, w, separate):
    """Z: n x G standardized expression. Returns n x G x k tensor of mixed (and own) expression."""
    G = Z.shape[1]
    if separate:
        off = r != c
        A = torch.sparse_coo_tensor(np.vstack([r[off], c[off]]), w[off], (G, G), dtype=torch.float32).coalesce()
    else:
        A = torch.sparse_coo_tensor(np.vstack([r, c]), w, (G, G), dtype=torch.float32).coalesce()
    Zt = torch.tensor(Z, dtype=torch.float32)
    mixed = torch.sparse.mm(A, Zt.T.contiguous()).T.contiguous()
    return torch.stack([Zt, mixed], -1) if separate else mixed.unsqueeze(-1)


def build(variant, genes, seed_shuffle=0):
    G = len(genes)
    E = gene_edges(genes)
    if variant in ('self',):
        E = np.zeros((0, 2), dtype=int)
    elif variant in ('shuffled', 'shuffled_sep'):
        E = shuffle_edges(E, G, seed_shuffle)
    r, c, w, deg = norm_adj(E, G)
    return r, c, w, E


def train(variant, genes, Xtr, ytr, Xva=None, yva=None, lr=0.002, wd=0.01, epochs=1000, seed=0, shuffle_seed=0, every=25, extra=()):
    torch.manual_seed(seed); np.random.seed(seed)
    r, c, w, E = build(variant, genes, shuffle_seed)
    sep = variant.endswith('_sep')
    mdl = GraphModel(len(genes), separate=sep, y0=float(ytr.mean()))
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=wd)
    Ht = features(Xtr, r, c, w, sep); yt = torch.tensor(ytr, dtype=torch.float32)
    curve = []
    if Xva is not None:
        Hv = features(Xva, r, c, w, sep); yv = torch.tensor(yva, dtype=torch.float32)
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        loss = torch.mean((mdl(Ht) - yt) ** 2)
        loss.backward(); opt.step()
        if Xva is not None and ep % every == 0:
            with torch.no_grad():
                curve.append(float(torch.mean((mdl(Hv) - yv) ** 2)))
    with torch.no_grad():
        outs = [mdl(features(Z, r, c, w, sep)).numpy() for Z in extra]
    return mdl, curve, len(E), outs


def prep(X, fit_ids, other_ids):
    genes = top_var_genes(X, fit_ids)
    sc = StandardScaler().fit(X.loc[fit_ids, genes])
    return genes, sc.transform(X.loc[fit_ids, genes]), [sc.transform(X.loc[o, genes]) for o in other_ids]


if __name__ == '__main__':
    mode = sys.argv[1]
    X, y, m, geno = load()
    sp = pd.read_pickle(W + 'splits.pkl')
    tr, te, br = pd.Index(sp['train']), pd.Index(sp['test']), pd.Index(sp['breast'])
    folds = cv_folds(tr, m)
    variants = ['string', 'self', 'shuffled', 'string_sep', 'shuffled_sep']
    if mode == 'time':
        genes, Ztr, (Zva,) = prep(X, folds[0][0], [folds[0][1]])
        t = time.time()
        _, curve, ne, _ = train('string', genes, Ztr, y[folds[0][0]].values, Zva, y[folds[0][1]].values, epochs=200)
        print('200 epochs', time.time() - t, 's; edges', ne, 'curve', np.round(curve, 4))
    elif mode == 'curve':
        genes, Ztr, (Zva,) = prep(X, folds[0][0], [folds[0][1]])
        for v in ['string', 'self']:
            for wd in [0.01, 1.0]:
                t = time.time()
                _, curve, ne, _ = train(v, genes, Ztr, y[folds[0][0]].values, Zva, y[folds[0][1]].values, wd=wd, epochs=600, every=10)
                print(v, wd, f'{time.time()-t:.0f}s', 'best', round(min(curve), 4), 'at', (int(np.argmin(curve)) + 1) * 10, np.round(curve[::3], 3), flush=True)
    elif mode == 'tune':
        wds = [3.0, 10.0, 30.0]; seeds = [0]; EP = 500; LR = 5e-4
        rows = []; cover = []
        for k, (ftr, fva) in enumerate(folds):
            genes, Ztr, (Zva,) = prep(X, ftr, [fva])
            E = gene_edges(genes)
            linked = len(set(E.ravel()))
            cover.append({'fold': k, 'edges': len(E), 'linked_genes': linked})
            print('fold', k, 'edges', len(E), 'linked genes', linked, flush=True)
            for v in variants:
                for wd in wds:
                    for s in seeds:
                        t = time.time()
                        _, curve, ne, _ = train(v, genes, Ztr, y[ftr].values, Zva, y[fva].values, lr=LR, wd=wd, epochs=EP, seed=s, shuffle_seed=100 * k + s)
                        rows.append({'fold': k, 'variant': v, 'wd': wd, 'seed': s, 'curve': curve})
                        print(k, v, wd, s, 'best val', round(min(curve), 4), 'at', (int(np.argmin(curve)) + 1) * 25, f'{time.time()-t:.0f}s', flush=True)
        pd.to_pickle(rows, W + 'graph_tune.pkl')
        json.dump(cover, open(W + 'graph_coverage.json', 'w'))
    elif mode == 'final':
        rows = pd.read_pickle(W + 'graph_tune.pkl')
        df = pd.DataFrame(rows)
        choice = {}
        for v in variants:
            best = None
            for wd in sorted(df.wd.unique()):
                curves = np.array([r for r in df[(df.variant == v) & (df.wd == wd)].curve])
                mean_curve = curves.mean(0)
                i = int(np.argmin(mean_curve))
                if best is None or mean_curve[i] < best[2]:
                    best = (wd, (i + 1) * 25, float(mean_curve[i]))
            choice[v] = best
            print(v, 'chosen wd', best[0], 'epochs', best[1], 'cv mse', round(best[2], 4))
        json.dump(choice, open(W + 'graph_choice.json', 'w'))
        genes, Ztr, (Zte, Zbr) = prep(X, tr, [te, br])
        E = gene_edges(genes)
        print('final graph: edges', len(E), 'linked genes', len(set(E.ravel())), flush=True)
        preds = {}
        n_runs = {'string': 5, 'self': 5, 'shuffled': 10, 'string_sep': 5, 'shuffled_sep': 10}
        for v in variants:
            wd, ep, _ = choice[v]
            P = []
            for s in range(n_runs[v]):
                mdl, _, ne, outs = train(v, genes, Ztr, y[tr].values, lr=5e-4, wd=wd, epochs=ep, seed=s, shuffle_seed=1000 + s, extra=(Zte, Zbr))
                P.append(np.concatenate(outs))
                print(v, s, 'done', flush=True)
            preds[v] = np.array(P)
        pd.to_pickle({'preds': preds, 'index': list(te) + list(br), 'genes': genes}, W + 'graph_final.pkl')
