"""Evaluate the fairer-graph reruns (graph_fair.py) against their own controls, the original graph runs and the lasso.
Usage: python scripts/graph_fair_eval.py <tag> [<tag> ...]   -> prints a summary and writes work/graph_fair_eval.json"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *

X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl')
te, br = pd.Index(sp['test']), pd.Index(sp['breast'])
P = pd.read_pickle(W + 'preds_regression.pkl')
out = {}
ens = {}
for tag in sys.argv[1:]:
    R = pd.read_pickle(W + f'graph_fair_{tag}.pkl')
    idx = pd.Index(R['index'])
    res = {'min_score': R['min_score'], 'genes': R['genes'], 'choice': R['choice'], 'coverage': R['coverage'],
           'final_coverage': R['final_coverage'], 'metrics': {}, 'boot': {}}
    for v, arr in R['preds'].items():
        ens[(tag, v)] = pd.Series(arr.mean(0), index=idx)
        res['metrics'][v] = {s: metrics(y[ids], ens[(tag, v)][ids]) for s, ids in [('test', te), ('breast', br)]}
        if v == 'string' and 'shuffled' in R['preds']:
            for s, ids in [('test', te), ('breast', br)]:
                s_r2 = [metrics(y[ids], pd.Series(p, index=idx)[ids])['R2'] for p in R['preds']['string']]
                sh_r2 = [metrics(y[ids], pd.Series(p, index=idx)[ids])['R2'] for p in R['preds']['shuffled']]
                res[f'frac_shuffles_beating_string_mean_{s}'] = float(np.mean(np.array(sh_r2) > np.mean(s_r2)))
    out[tag] = res


def boot(a, b, label):
    for s, ids in [('test', te), ('breast', br)]:
        pa = ens[a][ids].values if isinstance(a, tuple) else P.loc[ids, a].values
        pb = ens[b][ids].values if isinstance(b, tuple) else P.loc[ids, b].values
        r = boot_diff(y[ids].values, pa, pb, m.loc[ids, 'PatientID'].values)
        out.setdefault('boot', {})[f'{label} [{s}]'] = r
        print(f'{label} [{s}]: dR2 {r["R2"][0]:.3f} ({r["R2"][1]:.3f},{r["R2"][2]:.3f})  dAP {r["AP"][0]:.3f} ({r["AP"][1]:.3f},{r["AP"][2]:.3f})  drho {r["rho"][0]:.3f} ({r["rho"][1]:.3f},{r["rho"][2]:.3f})')


tags = sys.argv[1:]
for tag in tags:
    vs = out[tag]['metrics'].keys()
    print(f'\n== {tag}: min_score {out[tag]["min_score"]}, genes {out[tag]["genes"]}, final coverage {out[tag]["final_coverage"]}, folds {out[tag]["coverage"]}')
    print('choice', out[tag]['choice'])
    for v in vs:
        mt = out[tag]['metrics'][v]
        print(f'  {v:10s} test R2 {mt["test"]["R2"]:.3f} RMSE {mt["test"]["RMSE"]:.3f} rho {mt["test"]["rho"]:.3f} AP {mt["test"]["AP"]:.3f} | breast R2 {mt["breast"]["R2"]:.3f} RMSE {mt["breast"]["RMSE"]:.3f} rho {mt["breast"]["rho"]:.3f} AP {mt["breast"]["AP"]:.3f}')
    for k in ['test', 'breast']:
        if f'frac_shuffles_beating_string_mean_{k}' in out[tag]:
            print(f'  shuffles beating STRING mean [{k}]:', out[tag][f'frac_shuffles_beating_string_mean_{k}'])
    if 'self' in vs: boot((tag, 'string'), (tag, 'self'), f'{tag} string - {tag} self')
    if 'shuffled' in vs: boot((tag, 'string'), (tag, 'shuffled'), f'{tag} string - {tag} shuffled')
    boot((tag, 'string'), '5,000-gene lasso', f'{tag} string - lasso')
    if tag != 's700' and 's700' in tags:
        boot((tag, 'string'), ('s700', 'string'), f'{tag} string - s700 string')
        if 'self' not in vs: boot((tag, 'string'), ('s700', 'self'), f'{tag} string - s700 self (same genes)')
json.dump(out, open(W + 'graph_fair_eval.json', 'w'), indent=1, default=float)
