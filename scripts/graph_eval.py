"""Evaluate graph models on both test sets, bootstrap comparisons, and draw the graph figure."""
import sys, json
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, pandas as pd
from common import *
from figs_common import *
from matplotlib.lines import Line2D

X, y, m, geno = load()
sp = pd.read_pickle(W + 'splits.pkl')
tr, te, br = pd.Index(sp['train']), pd.Index(sp['test']), pd.Index(sp['breast'])
G = pd.read_pickle(W + 'graph_final.pkl')
idx = pd.Index(G['index'])
P = pd.read_pickle(W + 'preds_regression.pkl')
choice = json.load(open(W + 'graph_choice.json'))
cover = json.load(open(W + 'graph_coverage.json'))
tune = pd.DataFrame(pd.read_pickle(W + 'graph_tune.pkl'))
names = {'string': 'STRING graph', 'self': 'Self-loops only', 'shuffled': 'Shuffled graph',
         'string_sep': 'STRING graph, separate', 'shuffled_sep': 'Shuffled graph, separate'}
out = {'choice': choice, 'coverage': cover}

ens = {v: pd.Series(G['preds'][v].mean(0), index=idx) for v in names}
rows = []
for v in names:
    r = {'model': names[v]}
    for sname, ids in [('test', te), ('breast', br)]:
        mm = metrics(y[ids], ens[v][ids])
        r.update({f'{sname}_{k}': val for k, val in mm.items()})
        runs = [metrics(y[ids], pd.Series(p, index=idx)[ids]) for p in G['preds'][v]]
        r[f'{sname}_R2_runs_min'] = min(x['R2'] for x in runs); r[f'{sname}_R2_runs_max'] = max(x['R2'] for x in runs)
        r[f'{sname}_AP_runs_min'] = min(x['AP'] for x in runs); r[f'{sname}_AP_runs_max'] = max(x['AP'] for x in runs)
    rows.append(r)
for mod in ['5,000-gene lasso']:
    r = {'model': mod}
    for sname, ids in [('test', te), ('breast', br)]:
        r.update({f'{sname}_{k}': val for k, val in metrics(y[ids], P.loc[ids, mod]).items()})
    rows.append(r)
tab = pd.DataFrame(rows).set_index('model')
tab.to_pickle(W + 'table_graph.pkl')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
print(tab[[c for c in tab.columns if 'runs' not in c]].round(3).to_string())
print(tab[[c for c in tab.columns if 'runs' in c]].round(3).to_string())

out['boot'] = {}
pairs = [('string', 'self'), ('string', 'shuffled'), ('string_sep', 'self'), ('string_sep', 'shuffled_sep'), ('string', 'lasso'), ('string_sep', 'lasso'), ('self', 'lasso')]
for a, b in pairs:
    for sname, ids in [('test', te), ('breast', br)]:
        pa = ens[a][ids].values
        pb = P.loc[ids, '5,000-gene lasso'].values if b == 'lasso' else ens[b][ids].values
        r = boot_diff(y[ids].values, pa, pb, m.loc[ids, 'PatientID'].values)
        out['boot'][f'{a} | {b} | {sname}'] = r
        print(f'{a} - {b} [{sname}]: dRMSE {r["RMSE"][0]:.3f} ({r["RMSE"][1]:.3f},{r["RMSE"][2]:.3f}) dR2 {r["R2"][0]:.3f} ({r["R2"][1]:.3f},{r["R2"][2]:.3f}) dAP {r["AP"][0]:.3f} ({r["AP"][1]:.3f},{r["AP"][2]:.3f})')
# rank of STRING among shuffles (individual runs)
for sname, ids in [('test', te), ('breast', br)]:
    s_r2 = [metrics(y[ids], pd.Series(p, index=idx)[ids])['R2'] for p in G['preds']['string']]
    sh_r2 = [metrics(y[ids], pd.Series(p, index=idx)[ids])['R2'] for p in G['preds']['shuffled']]
    out[f'string_vs_shuffle_{sname}'] = {'string_mean': float(np.mean(s_r2)), 'shuffle_mean': float(np.mean(sh_r2)),
                                         'frac_shuffles_beating_string_mean': float(np.mean(np.array(sh_r2) > np.mean(s_r2)))}
    print(sname, out[f'string_vs_shuffle_{sname}'])
# CV summary at chosen settings
cvs = {}
for v in names:
    wd = choice[v][0]
    curves = np.array([r for r in tune[(tune.variant == v) & (tune.wd == wd)].curve])
    cvs[v] = curves.mean(0)
out['cv_best'] = {v: float(cvs[v].min()) for v in names}
lasso_cv = json.load(open(W + 'regression_info.json'))['5,000-gene lasso']['cv_mse']
out['lasso_cv_mse'] = lasso_cv
json.dump(out, open(W + 'graph_eval.json', 'w'), indent=1, default=float)

# ---------- figure ----------
col = {'string': BLUE, 'self': GRAY, 'shuffled': ORANGE, 'string_sep': BLUE, 'shuffled_sep': ORANGE}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw={'width_ratios': [1.1, 1, 1]})
ax = axes[0]
ep = np.arange(1, len(next(iter(cvs.values()))) + 1) * 25
for v in ['self', 'shuffled', 'string', 'shuffled_sep', 'string_sep']:
    ls = '-' if not v.endswith('_sep') else (0, (3, 1.5))
    ax.plot(ep, cvs[v], color=col[v], lw=1.4 if v != 'self' else 1.2, ls=ls, label=names[v])
ridge = json.load(open(W + 'ridge_check.json'))
ax.axhline(lasso_cv, color=DARK, lw=0.8, ls=(0, (1, 1.5)))
ax.text(ep[-1], lasso_cv - 0.0012, 'lasso', ha='right', va='top', fontsize=7.5, color=DARK)
ax.axhline(ridge['cv_mse'], color=MID, lw=0.8, ls=(0, (1, 1.5)))
ax.text(ep[-1], ridge['cv_mse'] - 0.0012, 'ridge', ha='right', va='top', fontsize=7.5, color=MID)
ax.set_xlabel('Epoch'); ax.set_ylabel('Validation MSE (mean of 3 folds)')
ax.set_xticks([100, 200, 300, 400, 500])
ax.set_title('A   Cross-validation', loc='left', fontsize=8)
lo = min(c.min() for c in cvs.values()); ax.set_ylim(lasso_cv - 0.008, max(c[3:].max() for c in cvs.values()) + 0.005)
ax.grid(color=LIGHT, lw=0.6); ax.set_axisbelow(True)
order = ['self', 'string', 'shuffled', 'string_sep', 'shuffled_sep']
xl = ['Self-\nloops', 'STRING', 'Shuf-\nfled', 'STRING\nsep.', 'Shuffled\nsep.']
for k, (sname, ids, title) in enumerate([('test', te, 'B   $R^2$, test 1 (new patients)'), ('breast', br, 'C   $R^2$, test 2 (breast)')]):
    ax = axes[k + 1]
    for j, v in enumerate(order):
        runs = [metrics(y[ids], pd.Series(p, index=idx)[ids])['R2'] for p in G['preds'][v]]
        jitter = np.linspace(-0.18, 0.18, len(runs))
        ax.scatter(j + jitter, runs, s=9, color=col[v], alpha=0.45, linewidth=0)
        ax.scatter([j], [metrics(y[ids], ens[v][ids])['R2']], s=34, color=col[v], edgecolor='white', linewidth=0.8, zorder=3)
    lz = metrics(y[ids], P.loc[ids, '5,000-gene lasso'])['R2']
    ax.axhline(lz, color=DARK, lw=0.8, ls=(0, (1, 1.5)))
    ax.text(len(order) - 0.5, lz, 'lasso', ha='right', va='bottom', fontsize=7.5, color=DARK)
    rz = ridge[sname]['R2']
    ax.axhline(rz, color=MID, lw=0.8, ls=(0, (1, 1.5)))
    ax.text(len(order) - 0.5, rz, 'ridge', ha='right', va='bottom', fontsize=7.5, color=MID)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(xl, fontsize=7.5)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_title(title, loc='left', fontsize=8)
    ax.grid(axis='y', color=LIGHT, lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(axis='x', length=0)
h = [Line2D([], [], color=BLUE, lw=1.4, label='STRING'), Line2D([], [], color=ORANGE, lw=1.4, label='Shuffled'),
     Line2D([], [], color=GRAY, lw=1.2, label='Self-loops'), Line2D([], [], color=MID, lw=1.2, ls=(0, (3, 1.5)), label='Separate variant'),
     Line2D([], [], marker='o', ls='', color=MID, markersize=5, label='Averaged prediction'),
     Line2D([], [], marker='o', ls='', color=MID, alpha=0.45, markersize=3, label='Single seed or shuffle')]
fig.legend(handles=h, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.1), fontsize=7.5, handlelength=1.6)
fig.tight_layout(w_pad=1.0)
fig.savefig('figs/fig_graph.pdf'); fig.savefig('figs/fig_graph.png', dpi=200)
