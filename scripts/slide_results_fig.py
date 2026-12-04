"""Combined results figure for the 3-slide presentation (solo project: 3 slides, 3 minutes).
Reads only the shared Processed_data CSVs, so it runs without the raw DepMap files.
Usage: python scripts/slide_results_fig.py <Processed_data dir> <out dir>"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from figs_common import *
from sklearn.metrics import r2_score

PD, OUT = sys.argv[1], sys.argv[2]
import matplotlib.font_manager as _fm
if not any(f.name == 'Liberation Sans' for f in _fm.fontManager.ttflist):
    plt.rcParams['font.family'] = 'Arial'  # same metrics as Liberation Sans
plt.rcParams.update({'font.size': 15, 'axes.titlesize': 16, 'axes.labelsize': 15, 'xtick.labelsize': 13, 'ytick.labelsize': 14, 'legend.fontsize': 13})
P = pd.read_csv(os.path.join(PD, 'test_predictions.csv')).set_index('ModelID')
S = pd.read_csv(os.path.join(PD, 'splits_and_targets.csv')).set_index('ModelID')
te = P.index[P.set == 'test1_new_patients']; br = P.index[P.set == 'test2_breast']
y = P.CDK4_chronos

models = [('CDK4 only', 'CDK4-only linear regression', BLUE),
          ('Genomic (CN + mutations)', 'Genomic elastic net', ORANGE),
          ('Four-gene elastic net', 'Four-gene elastic net', BLUE),
          ('Four-gene + genomic', 'Genomic + four-gene elastic net', AQUA),
          ('5,000-gene lasso', '5,000-gene lasso', BLUE),
          ('Lasso + genomic', 'Genomic + 5,000-gene lasso', AQUA),
          ('Graph: STRING links', 'graph_string', BLUE),
          ('Graph: no links', 'graph_self', GRAY),
          ('Graph: shuffled links', 'graph_shuffled', ORANGE)]
extra = [('Graph: looser network', 'graph_string_s400', BLUE), ('Graph: linked genes', 'graph_string_conn', BLUE)]
models += [mm for mm in extra if mm[1] in P.columns]
ngraph = sum(1 for _, c, _ in models if c.startswith('graph'))

fig = plt.figure(figsize=(13.2, 4.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.62, 0.95], wspace=0.08)
ax1 = fig.add_subplot(gs[0]); ax2 = fig.add_subplot(gs[1], sharey=ax1); ax3 = fig.add_subplot(gs[2])
yp = np.arange(len(models))[::-1]
for ax, ids, title in [(ax1, te, 'New patients (210)'), (ax2, br, 'Breast, unseen (50)')]:
    vals = [r2_score(y[ids], P.loc[ids, c]) for _, c, _ in models]
    ax.barh(yp, vals, color=[col for _, _, col in models], height=0.66, edgecolor='white', linewidth=1.2)
    for yy, v in zip(yp, vals):
        ax.text(v + (0.012 if v >= 0 else -0.012), yy, f'{v:.2f}'.replace('-', '−'), va='center', ha='left' if v >= 0 else 'right', fontsize=13, color=DARK)
    ax.axvline(0, color=MID, lw=1)
    ax.set_title(title, loc='left')
    ax.set_xlabel('Variance explained (R²)')
    ax.grid(axis='x', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
    ax.axhspan(-0.5, ngraph - 0.5, color='#f2f2f2', zorder=0)
ax1.set_xlim(-0.05, 0.42); ax2.set_xlim(-0.62, 0.42)
ax1.set_yticks(yp); ax1.set_yticklabels([n for n, _, _ in models]); ax1.tick_params(axis='y', length=0)
plt.setp(ax2.get_yticklabels(), visible=False); ax2.tick_params(axis='y', length=0)
ax1.set_xticks([0, 0.2, 0.4]); ax2.set_xticks([-0.4, 0, 0.4])

f = S.loc[br, 'ModelSubtypeFeatures'].fillna('')
lum = f.str.contains(r'ER\+') | (f.str.contains('luminal') & ~f.str.contains('TNBC'))
pr = P.loc[br, '5,000-gene lasso']
lims = (-3.8, 0.4)
ax3.plot(lims, lims, color=MID, lw=1, label='Perfect prediction')
ax3.scatter(pr[~lum], y[br][~lum], s=55, color=GRAY, edgecolor='white', linewidth=0.8, label=f'Other breast ({(~lum).sum()})')
ax3.scatter(pr[lum], y[br][lum], s=65, color=BLUE, edgecolor='white', linewidth=0.8, label=f'Luminal / ER+ ({lum.sum()})', zorder=3)
ax3.set_xlim(lims); ax3.set_ylim(lims)
ax3.set_xlabel('Lasso prediction'); ax3.set_ylabel('Measured CDK4 effect')
dep = (y[br] < -0.5).mean()
ax3.set_title(f'Breast: {dep:.0%} dependent; luminal too mild', loc='left')
ax3.legend(loc='lower right', frameon=False, fontsize=12)
ax3.grid(color=LIGHT, lw=0.8); ax3.set_axisbelow(True)
fig.subplots_adjust(left=0.17, right=0.995, bottom=0.15, top=0.92)
pos = ax3.get_position(); ax3.set_position([pos.x0 + 0.06, pos.y0, pos.width - 0.06, pos.height])
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, 'slide3_results.png'), dpi=200); fig.savefig(os.path.join(OUT, 'slide3_results.svg'))
print('saved', [n for n, _, _ in models])
