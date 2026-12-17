"""Figure 1: project overview cartoon (vector)."""
import sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np
from figs_common import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

fig, ax = plt.subplots(figsize=(7.0, 2.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis('off')
fig.subplots_adjust(0, 0, 1, 1)


def rbox(x, y, w, h, ec=MID, fc='#f7f7f7', lw=0.8, r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw))


def txt(x, y, s, size=6.5, color=DARK, weight='normal'):
    ax.text(x, y, s, ha='center', va='center', fontsize=size, color=color, fontweight=weight)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, color=MID, lw=0.9, shrinkA=0, shrinkB=0))


# column 1
rbox(0.5, 21, 20, 12.5)
txt(10.5, 31.4, 'DepMap 24Q4', 7.5, weight='bold')
for i, s in enumerate(['1,091 cancer cell lines', '28 lineages', 'expression, CRISPR,', 'copy number, mutations']):
    txt(10.5, 28.8 - 2.2 * i, s)
for i, (s, c) in enumerate([('Train: 831 lines', GRAY), ('Test 1: 210 lines, new patients', BLUE), ('Test 2: 50 breast lines', ORANGE)]):
    yy = 17.6 - 4.6 * i
    rbox(0.5, yy - 1.7, 20, 3.4, ec=c, fc='white', lw=1.0, r=0.8)
    txt(10.5, yy, s, 6.3)
txt(10.5, 2.6, 'Breast is a lineage never', 5.9, MID)
txt(10.5, 0.9, 'seen during training', 5.9, MID)

# column 2
arrow(20.7, 27, 23.8, 27)
rbox(24, 0.5, 23, 33)
txt(35.5, 31.4, 'Inputs per cell line', 7.5, weight='bold')
txt(35.5, 28.2, 'Expression, log$_2$(TPM + 1)', 6.6, BLUE, 'bold')
txt(35.5, 25.9, '4 core genes or 5,000 genes')
txt(35.5, 23.7, 'CDK4, CDK6, CCNE1, RB1', 6.0, MID)
txt(35.5, 21.8, '+ 4,996 most variable genes', 6.0, MID)
txt(35.5, 17.4, 'Genomic features', 6.6, ORANGE, 'bold')
txt(35.5, 15.1, 'Copy number: CDK4, CCND1, RB1, CDKN2A', 5.8)
txt(35.5, 12.9, 'Damaging mutations: RB1, CDKN2A', 6.2)
txt(35.5, 8.6, 'Protein interactions', 6.6, AQUA, 'bold')
txt(35.5, 6.3, 'STRING v12 physical links', 6.2)
txt(35.5, 4.1, 'score ≥ 700, among the 5,000 genes', 6.0, MID)

# column 3
arrow(47.2, 26, 50.3, 26); arrow(47.2, 9, 50.3, 9)
rbox(50.5, 19, 24.5, 14.5)
txt(62.75, 31.4, 'Linear models', 7.5, weight='bold')
for i, s in enumerate(['Training or lineage mean', 'CDK4-only regression', 'Elastic net: 4 genes (± genomic)', 'Lasso: 5,000 genes (± genomic)']):
    txt(62.75, 28.6 - 2.3 * i, s)
rbox(50.5, 0.5, 24.5, 17)
txt(62.75, 15.4, 'Graph model', 7.5, weight='bold')
pts = np.array([[53.5, 10.3], [56.3, 12.8], [59.3, 10.4], [55.6, 7.4], [58.8, 6.3]])
for a, b in [(0, 1), (1, 2), (0, 3), (2, 3), (2, 4)]:
    ax.plot(*zip(pts[a], pts[b]), color=AQUA, lw=1.0, zorder=1)
for p in pts:
    ax.add_patch(Circle(p, 0.85, fc='white', ec=BLUE, lw=0.9, zorder=2))
txt(56.4, 4.2, 'gene = node', 5.8, MID)
txt(68.0, 12.3, 'mix each gene with', 6.2); txt(68.0, 10.5, 'its neighbors', 6.2)
txt(68.0, 8.3, '→ shared 1→8→1 net', 6.2); txt(68.0, 6.3, '→ weighted sum', 6.2)
txt(62.75, 1.9, 'Controls: self-loops only; shuffled links', 5.8, MID)

# column 4
arrow(75.2, 26, 78.3, 26); arrow(75.2, 9, 78.6, 21.2)
rbox(78.5, 21, 21, 12.5)
txt(89, 31.4, 'Prediction', 7.5, weight='bold')
for i, s in enumerate(['CDK4 gene effect', '(Chronos score)', 'dependent if < −0.5']):
    txt(89, 28.6 - 2.3 * i, s)
arrow(89, 20.8, 89, 17.7)
rbox(78.5, 0.5, 21, 17)
txt(89, 15.4, 'Evaluation and use', 7.5, weight='bold')
for i, s in enumerate(['R², RMSE, Spearman ρ', 'AP for dependent lines', 'patient-group bootstrap', 'choose lines for CDK4', 'degrader experiments']):
    txt(89, 12.6 - 2.3 * i, s, 6.3, DARK if i < 3 else BLUE)
fig.savefig('figs/fig_overview.pdf'); fig.savefig('figs/fig_overview.png', dpi=200)
