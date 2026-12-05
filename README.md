# Predicting CDK4 dependency in cancer cell lines

Code for my COMS W4762 (Machine Learning for Functional Genomics) final project. The models predict the effect of CDK4 knockout (DepMap Chronos score) from gene expression, copy number, mutations and STRING protein interactions. Every model is tested on unseen patients (210 lines) and on breast cancer, a lineage held out from training (50 lines).

## AI use

I used Claude (Anthropic), an AI assistant, in this project. Claude helped me brainstorm the approach and analyses, helped write the code, and pushed the code to this repository. It also drafted parts of the report and reviewed and edited the full text to make it clearer and flow better.

## Setup

```bash
pip install -r requirements.txt
sh download_data.sh        # DepMap 24Q4 (Figshare+) and STRING v12.0 files into data/
mkdir -p work figs
```

The downloads are about 3 GB, mostly expression, CRISPR and copy number tables.

Tested with Python 3.12. Everything runs on CPU; no GPU is needed.

## Run

Run from the repository root, in this order:

| Step | Script | Output |
|---|---|---|
| 1 | `python scripts/prep.py` | extracts the needed columns into `work/` |
| 2 | `python scripts/regression.py` | splits, baselines, elastic nets, lasso, genomic models, test predictions |
| 3 | `python scripts/stability.py` | lasso selection frequency over 100 patient bootstraps |
| 4 | `python scripts/analysis.py` | bootstrap comparisons, 12q13-15 amplicon analysis, breast subtypes |
| 5 | `python scripts/graph.py tune` then `python scripts/graph.py final` | graph model and controls (CPU, about 1 hour) |
| 6 | `python scripts/ridge_check.py` then `python scripts/graph_eval.py` | ridge reference, graph results and Figure 3 |
| 7 | `python scripts/candidates.py` | candidate dependent and control lines |
| 8 | `python scripts/fig_overview.py`, `python scripts/fig_regression.py`, `python scripts/fig_interp.py` | Figures 1, 2 and 4 |
| 9 | `python scripts/graph_fair.py s700 700 var string self`, `python scripts/graph_fair.py s400 400 var string shuffled`, `python scripts/graph_fair.py conn 700 connected string self shuffled`, then `python scripts/graph_fair_eval.py s700 s400 conn` | fairer graph tests: a looser STRING network (score ≥ 400) and a gene set limited to linked genes (CPU, about 40 minutes each; they can run in parallel). The first command reproduces the original graph runs for comparison |
| 10 | `python scripts/slide_figs.py` (make a `slides/` folder first) and `python scripts/slide_results_fig.py <Processed_data folder> slides` | figures for the presentation. `<Processed_data folder>` is a local copy of the shared processed-data folder (see Processed data below). Its CSVs were exported from the `work/*.pkl` files these scripts write (there is no export script), and `slide_results_fig.py` needs only those CSVs, not the raw DepMap data |

## Design

- **Splits.** All 50 breast lines form test set 2. Of the other 1,041 lines, 20% of DepMap patients (210 lines) form test set 1. The remaining 831 lines train the models. Lines from the same patient stay together.
- **Tuning.** Three-fold cross-validation on the training set, grouped by patient. Gene selection, scaling and imputation are fit inside each fold.
- **Metrics.** R², RMSE, Spearman correlation and average precision for dependent lines (score < -0.5), with 95% patient-bootstrap intervals.
- **Graph model.** Expression of 5,000 genes is mixed over STRING physical links (score ≥ 700) with a symmetric-normalized adjacency, passed through a shared 1→8→1 network and summed with one weight per gene. Controls use self-loops only or degree-preserving shuffled links. Two further runs give the graph a fairer chance: physical links with score ≥ 400, and the 5,000 most variable STRING-linked genes (score ≥ 700), re-filtered up to six times so that each links to another selected gene (4,962 of 5,000 do; the refinement stops before the last 38 are linked).

## Processed data

Splits, test-set predictions, lasso gene stability and candidate lines are shared at https://drive.google.com/drive/folders/1JhZbggyFQz1bBSI6pg7HXKdyejceC0P- (see its README.txt). `scripts/slide_results_fig.py` runs on these CSVs alone, without the raw DepMap files.

## Data sources

- DepMap 24Q4 Public, Figshare+ (2024), doi:10.25452/figshare.plus.27993248.v1
- STRING v12.0 human physical links, https://string-db.org
