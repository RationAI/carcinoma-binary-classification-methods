# Thesis analysis

Notebooks and scripts behind the results of the thesis. They read the prediction tables that the test
runs logged to MLflow, so no model is retrained or rerun here.

## Setup

- The in-house runs are on the internal MLflow server and the external runs on the public one
  (`TRACKING_URIS` in each evaluation notebook). Set `MLFLOW_TRACKING_USERNAME` and
  `MLFLOW_TRACKING_PASSWORD` for the public server in the environment. They are not stored here.
- Run the notebooks from their own directory. They locate the repository relative to it.
- `total_evaluation.ipynb` of each organ downloads the predictions and caches them in the system
  temp directory (`total_evaluation[_<organ>]_cache`). The scripts below read that cache, so run the
  evaluation notebook of the organ first.
- The figure scripts write into the thesis repository at `~/diploma_thesis/figs/`.

## Contents

| File | Thesis |
|---|---|
| `<organ>/final_eval/total_evaluation.ipynb` | Results and Appendix B: metric values, paired bootstrap tests, interaction tables (`figures_main/`) |
| `prostate/final_eval/thesis_figures/thesis_style.py` | shared figure style (fonts, sizes) |
| `prostate/final_eval/thesis_figures/saturation.py` | slide-score saturation of max pooling |
| `prostate/final_eval/thesis_figures/score_shift.py` | tile-score histograms under stain augmentation and normalization |
| `<organ>/final_eval/thesis_figures/threshold_transfer[_data].py` | transferability of the decision thresholds |
| `{breast,colorectum}/final_eval/subset_sensitivity.py` | Appendix B: conclusions with DCIS (BRACS) and low-grade lesions (IMP-CRS) |
| `prostate/aggregators.ipynb`, `prostate/aggregators_results/` | Appendix B.2: additional heuristic aggregators |
| `prostate/aggregator_tile_usage/tile_usage.py` | Appendix B.3: number of tiles used by the aggregators |
| `prostate/threshold_methods/` | Appendix B.4: threshold estimation methods |
| `prostate/figure1_tiles.ipynb` | Figure 1 (tile crops of the problem definition) |
| `colorectum/annotation_roughness/annotation_roughness.ipynb` | manual vs. epithelium-based annotation crops (Data chapter) |

The per-dataset evaluations that recompute the logged metrics on a subset of the slides are
`breast/bracs_eval/` (BRACS, tile and slide level) and `colorectum/imp_crs_eval/` (IMP-CRS with and
without the low-grade lesions). The other test sets (MMCI, METU, Radboud) need no such notebook,
since their metrics are reported as logged in MLflow.
