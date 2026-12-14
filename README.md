# Master's thesis

This repository contains the code and configurations behind the master's thesis
*Benchmarking Deep Learning Design Choices for Carcinoma Classification in Whole-Slide Images*.
The thesis compares four design choices under a single protocol on
three organs, each with an in-house and an external test set.

| Design choice | Variants | Where |
|---|---|---|
| Tile encoder | VGG16, ResNet50, ViT-B/16, PGP, Virchow2 | `ml/modeling/backbone/` |
| Aggregation | max, mean-pool-max, top-k, majority vote, attention MIL | `configs/aggregator/`, `ml/mil_model_base.py` |
| Supervision level | tile-level, weak MIL (slide labels), mixed MIL (slide + tile labels) | `ml/classic_mil_model.py`, `ml/hybrid_mil_model.py` |
| Stain handling | stain augmentation (training), stain normalization (test input) | `configs/datamodule/transforms/`, `*_normalized` test data |

## Datasets

| Organ | In-house (MMCI) | External |
|---|---|---|
| Prostate | `data/prostate/mmci/tl_{train,val,test}`, slide-level validation `sl_group_1` | RUMC / PANDA Radboud: `data/prostate/radboud/test*` (the `train` / `val` splits are kept for future work and not used in the thesis) |
| Breast | `data/breast/mmci/b20_24_{train,val}`, test `breast_mmci_full_test` | BRACS: `data/breast/bracs/` |
| Colorectum | `data/colorectum/mmci/c20_24_{train,val}`, test `colorectum_mmci_full_test` | METU (tiles), IMP-CRS (slides): `data/colorectum/{metu,imp_crs_24}/` |

The breast and colorectum in-house test sets are merged from a negative test split and a carcinoma
cohort (`mammaprint_test`, `adopt_test`), see `configs/experiment/preprocessing/merge_data/`.
External datasets are only evaluated, never trained on, so their `stats.yaml` and `stains` are
placeholders.

## Where things are

| Step | Configs |
|---|---|
| Preprocessing (masks, tiling, filtering, splits, embeddings) | `configs/experiment/preprocessing/` |
| Training | `configs/experiment/train/{images,embeddings,bag_of_embeddings}/<model>/<dataset>.yaml` |
| Trained models and selected thresholds | `configs/model/checkpoints/<organ>/<model>.yaml` |
| Aggregator hyperparameters (kernel size, k) | `configs/experiment/predict/*/*/estimations/` |
| Testing | `configs/experiment/test/<setup>/<model>/test_suite/<dataset>.yaml` |
| Thresholded metrics for runs logged without thresholds | `postprocessing/threshold_metrics.py` |

Foundation models (PGP, Virchow2) are trained on precomputed embeddings
(`train/embeddings`, `train/bag_of_embeddings`). Their stain-augmented variants need the images,
since the augmentation acts on the pixels, and are trained by `train/images/{pgp,virchow2}` with
the encoder frozen. The bootstrap evaluation, the significance tests, and the figures of the thesis
are computed from the prediction tables that the test runs log to MLflow, by the notebooks in
`notebooks/` (see its README).

## Running (Example)

```bash
uv run python -m ml mode=fit  experiment=train/embeddings/virchow2/c20_24
uv run python -m ml mode=test experiment=test/embeddings/virchow2/test_suite/full_colorectum_test
```

See `CLAUDE.md` for the conventions of the configs and the data pipeline.
