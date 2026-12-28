# TerraBEV Research Experiments

This page indexes the experimental progression in TerraBEV.

## Experimental Overview

| Experiment | Method | Notebook |
|---|---|---|
| E01 | Direct point-cloud geometric baseline | [Notebook](../notebooks/01_pointcloud_baseline_e01.ipynb) |
| E02 | Classical BEV segmentation | [Notebook](../notebooks/02_classical_bev_e02.ipynb) |
| E03 | RGB U-Net | [Notebook](../notebooks/03_rgb_unet_e03.ipynb) |
| E05 | Height U-Net | [Notebook](../notebooks/05_height_unet_e05.ipynb) |
| E06 | Multi-BEV U-Net | [Notebook](../notebooks/06_multibev_unet_e06.ipynb) |
| E07 | SqUNet-inspired Multi-BEV | [Notebook](../notebooks/07_squnet_inspired_e07.ipynb) |
| E08 | TerraBEV Lite | [Notebook](../notebooks/08_terrabev_lite_e08.ipynb) |
| E09 | TerraBEV Fusion | [Notebook](../notebooks/09_terrabev_fusion_e09.ipynb) |

## Experiment Comparison

[Cross-experiment comparison notebook](../notebooks/10_experiment_comparison.ipynb)

E04 is referenced in the comparison workflow, but its notebook is
not included in the current repository snapshot.

## Dataset

[TerraBEV Dataset — Kaggle](https://www.kaggle.com/datasets/srivatsansed24b032/terrabev-dataset)

The raw dataset is maintained separately from GitHub.

## Reproducibility

Each notebook should document:

- Input dataset and preprocessing.
- Experimental configuration.
- Model architecture or geometric approach.
- Training and validation procedure.
- Evaluation metrics and limitations.
- Required previously generated results, where applicable.

Consult [Evaluation Protocol](evaluation_protocol.md) before
interpreting test results.
