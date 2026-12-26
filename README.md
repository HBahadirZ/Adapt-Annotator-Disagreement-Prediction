# ADAPT: Predicting Annotator Disagreement in Skin Lesion Segmentation

ADAPT is a deep learning project that predicts expected annotator agreement
(`dice_score_mean`) from a dermoscopy image. Lower predicted agreement implies
higher disagreement risk and can be used to prioritize difficult cases for
review.

This repository includes:

- a reproducible PyTorch training pipeline for CNN regression backbones
- baseline models for comparison
- a shared evaluation module for consistent metrics
- analysis utilities for distribution auditing and stratified reporting
- an optional Gradio interface for interactive inference and workflow execution

## Final Results

The best model was `efficientnet_b0`, with strong correlation on unseen test
data and clear gains over baselines.

### Test Split

| Model | MSE | MAE | RMSE | Pearson r |
|---|---:|---:|---:|---:|
| **EfficientNet-B0** | 0.0268 | 0.1060 | 0.1636 | **0.6163** |
| ResNet-50 | 0.0282 | 0.1050 | 0.1679 | 0.6009 |
| Constant mean | 0.0389 | 0.1444 | 0.1973 | ~0 |
| Linear filesize regression | 0.0393 | 0.1438 | 0.1982 | 0.0114 |
| ResNet-18 | 0.0799 | 0.2024 | 0.2826 | 0.0496 |

### Validation Split

| Model | MSE | MAE | RMSE | Pearson r |
|---|---:|---:|---:|---:|
| **EfficientNet-B0** | **0.0162** | 0.0922 | **0.1273** | **0.7705** |
| ResNet-50 | 0.0166 | **0.0880** | 0.1290 | 0.7691 |
| Constant mean | 0.0378 | 0.1391 | 0.1945 | ~0 |
| Linear filesize regression | 0.0378 | 0.1384 | 0.1943 | 0.0622 |
| ResNet-18 | 0.0819 | 0.2099 | 0.2862 | 0.0340 |

Additional analysis and ablation notes are available in
`docs/final_results.md`.

## Repository Layout

```text
2026_1_project_02/
├── docs/
│   ├── dataset_manifest.md
│   ├── explainability_stretch_goal.md
│   ├── final_results.md
│   └── efficientnet_run_notes.md
├── scripts/
│   ├── compare_backbones.py
│   ├── explainability_gradcam.py
│   ├── run_gradio_app.py
│   ├── validate_dataset_manifest.py
│   ├── verify_baselines.py
│   ├── verify_data_loading.py
│   ├── verify_explainability.py
│   ├── verify_reproducibility_cli.py
│   └── verify_training_pipeline.py
├── src/
│   ├── analysis_distribution_audit/
│   ├── data_loading/
│   ├── baselines.py
│   ├── evaluate.py
│   ├── gradio_app.py
│   ├── inference.py
│   ├── inspect_run.py
│   └── run.py
├── requirements.yml
└── README.md
```

## Quick Start

### 1) Clone and install

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
conda env create -f requirements.yml
conda activate adapt
```

### 2) Prepare local dataset

Dataset files are not committed. Create this local structure:

```text
data/
├── images/
└── partitions/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

Expected required CSV columns:

- `image`
- `dice_score_mean`
- `num_masks`
- `malignancy`
- `has_more_than_two_annots`
- `is_malignant`
- `dice_range`

Full schema details: `docs/dataset_manifest.md`.

### 3) Validate data and smoke-test

```bash
python scripts/validate_dataset_manifest.py --dataset-root data
python scripts/verify_data_loading.py
```

## Reproducible Workflow

Run all commands from the repository root.

### Baselines

```bash
python -m src.run baselines --dataset-root data --output-dir artifacts/baselines
```

### Train a model

```bash
python -m src.run train \
  --dataset-root data \
  --backbone resnet50 \
  --epochs 30 \
  --output-dir artifacts/training/resnet50
```

### Hyperparameter search

```bash
python -m src.run search \
  --dataset-root data \
  --n-trials 12 \
  --output-dir artifacts/training/search
```

### Evaluate saved predictions

```bash
python -m src.run evaluate \
  --run-dir artifacts/training/resnet50 \
  --title "ResNet-50 evaluation" \
  --json
```

### Compare trained backbones

```bash
python scripts/compare_backbones.py \
  --run-dirs artifacts/training/resnet50 \
             artifacts/training/efficientnet_b0 \
             artifacts/training/resnet18 \
  --output artifacts/comparison_table.csv
```

## Optional Gradio App

Launch interactive UI:

```bash
python scripts/run_gradio_app.py
```

The app provides tabs for inference, dataset validation, baseline runs,
training, search, and evaluation.

## Project Outputs

Generated artifacts are written to:

- `artifacts/baselines/` baseline metrics and predictions
- `artifacts/training/<run-name>/` checkpoints, configs, logs, and predictions
- `artifacts/training/search/` hyperparameter trial outputs
- `artifacts/analysis_distribution_audit/` target distribution analysis
- `artifacts/explainability/` Grad-CAM overlays (ResNet backbones)
- `artifacts/analysis_stratified_report/` bucket-wise performance analysis

## Reproducibility Checks

Synthetic verification scripts:

```bash
python scripts/verify_baselines.py
python scripts/verify_training_pipeline.py
python scripts/verify_explainability.py
python scripts/verify_reproducibility_cli.py
```

## Limitations

- Dataset is external and must be obtained separately.
- Reported runs were performed on CPU; GPU can change runtime and exact metrics.
- Grad-CAM support currently targets ResNet-18 and ResNet-50 only.
- Target is bounded in `[0, 1]`, which can compress variance in high-agreement
  subsets and affect Pearson correlation.

## License

This project is released under the terms in `LICENSE`.
