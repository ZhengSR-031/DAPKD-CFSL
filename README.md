# DAPKD-CFSL:Diffusion-Augmented Cross-Domain Prototypical Knowledge Distillation for Few-Shot Learning in Hyperspectral Image Classification

This repository implements hyperspectral image classification with few labeled samples.  The code now follows a standard deep-learning workflow:

1. Configure experiment presets in `experiment_config.py`.
2. Keep dataset metadata in `dataset_metadata.py`, and load/preprocess HSI data in `data.py`.
3. Define DEMAE model variants in `model.py`.
4. Pre-train with `model_pretraining.py`.
5. Fine-tune with `trainer.py`, evaluate with `evaluator.py`, and orchestrate full runs with `main.py` plus `loop_train_test.py`.
6. Save checkpoints, confusion matrices, and metrics under `save/`.

## Environment

The original environment was:

```text
python==3.8
numpy==1.19.5
matplotlib==3.3.4
scipy==1.5.2
scikit-learn==0.23.2
opencv-python==4.5.1.48
torch==1.10.2+cu111
```

## Usage

Pre-train with Chikusei as the source-domain data and one selected target-domain unlabeled dataset. The pre-training path keeps the first 100 spectral bands and does not run PCA:

```bash
python model_pretraining.py --target PU
```

Available target choices are `PU`, `IP`, `Salinas`, and `Houston`.

Fine-tune and evaluate a dataset preset:

```bash
python main.py --dataset PU
```

Available fine-tuning presets are defined in `EXPERIMENT_CONFIGS`; available multi-domain pre-training presets are defined in `PRETRAIN_CONFIGS`.

## Files

- `experiment_config.py`: typed experiment/pre-training hyperparameter presets and shared seeds.
- `dataset_metadata.py`: dataset paths, image sizes, class names, color palettes, and RGB band presets.
- `data.py`: dataset loading, PCA caching, augmentation, patch batching, and few-shot split generation.
- `model.py`: DEMAE pre-training, fine-tuning, and inference model definitions.
- `model_pretraining.py`: self-supervised diffusion + masked autoencoding pre-training entry.
- `main.py`: fine-tuning CLI entry and backward-compatible experiment wrappers.
- `trainer.py`: fine-tuning model construction, seeding, checkpoint cleanup, and training loop.
- `evaluator.py`: testing metrics and feature-map inference.
- `loop_train_test.py`: experiment orchestration, checkpoint selection, and metric persistence.
- `loss_function.py`: focal, SNR-enhanced focal, and reconstruction losses.
- `visualization.py`: visualization utilities.

## Citation

Z. Li, Z. Xue, M. Jia, X. Nie, H. Wu, M. Zhang, H. Su. DEMAE: Diffusion-Enhanced Masked Autoencoder for Hyperspectral Image Classification With Few Labeled Samples. IEEE Transactions on Geoscience and Remote Sensing, 2024, 62: 1-16.

The original programs are provided free of charge for research and education purposes.
