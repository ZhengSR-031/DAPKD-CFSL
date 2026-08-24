# DAPKD-CFSL: Diffusion-Augmented Cross-Domain Prototypical Knowledge Distillation for Few-Shot Learning in Hyperspectral Image Classification

<div align="center">

  <img src="https://img.shields.io/badge/Python-3.11-3776AB.svg" alt="Python 3.11">
  <img src="https://img.shields.io/badge/PyTorch-2.3.0-EE4C2C.svg" alt="PyTorch 2.3.0">
  <img src="https://img.shields.io/badge/Task-CDFSL-2E8B57.svg" alt="Cross-Domain Few-Shot Learning">
  <img src="https://img.shields.io/badge/Journal-IEEE%20TGRS-00629B.svg" alt="IEEE TGRS">

</div>

<div align="center">

  <p><strong>IEEE Transactions on Geoscience and Remote Sensing, 2025</strong></p>

  <p>
    <a href="https://ieeexplore.ieee.org/document/11062467">Paper</a>
    &nbsp;|&nbsp;
    <a href="https://doi.org/10.1109/TGRS.2025.3584804">DOI</a>
  </p>

</div>

DAPKD-CFSL is a cross-domain few-shot learning framework for hyperspectral image classification. It combines diffusion-augmented unsupervised domain adaptation, spatial-spectral feature enhancement, and global-local prototype knowledge distillation to alleviate domain shift, intraclass feature dispersion, interclass boundary ambiguity, and cross-domain noise interference.

## Framework

<div align="center">
  <img src="assets/DAPKD-CFSL_framework.png" width="95%" alt="DAPKD-CFSL Framework">
</div>

<div align="center">
  <p><em>Overall framework of the proposed DAPKD-CFSL method.</em></p>
</div>

## Highlights

- **Diffusion-Augmented Pretraining (DA-PT):** Jointly performs diffusion denoising, masked reconstruction, and domain-adversarial learning on source and target domains to learn robust domain-invariant representations.

- **Dual-Branch Spatial-Spectral Attention (DB-SSA):** Captures global spectral dependencies and local spatial correlations to emphasize discriminative spectral bands and key spatial regions.

- **Global-Local Prototype Knowledge Distillation (GL-PKD):** Aligns teacher and student class prototypes globally while exploiting historical-student-based local contrastive learning to improve intraclass compactness and interclass separability.

- **Dynamic Knowledge Transfer:** Adaptively balances prototype alignment and classification supervision during training, emphasizing feature alignment at early stages and discriminative learning at later stages.

- **Noise-Robust Few-Shot Learning:** Introduces an SNR-enhanced loss to reduce the influence of redundant spectral information and cross-domain noise.

- **Paper-Aligned Protocol:** Experiments use `9 × 9 × 100` HSI patches, C-way 1-shot tasks with 19 query samples per class, 5000 meta-training episodes, and ten independent runs for evaluation.

## Repository Structure

| Path | Description |
| --- | --- |
| `experiment_config.py` | Experiment and pre-training hyperparameter presets, dataset settings, and shared random seeds |
| `dataset_metadata.py` | Dataset paths, image dimensions, class names, color palettes, and RGB-band presets |
| `data.py` | HSI loading, preprocessing, PCA caching, augmentation, patch extraction, and few-shot split generation |
| `model.py` | Network architectures used for diffusion-augmented pretraining, fine-tuning, and inference |
| `model_pretraining.py` | Diffusion-augmented unsupervised domain adaptation pretraining entry |
| `trainer.py` | Few-shot training, prototype knowledge distillation, model construction, and checkpoint management |
| `evaluator.py` | Target-domain evaluation, classification metrics, and feature-map inference |
| `loop_train_test.py` | Multi-run experiment orchestration, checkpoint selection, and metric persistence |
| `loss_function.py` | Classification, focal, SNR-enhanced, reconstruction, and related loss functions |
| `visualization.py` | Classification maps, feature visualization, and other visualization utilities |
| `main.py` | Main command-line entry for fine-tuning and evaluation |
| `save/` | Pretrained weights, downstream checkpoints, confusion matrices, classification maps, and evaluation results |

## Environment

The experiments reported in the paper were conducted with:

```text
Python 3.11
PyTorch 2.3.0
Intel Core i7-13400KF
64 GB RAM
NVIDIA GeForce RTX 4070 Ti
```

A recommended environment can be created with:

```bash
conda create -n dapkd python=3.11 -y
conda activate dapkd
pip install -r requirements.txt
```

Verify the PyTorch and CUDA environment:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The original DEMAE implementation used the following legacy environment:

```text
python==3.8
numpy==1.19.5
matplotlib==3.3.4
scipy==1.5.2
scikit-learn==0.23.2
opencv-python==4.5.1.48
torch==1.10.2+cu111
```

## Datasets

The paper adopts **Chikusei** as the source domain and evaluates cross-domain few-shot classification on three target-domain datasets:

| Domain | Dataset | Spatial Size | Spectral Bands | Classes |
| --- | --- | ---: | ---: | ---: |
| Source | Chikusei | 2517 × 2335 | 128 | 19 |
| Target | Pavia University (PU) | 610 × 340 | 103 | 9 |
| Target | Salinas | 512 × 217 | 224 | 16 |
| Target | Houston | 349 × 1905 | 144 | 15 |

HSI patches are converted to a unified spectral dimension of 100 bands before being fed into the network.

Dataset metadata and local paths can be configured in:

```text
dataset_metadata.py
```

The current implementation additionally contains an `IP` preset for Indian Pines. The experiments reported in the paper use Pavia University, Salinas, and Houston as the three target domains.

## Training

DAPKD-CFSL follows a two-stage training pipeline.

### Stage 1: Diffusion-Augmented Pretraining

The first stage performs diffusion-augmented unsupervised domain adaptation using labeled source-domain data and target-domain data.

Run pretraining with Chikusei as the source domain and a selected target domain:

```bash
python model_pretraining.py --target PU
```

Other available target presets include:

```bash
python model_pretraining.py --target Salinas
python model_pretraining.py --target Houston
```

The repository also provides an `IP` target preset:

```bash
python model_pretraining.py --target IP
```

During DA-PT, the model jointly optimizes:

- diffusion denoising;
- masked HSI reconstruction;
- domain-adversarial learning.

The pretrained encoder is subsequently used to initialize the teacher and student networks for cross-domain few-shot learning.

### Stage 2: Few-Shot Prototype Knowledge Distillation

After pretraining, run downstream few-shot training and evaluation:

```bash
python main.py --dataset PU
```

For the other target datasets:

```bash
python main.py --dataset Salinas
python main.py --dataset Houston
```

The meta-training protocol follows C-way K-shot episodic learning.

The paper uses:

```text
Support samples per class: 1
Query samples per class:   19
Meta-training episodes:    5000
Learning rate:             1e-3
Weight decay:              1e-4
Patch size:                9 × 9
Spectral bands:            100
```

During this stage, DAPKD-CFSL jointly performs few-shot classification and global-local prototype knowledge distillation.

## Method

### Diffusion-Augmented Pretraining

The **DA-PT** module combines diffusion modeling, masked autoencoding, and domain-adversarial learning.

Visible source-domain samples and masked target-domain samples are jointly processed through denoising and reconstruction tasks. A domain discriminator with gradient reversal is introduced into the intermediate feature space to encourage the encoder to extract domain-invariant representations.

The pretraining objective is:

```text
L_pretrain = L_diff + L_mse + L_adv
```

### Dual-Branch Spatial-Spectral Attention

The **DB-SSA** module enhances hyperspectral representations through two complementary branches:

- a spatial branch for extracting local spatial context;
- a spectral branch for modeling spectral dependencies and dynamically weighting informative bands.

The resulting spatial and spectral responses are jointly used to emphasize discriminative features before few-shot classification and knowledge distillation.

### Global-Local Prototype Knowledge Distillation

The **GL-PKD** module consists of a:

- teacher network;
- student network;
- historical student network.

The teacher extracts target-domain class prototypes and guides the student through global prototype alignment.

Meanwhile, the historical student provides local contrastive supervision, encouraging samples from the same class to become more compact while enlarging the separation between different classes.

The prototype distillation objective is:

```text
L_PKD = L_CE + λ1 L_global + λ2 L_local
```

The weighting coefficients are dynamically adjusted during training.

### Overall Objective

The complete downstream objective combines few-shot learning, prototype knowledge distillation, and SNR-enhanced supervision:

```text
L_all = L_fsl + L_PKD + L_SNR
```

## Evaluation

Evaluation is automatically performed after downstream training.

The paper reports three standard hyperspectral image classification metrics:

- **Overall Accuracy (OA)**
- **Average Accuracy (AA)**
- **Cohen's Kappa**

Each reported result is calculated from the arithmetic mean of **ten independent experiments**.

Generated outputs, including checkpoints, metrics, confusion matrices, and visualization results, are stored under:

```text
save/
```

Typical outputs include:

```text
save/
├── pretrained_weights/
├── models/
└── result/
```

## Usage Example

A complete experiment on Pavia University can be executed as:

```bash
# Stage 1: diffusion-augmented pretraining
python model_pretraining.py --target PU

# Stage 2: cross-domain few-shot training and evaluation
python main.py --dataset PU
```

For Salinas:

```bash
python model_pretraining.py --target Salinas
python main.py --dataset Salinas
```

For Houston:

```bash
python model_pretraining.py --target Houston
python main.py --dataset Houston
```

Experiment presets can be modified in:

```text
experiment_config.py
```

Dataset information and paths can be modified in:

```text
dataset_metadata.py
```

## Results

DAPKD-CFSL is evaluated on Pavia University, Salinas, and Houston under cross-domain few-shot settings.

The experiments demonstrate that the proposed diffusion-augmented domain adaptation, spatial-spectral attention, and global-local prototype knowledge distillation modules consistently improve target-domain classification performance.

Detailed quantitative comparisons, ablation studies, parameter analyses, t-SNE visualizations, and computational complexity analyses are available in the paper.

## Acknowledgements

This repository builds upon the following work:

- **DEMAE:** Diffusion-Enhanced Masked Autoencoder for Hyperspectral Image Classification With Few Labeled Samples
- [PyTorch](https://pytorch.org/)
- [scikit-learn](https://scikit-learn.org/)

The original DEMAE implementation is provided for research and educational purposes.

Please also cite DEMAE when using code derived from its implementation:

```bibtex
@ARTICLE{DEMAE2024,
  author={Li, Z. and Xue, Z. and Jia, M. and Nie, X. and Wu, H. and Zhang, M. and Su, H.},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  title={DEMAE: Diffusion-Enhanced Masked Autoencoder for Hyperspectral Image Classification With Few Labeled Samples},
  year={2024},
  volume={62},
  pages={1--16}
}
```

## Citation

If this repository is useful for your research, please cite our paper:

```bibtex
@ARTICLE{11062467,
  author={Ding, Chen and Zheng, Sirui and Zheng, Mengmeng and Dong, Yizhou and Hua, Wenqiang and Wei, Wei and Zhang, Lei and Zhang, Yanning},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  title={Diffusion-Augmented Cross-Domain Prototypical Knowledge Distillation for Few-Shot Learning in Hyperspectral Image Classification},
  year={2025},
  volume={63},
  number={},
  pages={1--19},
  keywords={Feature extraction;Adaptation models;Hyperspectral imaging;Prototypes;Image classification;Data models;Training;Data mining;Interference;Accuracy;Cross domain;diffusion model;few-shot learning (FSL);hyperspectral image classification (HSIC);knowledge distillation;prototypical learning},
  doi={10.1109/TGRS.2025.3584804}
}
```

## Contact

For questions regarding this repository or the paper, please open an issue in the repository.
