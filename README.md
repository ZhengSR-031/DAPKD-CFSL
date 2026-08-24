# 🛰️ Prompt-Guided Cross-Network Distillation for Open-Set Cross-Domain Few-Shot Hyperspectral Image Classification

<div align="center">
  <a href="https://ieeexplore.ieee.org/document/11062467">
    <img src="https://img.shields.io/badge/IEEE%20Paper-DAPKD--CFSL-00629B.svg" alt="DAPKD-CFSL IEEE Paper">
  </a>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB.svg" alt="Python 3.11">
  <img src="https://img.shields.io/badge/PyTorch-2.3.1-EE4C2C.svg" alt="PyTorch 2.3.1">
  <img src="https://img.shields.io/badge/Backbone-HyperFree--B-6A5ACD.svg" alt="HyperFree-B">
</div>

<div align="center">
  <p><strong>IEEE Transactions on Geoscience and Remote Sensing 2026</strong></p>
</div>

PG-CPD is an open-set cross-domain few-shot learning framework for hyperspectral image classification. It combines prompt-guided foundation model adaptation, cross-network semantic distillation, dynamic negative prototype generation, and threshold-free open-set inference.

```mermaid
flowchart LR
    A[Source training patches] --> C[PGFA]
    B[Target known training patches] --> C
    C --> D[Frozen adapted HyperFree teacher]
    A --> E[Trainable ViT student]
    B --> E
    D --> F[Cross-network prototype distillation]
    E --> F
    F --> G[Positive and negative prototypes]
    G --> H[Threshold-free open-set prediction]
```

## News

- **2026-08:** PGFA, CNPD, dynamic negative prototypes, and threshold-free evaluation are fully integrated.
- **2026-08:** Seed-specific preprocessing and PGFA checkpoints are added to prevent target-test leakage.
- **2025:** [DAPKD-CFSL](https://ieeexplore.ieee.org/document/11062467) is published in IEEE Transactions on Geoscience and Remote Sensing, Volume 63.

## Highlights

- **Prompt-Guided Foundation Model Adaptation:** HyperFree-B remains frozen while a spatial-spectral prompt generator and an MIM decoder are optimized.
- **Cross-Network Prototype Distillation:** Teacher knowledge is transferred through semantic prototype logits without direct feature alignment.
- **Dynamic Negative Prototype Generation:** Learnable anchors retrieve local support neighbors and construct task-adaptive rejection prototypes.
- **Threshold-Free Inference:** Positive and negative prototypes compete in one cosine-similarity space without a manually selected rejection threshold.
- **Paper-Aligned Protocol:** The implementation uses `9 × 9 × 100` patches, five target samples per known class, `K=1`, `Q=19`, and ten independent splits.

## Code Lineage

This repository was originally developed from DAPKD-CFSL, the published diffusion-augmented cross-domain prototypical knowledge-distillation method for few-shot hyperspectral image classification.

The current default pipeline implements PG-CPD:

```text
PGFA pre-adaptation → CNPD episodic training → threshold-free open-set evaluation
```

The original diffusion and DEMAE modules remain in `model.py` and `loss_function.py` for backward compatibility and ablation studies.

## Prepare Environment

The paper environment uses Python 3.11 and PyTorch 2.3.1.

```bash
conda create -n pgcpd python=3.11 -y
conda activate pgcpd
pip install -r requirements.txt
```

Verify PyTorch and CUDA:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## Prepare Foundation Model

Download HyperFree-B from the [official HyperFree repository](https://github.com/Jingtao-Li-CVer/HyperFree) and place the checkpoint at:

```text
HyperFree/HyperFree-b.pth
```

HyperFree-B is strictly frozen during PGFA. Only the prompt generator and reconstruction decoder receive gradients.

## Prepare Datasets

Chikusei is used as the source domain. Indian Pines, Salinas, and Pavia University are used as target domains.

```text
Chikusei/
├── Chikusei.mat
├── Chikusei_gt.mat
└── Chikusei_imdb_128.pickle

IndianPines/
├── Indian_pines_corrected.mat
└── Indian_pines_gt.mat

Salinas/
├── Salinas_corrected.mat
└── Salinas_gt.mat

PaviaU/
├── paviaU.mat
└── paviaU_gt.mat
```

Update `dataset_path` in `dataset_metadata.py` when the files are stored elsewhere.

| Target dataset | Known classes | Unknown label | Unknown class |
| --- | ---: | ---: | --- |
| Indian Pines | 15 | 5 | Grass-pasture |
| Salinas | 15 | 8 | Grapes untrained |
| Pavia University | 8 | 6 | Bare Soil |

Unknown samples and target test samples are excluded from PGFA and CNPD training. Target normalization statistics are estimated only from known training pixels in the current split.

## Training

### Stage 1: PGFA

Train seed-specific PGFA checkpoints for every target dataset:

```bash
python model_pretraining.py --target IP --all-seeds
python model_pretraining.py --target Salinas --all-seeds
python model_pretraining.py --target PU --all-seeds
```

Run one seed for a quick pipeline check:

```bash
python model_pretraining.py --target IP --seed 1330
```

Each formal split uses 5000 episodes, a prompt length of 10, a 75% random masking ratio, a learning rate of `1e-3`, and a weight decay of `1e-4`.

PGFA checkpoints are saved under:

```text
save/pretrained_weights/
```

### Stage 2: CNPD

After the seed-specific PGFA checkpoints are ready, train and evaluate CNPD:

```bash
python main.py --dataset IP
python main.py --dataset Salinas
python main.py --dataset PU
```

Each episode contains one support sample and 19 augmented query samples per known target class. The student jointly optimizes source/target prototypical classification, semantic KL distillation, local geometry regularization, and contrastive prototype learning.

CNPD checkpoints are saved under:

```text
save/models/
```

## Evaluation

Evaluation starts automatically after CNPD training. Inference uses only the student, adapter, negative prototype generator, and support-derived prototypes.

Reported metrics:

- Overall Accuracy (OA)
- Average Accuracy (AA)
- Cohen's Kappa
- Known Accuracy
- Unknown Recall
- H-score

Results are saved to:

```text
save/result/<dataset>/<shots>/
```

Each run exports its loss history, confusion matrix, per-class accuracy, detailed metrics, and full-scene classification maps. `metrics_summary.txt` reports the mean and standard deviation over ten independent splits.

## Default Settings

| Setting | Value |
| --- | --- |
| Spatial patch size | `9 × 9` |
| Spectral bands | First 100 valid bands |
| Target annotation pool | 5 samples per known class |
| Episodic support/query | `K=1`, `Q=19` |
| Prompt length | 10 |
| MIM masking ratio | 75% |
| Training episodes | 5000 per split |
| Negative neighbors | `k=5` |
| Negative prototypes | `U=round(C/3)` |
| Distillation temperature | IP/Salinas: 0.2; PU: 0.1 |
| Independent runs | 10 |

## Repository Structure

| Path | Description |
| --- | --- |
| `experiment_config.py` | Experiment presets, PGFA presets, and random seeds |
| `dataset_metadata.py` | Dataset paths, dimensions, class names, and palettes |
| `data.py` | Dataset loading, normalization, patch extraction, and few-shot splitting |
| `model_pretraining.py` | PGFA prompt tuning and masked reconstruction |
| `trainer.py` | CNPD student training and negative prototype generation |
| `evaluator.py` | Closed-set and threshold-free open-set evaluation |
| `loop_train_test.py` | Full experiment orchestration and metric persistence |
| `main.py` | Command-line experiment entry |
| `model.py` | Transformer blocks and backward-compatible diffusion/DEMAE models |
| `loss_function.py` | Backward-compatible classification and reconstruction losses |
| `visualization.py` | Classification maps and feature visualization utilities |

## Acknowledgements

This repository builds upon the following projects and research:

- [DAPKD-CFSL](https://ieeexplore.ieee.org/document/11062467)
- [HyperFree](https://github.com/Jingtao-Li-CVer/HyperFree)
- [PyTorch](https://pytorch.org/)
- [scikit-learn](https://scikit-learn.org/)

Thanks to the authors and maintainers for making their work available to the research community.

## Citation

If this repository is useful for your research, please cite the published DAPKD-CFSL paper:

```bibtex
@ARTICLE{11062467,
  author={Ding, Chen and Zheng, Sirui and Zheng, Mengmeng and Dong, Yizhou and Hua, Wenqiang and Wei, Wei and Zhang, Lei and Zhang, Yanning},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  title={Diffusion-Augmented Cross-Domain Prototypical Knowledge Distillation for Few-Shot Learning in Hyperspectral Image Classification},
  year={2025},
  volume={63},
  number={},
  pages={1--19},
  keywords={Feature extraction; Adaptation models; Hyperspectral imaging; Prototypes; Image classification; Data models; Training; Data mining; Interference; Accuracy; Cross domain; Diffusion model; Few-shot learning; Hyperspectral image classification; Knowledge distillation; Prototypical learning},
  doi={10.1109/TGRS.2025.3584804}
}
```

The original programs are provided free of charge for research and education purposes.
