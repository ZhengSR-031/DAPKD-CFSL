"""实验配置模块。

本文件集中维护微调实验、预训练实验和随机种子等全局配置。
训练入口只需要读取这里的配置，避免把超参数散落在多个脚本中。
"""

from dataclasses import dataclass
from typing import Dict, Tuple, Union

# train_num 既支持所有类别统一样本数，也支持逐类别设置样本数。
TrainNum = Union[int, Tuple[int, ...]]


@dataclass(frozen=True)
class ExperimentConfig:
    """单个目标域微调实验所需的超参数。"""

    dataset_name: str
    run_times: int
    num_pc: int
    train_num: TrainNum
    patch_size: int
    batch_size: int
    lr: float
    epoch: int
    pretrained_weights_path: str
    pretrained_timesteps: int
    finetuned_timesteps: int
    finetuned_mask_ratio: float


@dataclass(frozen=True)
class PretrainConfig:
    """Chikusei 到单个目标域自监督预训练共享的超参数。"""

    source_dataset: str
    target_choices: Tuple[str, ...]
    n_bands: int
    patch_size: int
    batch_size: int
    lr: float
    epoch: int
    mask_ratio: float
    timesteps: int


EXPERIMENT_CONFIGS: Dict[str, ExperimentConfig] = {
    # PU/Pavia University 微调配置。
    "PU": ExperimentConfig(
        dataset_name="PU",
        run_times=1,
        num_pc=100,
        train_num=6,
        patch_size=9,
        batch_size=45,
        lr=1e-3,
        epoch=1000,
        pretrained_weights_path="./save/pretrained_weights/CHI_to_PU_pretrained_weights_patch11_bands100_timesteps300_mask75.pt",
        pretrained_timesteps=300,
        finetuned_timesteps=150,
        finetuned_mask_ratio=0.75,
    ),
    # Salinas 微调配置。
    "Salinas": ExperimentConfig(
        dataset_name="Salinas",
        run_times=1,
        num_pc=100,
        train_num=20,
        patch_size=11,
        batch_size=80,
        lr=1e-3,
        epoch=100,
        pretrained_weights_path="./save/pretrained_weights/CHI_to_Salinas_pretrained_weights_patch11_bands100_timesteps300_mask75.pt",
        pretrained_timesteps=300,
        finetuned_timesteps=150,
        finetuned_mask_ratio=0.75,
    ),
    # Houston University 微调配置。
    "Houston": ExperimentConfig(
        dataset_name="Houston",
        run_times=1,
        num_pc=100,
        train_num=4,
        patch_size=11,
        batch_size=75,
        lr=3e-3,
        epoch=200,
        pretrained_weights_path="./save/pretrained_weights/CHI_to_Houston_pretrained_weights_patch11_bands100_timesteps300_mask75.pt",
        pretrained_timesteps=300,
        finetuned_timesteps=100,
        finetuned_mask_ratio=0.75,
    ),
    # Indian Pines 微调配置。
    "IP": ExperimentConfig(
        dataset_name="IP",
        run_times=1,
        num_pc=100,
        train_num=5,
        patch_size=11,
        batch_size=45,
        lr=1e-3,
        epoch=150,
        pretrained_weights_path="./save/pretrained_weights/CHI_to_IP_pretrained_weights_patch11_bands100_timesteps300_mask75.pt",
        pretrained_timesteps=300,
        finetuned_timesteps=100,
        finetuned_mask_ratio=0.75,
    ),
    # Houston 2018 微调配置。
    "Houston18": ExperimentConfig(
        dataset_name="Houston18",
        run_times=1,
        num_pc=36,
        train_num=4,
        patch_size=11,
        batch_size=75,
        lr=3e-3,
        epoch=200,
        pretrained_weights_path="./save/pretrained_weights/Houston18_pretrained_weights_patch11_pc36_timesteps200_mask75.pt",
        pretrained_timesteps=200,
        finetuned_timesteps=100,
        finetuned_mask_ratio=0.75,
    ),
}

PRETRAIN_CONFIGS: Dict[str, PretrainConfig] = {
    # 预训练固定使用 CHI/Chikusei 作为源域，目标域由命令行 --target 指定。
    "CHI_TO_TARGET": PretrainConfig(
        source_dataset="CHI",
        target_choices=("PU", "IP", "Salinas", "Houston"),
        n_bands=100,
        patch_size=11,
        batch_size=512,
        lr=1e-3,
        epoch=300,
        mask_ratio=0.75,
        timesteps=300,
    ),
}

# 多次 few-shot 划分使用的随机种子，保证实验可复现并支持均值/方差统计。
# DEFAULT_SEEDS = (1330,)
DEFAULT_SEEDS = (1330, 1220, 1336, 1337, 1224)
