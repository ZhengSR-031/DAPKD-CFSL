"""微调实验主入口。

通过命令行选择目标数据集，并调用 loop_train_test 完成训练、测试和结果保存。
同时保留旧版本的 PU_experiment 等函数，方便已有脚本继续调用。
"""

import argparse

from experiment_config import EXPERIMENT_CONFIGS, ExperimentConfig
from loop_train_test import loop_train_test


def _config_from_legacy_hp(dataset_name: str, hp: dict) -> ExperimentConfig:
    """把旧版字典形式的超参数转换为新的类型化配置对象。"""

    return ExperimentConfig(
        dataset_name=dataset_name,
        run_times=hp.get("run_times"),
        num_pc=hp.get("num_PC"),
        train_num=hp.get("train_num"),
        patch_size=hp.get("patch_size"),
        batch_size=hp.get("batch_size"),
        lr=hp.get("lr"),
        epoch=hp.get("epoch"),
        pretrained_weights_path=hp.get("pretrained_weights_path"),
        pretrained_timesteps=hp.get("pretrained_timesteps"),
        finetuned_timesteps=hp.get("finetuned_timesteps"),
        finetuned_mask_ratio=hp.get("finetuned_mask_ratio"),
    )


def run_experiment(config: ExperimentConfig) -> None:
    """根据配置启动一次完整的目标域微调实验。"""

    loop_train_test(
        dataset_name=config.dataset_name,
        run_times=config.run_times,
        num_PC=config.num_pc,
        train_num=config.train_num,
        patch_size=config.patch_size,
        batch_size=config.batch_size,
        lr=config.lr,
        epoch=config.epoch,
        pretrained_weights_path=config.pretrained_weights_path,
        pretrained_timesteps=config.pretrained_timesteps,
        finetuned_timesteps=config.finetuned_timesteps,
        finetuned_mask_ratio=config.finetuned_mask_ratio,
    )


def PU_experiment(hp: dict) -> None:
    """兼容旧接口：运行 PU 数据集实验。"""

    run_experiment(_config_from_legacy_hp("PU", hp))


def Salinas_experiment(hp: dict) -> None:
    """兼容旧接口：运行 Salinas 数据集实验。"""

    run_experiment(_config_from_legacy_hp("Salinas", hp))


def HU_experiment(hp: dict) -> None:
    """兼容旧接口：运行 Houston 数据集实验。"""

    run_experiment(_config_from_legacy_hp("Houston", hp))


def IP_experiment(hp: dict) -> None:
    """兼容旧接口：运行 Indian Pines 数据集实验。"""

    run_experiment(_config_from_legacy_hp("IP", hp))


def HU18_experiment(hp: dict) -> None:
    """兼容旧接口：运行 Houston18 数据集实验。"""

    run_experiment(_config_from_legacy_hp("Houston18", hp))


def parse_args() -> argparse.Namespace:
    """解析命令行参数，选择需要微调和评估的数据集。"""

    parser = argparse.ArgumentParser(description="Fine-tune and evaluate DAPKD on one HSI dataset.")
    parser.add_argument(
        "--dataset",
        default="PU",
        choices=sorted(EXPERIMENT_CONFIGS),
        help="Dataset preset to run.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    # 命令行入口：python main.py --dataset PU
    args = parse_args()
    run_experiment(EXPERIMENT_CONFIGS[args.dataset])
