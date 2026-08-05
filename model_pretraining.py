# -*- coding: utf-8 -*-
"""自监督预训练入口。

预训练使用 CHI/Chikusei 作为源域，并通过命令行选择一个目标域未标记数据集。
数据不做 PCA，只取前 100 个原始光谱波段，训练目标为扩散去噪和 masked autoencoding。
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from data import HSI_FirstBandsProcessing, linear_beta_schedule
from experiment_config import PRETRAIN_CONFIGS, PretrainConfig
from model import DAPKD_pretrain


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRETRAINED_WEIGHT_DIR = Path("./save/pretrained_weights")


def data_augmentation(patch):
    """对未标记 patch 随机翻转或转置，用于自监督预训练增强。"""

    def vertical_rotation(patch):
        return np.flip(patch, axis=0)

    def horizontal_rotation(patch):
        return np.flip(patch, axis=1)

    def transpose(patch):
        return patch.transpose((1, 0, 2))

    patch = vertical_rotation(patch) if np.random.choice([0, 1], p=[1 / 2, 1 / 2]) else patch
    patch = horizontal_rotation(patch) if np.random.choice([0, 1], p=[1 / 2, 1 / 2]) else patch
    patch = transpose(patch) if np.random.choice([0, 1], p=[1 / 2, 1 / 2]) else patch
    return patch


def generate_batch(X, batch_size=64, patch_size=7, shuffle=True):
    """从单个 HSI 数据集中生成 channel-first 的未标记 patch batch。"""

    row, col, band = X.shape
    X = X.astype(np.float32)
    sample = np.ones((row - patch_size + 1, col - patch_size + 1))
    num_samples = int(sample.sum())
    patch_radius = patch_size // 2
    sample = np.pad(sample, ((patch_radius, patch_radius), (patch_radius, patch_radius)), "constant")
    sample = sample.reshape((row * col, -1))
    sequence = np.where(sample != 0)[0]

    if shuffle:
        random_state = np.random.RandomState()
        random_state.shuffle(sequence)

    for i in range(0, num_samples, batch_size):
        batch_i = sequence[np.arange(i, min(num_samples, i + batch_size))]
        batch_i_row = np.floor(batch_i * 1.0 / col).astype(np.int32)
        batch_i_col = (batch_i - batch_i_row * col).astype(np.int32)
        upper_edge, bottom_edge = (batch_i_row - patch_radius), (batch_i_row + patch_radius + 1)
        left_edge, right_edge = (batch_i_col - patch_radius), (batch_i_col + patch_radius + 1)

        patches = []
        for j in range(batch_i.size):
            patch = X[upper_edge[j]: bottom_edge[j], left_edge[j]: right_edge[j], :]
            patches.append(data_augmentation(patch))
        patches = np.array(patches)
        yield np.transpose(patches, (0, 3, 1, 2))


def generate_multi_domain_batches(data_items, batch_size=64, patch_size=7, shuffle=True, source_target=0,
                                  domain_switch_interval=10):
    """生成完整滑窗 batch，并可按固定 step 块在源域/目标域之间轮换。"""

    if source_target == 1 and len(data_items) >= 2:
        iterators = [
            [domain_name, generate_batch(X, batch_size=batch_size, patch_size=patch_size, shuffle=shuffle), False]
            for domain_name, X in data_items
        ]
        active_count = len(iterators)
        step = 0
        while active_count > 0:
            domain_index = (step // domain_switch_interval) % len(iterators)
            domain_name, iterator, exhausted = iterators[domain_index]
            if exhausted:
                step += domain_switch_interval
                continue
            try:
                x = next(iterator)
            except StopIteration:
                iterators[domain_index][2] = True
                active_count -= 1
                step += domain_switch_interval
                continue
            yield domain_name, x
            step += 1
        return

    for domain_name, X in data_items:
        for x in generate_batch(X, batch_size=batch_size, patch_size=patch_size, shuffle=shuffle):
            yield domain_name, x


def sample_random_batch(X, batch_size=64, patch_size=7):
    """从单个 HSI 数据集中随机抽取一个 mini-batch，不预先枚举全部滑窗 patch。"""

    row, col, band = X.shape
    X = X.astype(np.float32)
    patch_radius = patch_size // 2

    if row < patch_size or col < patch_size:
        raise ValueError(
            "Input HSI spatial size {}x{} is smaller than patch_size={}.".format(row, col, patch_size)
        )

    # 合法中心点范围与 generate_batch 的完整滑窗模式保持一致。
    batch_i_row = np.random.randint(patch_radius, row - patch_radius, size=batch_size)
    batch_i_col = np.random.randint(patch_radius, col - patch_radius, size=batch_size)

    patches = []
    for r, c in zip(batch_i_row, batch_i_col):
        patch = X[r - patch_radius: r + patch_radius + 1, c - patch_radius: c + patch_radius + 1, :]
        patches.append(data_augmentation(patch))
    patches = np.array(patches)
    return np.transpose(patches, (0, 3, 1, 2))


def generate_epoch_batches(data_items, batch_size=64, patch_size=7, steps_per_epoch=200, source_target=1,
                           domain_switch_interval=10):
    """生成一个 epoch 的训练 batch。

    steps_per_epoch <= 0 时，完整扫描 CHI 和目标域所有滑窗 patch；source_target=1 时按固定 step 块轮换域。
    steps_per_epoch > 0 时，每个 epoch 只随机抽取固定数量的 mini-batch。
    source_target == 1 时，每 domain_switch_interval 个 step 切换一次源域/目标域，且第 1 个块抽源域。
    """

    if steps_per_epoch <= 0:
        yield from generate_multi_domain_batches(
            data_items,
            batch_size=batch_size,
            patch_size=patch_size,
            source_target=source_target,
            domain_switch_interval=domain_switch_interval,
        )
        return

    if len(data_items) == 0:
        raise ValueError("data_items must contain at least one domain.")

    for step in range(steps_per_epoch):
        if source_target == 1 and len(data_items) >= 2:
            domain_index = (step // domain_switch_interval) % len(data_items)
        else:
            domain_index = np.random.randint(0, len(data_items))

        domain_name, X = data_items[domain_index]
        x = sample_random_batch(X, batch_size=batch_size, patch_size=patch_size)
        yield domain_name, x


def pretrain(model, data_items, run_name, patch_size=9, batch_size=64, epoches=10, lr=1e-2, mask_ratio=0.75,
             timesteps=200, steps_per_epoch=200, source_target=1):
    """在源域和单个目标域的未标记数据上预训练 DAPKD。"""

    train_loss_list = []
    domain_loss_history = {domain_name: [] for domain_name, _ in data_items}
    loss_func = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)

    model.train()
    model = model.to(device)
    print("Pre-training starts on %s" % device)
    if steps_per_epoch > 0:
        print(
            "Training mode: random mini-batch sampling, steps_per_epoch={}, source_target={}".format(
                steps_per_epoch, source_target
            )
        )
    else:
        print("Training mode: full sliding-window scan for all source/target patches.")

    betas = linear_beta_schedule(timesteps=timesteps) if timesteps > 0 else 0.
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0) if timesteps > 0 else torch.Tensor([1.])
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)

    start_time = time.time()
    min_loss = 1e6
    for epoch in range(epoches):
        # steps_per_epoch > 0 时只随机抽固定数量 mini-batch；<= 0 时恢复完整滑窗扫描。
        train_loader = generate_epoch_batches(
            data_items,
            patch_size=patch_size,
            batch_size=batch_size,
            steps_per_epoch=steps_per_epoch,
            source_target=source_target,
        )
        epoch_loss1 = 0
        epoch_loss2 = 0
        total_steps = 0
        domain_loss_sum = {domain_name: [0.0, 0.0, 0] for domain_name, _ in data_items}
        for step, (domain_name, x) in enumerate(train_loader):
            total_steps = step + 1
            x = torch.Tensor(x)
            B, C, H, W = x.shape

            # 保留中心 token，随机 mask 周围空间上下文 token。
            num_tokens = H * W
            elements = np.concatenate(
                ([1] * int(num_tokens * mask_ratio), [0] * (num_tokens - int(num_tokens * mask_ratio) - 1)),
                axis=0,
            )
            mask = []
            for _ in range(B):
                elements = np.random.permutation(elements)
                mask.append(np.insert(elements, num_tokens // 2, 0))
            mask = torch.Tensor(np.array(mask)).bool()

            x = x.reshape(B, C, -1).transpose(1, 2)
            # 按随机扩散步给输入 token 加噪，模型需要恢复可见 token 和 mask token。
            timestep = torch.randint(0, timesteps, (B,)).long() if timesteps > 0 else torch.zeros(B).long()
            noise = torch.randn_like(x)
            x_noise = sqrt_alphas_cumprod.gather(-1, timestep).reshape(B, *((1,) * 2)) * x + \
                sqrt_one_minus_alphas_cumprod.gather(-1, timestep).reshape(B, *((1,) * 2)) * noise

            x_vis = x[~mask].reshape(B, -1, C)
            x_mask = x[mask].reshape(B, -1, C)
            x_noise, timestep = x_noise.to(device), timestep.to(device)
            x_vis, x_mask = x_vis.to(device), x_mask.to(device)

            denoise, reconstruct = model(x_noise.float(), timestep, mask.to(device))
            optimizer.zero_grad()
            loss_dfs = loss_func(denoise, x_vis)
            loss_mae = loss_func(reconstruct, x_mask)
            epoch_loss1 += loss_dfs.item()
            epoch_loss2 += loss_mae.item()
            loss = loss_dfs + loss_mae
            loss.backward()
            optimizer.step()
            domain_loss_sum[domain_name][0] += loss_dfs.item()
            domain_loss_sum[domain_name][1] += loss_mae.item()
            domain_loss_sum[domain_name][2] += 1
            if (step + 1) % 10 == 0:
                print(
                    f"Epoch [{epoch + 1}/{epoches}] | Step [{step + 1}] | Domain [{domain_name}] | "
                    f"Loss_Diffusion: {loss_dfs.item():.4f} | Loss_MAE: {loss_mae.item():.4f}"
                )

        if total_steps == 0:
            raise RuntimeError("No training batch was generated. Please check dataset size and patch_size.")

        lr_scheduler.step()
        for domain_name, (loss1_sum, loss2_sum, count) in domain_loss_sum.items():
            if count > 0:
                domain_loss_history[domain_name].append([loss1_sum / count, loss2_sum / count])
                print(
                    "domain: {}\tsteps: {}\tloss_diffusion: {}\tloss_mae: {}".format(
                        domain_name, count, loss1_sum / count, loss2_sum / count
                    )
                )
        print(
            "epoch: {}\tlr: {}\tloss_diffusion: {}\tloss_mae: {}".format(
                epoch + 1, lr_scheduler.get_last_lr()[0], epoch_loss1 / total_steps, epoch_loss2 / total_steps
            )
        )
        train_loss_list.append([epoch_loss1 / total_steps, epoch_loss2 / total_steps])
        if np.sum(train_loss_list[-1]) < min_loss:
            # 以 diffusion loss + MAE loss 的总和作为保存最佳预训练权重的标准。
            min_loss = np.sum(train_loss_list[-1])
            PRETRAINED_WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
            weight_path = PRETRAINED_WEIGHT_DIR / (
                run_name + "_pretrained_weights_patch{}_bands{}_timesteps{}_mask{}.pt".format(
                    int(patch_size), int(data_items[0][1].shape[-1]), int(timesteps), int(mask_ratio * 100)
                )
            )
            torch.save(model.state_dict(), weight_path)
            print("Save model weights from epoch {}".format(epoch + 1))

    train_loss_list = np.array(train_loss_list)
    plt.plot(train_loss_list[:, 0])
    plt.savefig(
        run_name + "_loss1_patch{}_bands{}_timesteps{}_mask{}.png".format(
            int(patch_size), int(data_items[0][1].shape[-1]), int(timesteps), int(mask_ratio * 100)
        )
    )
    plt.show()
    plt.plot(train_loss_list[:, 1])
    plt.savefig(
        run_name + "_loss2_patch{}_bands{}_timesteps{}_mask{}.png".format(
            int(patch_size), int(data_items[0][1].shape[-1]), int(timesteps), int(mask_ratio * 100)
        )
    )
    plt.show()

    loss_report_path = PRETRAINED_WEIGHT_DIR / (
        run_name + "_pretrain_loss_patch{}_bands{}_timesteps{}_mask{}.txt".format(
            int(patch_size), int(data_items[0][1].shape[-1]), int(timesteps), int(mask_ratio * 100)
        )
    )
    PRETRAINED_WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
    # 同时保存整体 loss 和各 domain 的 loss，方便检查源域/目标域训练是否均衡。
    lines = ["epoch,loss_diffusion,loss_mae"]
    lines.extend(["{},{},{}".format(i + 1, item[0], item[1]) for i, item in enumerate(train_loss_list)])
    for domain_name, losses in domain_loss_history.items():
        lines.append("")
        lines.append("domain={}".format(domain_name))
        lines.append("epoch,loss_diffusion,loss_mae")
        lines.extend(["{},{},{}".format(i + 1, item[0], item[1]) for i, item in enumerate(losses)])
    loss_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("Training model consumes %.2f seconds" % (time.time() - start_time))


def run_pretrain_for_target(config: PretrainConfig, target_dataset: str, steps_per_epoch: int = 200,
                            source_target: int = 1) -> None:
    """加载 Chikusei 和一个目标域未标记数据，并启动预训练。"""

    dataset_names = (config.source_dataset, target_dataset)
    run_name = "{}_to_{}".format(config.source_dataset, target_dataset)
    data_items = []
    for dataset_name in dataset_names:
        # 预训练阶段不使用标签，也不做 PCA，只保留前 n_bands 个原始光谱波段。
        X, shape = HSI_FirstBandsProcessing(dataset_name=dataset_name, n_bands=config.n_bands, normalize=True)
        data_items.append((dataset_name, X))
        print("Loaded {} without PCA: shape={}".format(dataset_name, shape))

    model = DAPKD_pretrain(dim=config.n_bands, patch_size=config.patch_size)

    # ================= 输出模型参数量和 FLOPs =================
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model Parameters: Total = {total_params / 1e6:.4f} M | Trainable = {trainable_params / 1e6:.4f} M")

    try:
        from thop import profile
        # 根据 pretrain 函数中的前向传播逻辑构建对应的 dummy input
        # x_noise: (B, H*W, C), timestep: (B,), mask: (B, H*W)
        dummy_x = torch.randn(1, config.patch_size ** 2, config.n_bands)
        dummy_t = torch.zeros(1).long()
        dummy_mask = torch.zeros(1, config.patch_size ** 2).bool()

        # 使用 thop 计算 FLOPs，默认输出 MACs (乘加累积操作)，FLOPs 约等于 MACs * 2
        macs, _ = profile(model, inputs=(dummy_x, dummy_t, dummy_mask), verbose=False)
        print(f"Model FLOPs (G): {(macs * 2) / 1e9:.4f} G")
    except ImportError:
        print("Tip: Install 'thop' (pip install thop) to calculate FLOPs automatically.")
    # =========================================================

    pretrain(
        model,
        data_items,
        run_name=run_name,
        patch_size=config.patch_size,
        batch_size=config.batch_size,
        epoches=config.epoch,
        lr=config.lr,
        mask_ratio=config.mask_ratio,
        timesteps=config.timesteps,
        steps_per_epoch=steps_per_epoch,
        source_target=source_target,
    )


def parse_args() -> argparse.Namespace:
    """解析预训练命令行参数，目标域通过 --target 选择。"""

    parser = argparse.ArgumentParser(description="Self-supervised DAPKD pre-training for HSI datasets.")
    parser.add_argument(
        "--config",
        default="CHI_TO_TARGET",
        choices=sorted(PRETRAIN_CONFIGS),
        help="Pre-training preset to run.",
    )
    parser.add_argument(
        "--target",
        default="Salinas",
        choices=PRETRAIN_CONFIGS["CHI_TO_TARGET"].target_choices,
        help="Target-domain unlabeled dataset paired with Chikusei.",
    )
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=200,
        help="Random mini-batch steps per epoch. Use <=0 to scan all sliding-window patches.",
    )
    parser.add_argument(
        "--source-target",
        type=int,
        default=1,
        help="Use 1 to alternate source/target batches every 10 steps in each epoch. The first block uses the source domain.",
    )
    return parser.parse_args()



if __name__ == "__main__":
    # 示例：
    # python model_pretraining.py --target PU --steps-per-epoch 200
    # python model_pretraining.py --target PU --steps-per-epoch 0
    args = parse_args()
    run_pretrain_for_target(
        PRETRAIN_CONFIGS[args.config],
        args.target,
        steps_per_epoch=args.steps_per_epoch,
        source_target=args.source_target,
    )


