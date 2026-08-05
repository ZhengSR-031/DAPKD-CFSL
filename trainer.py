# -*- coding: utf-8 -*-
"""跨域小样本微调训练模块。

本模块实现 DAPKD-CFSL 的微调阶段：
1. 源域采用 Chikusei，并参考 TEFSL 从 Chikusei_imdb_128.pickle 读取 patch 样本。
2. 目标域采用当前实验数据集的 few-shot 标注样本，并增强为 class -> patch list。
3. 源域和目标域都按 episode 采样 support/query，使用原型分类损失训练学生网络。
4. 预训练 ConditionalTransformer 作为教师网络，冻结后提供目标域原型蒸馏监督。
5. 历史学生网络使用 EMA 更新，用于局部对比蒸馏。
"""

import copy
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import generate_batch, linear_beta_schedule
from dataset_metadata import dataset_path


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINT_DIR = Path('./save/models')


def set_random_seed(seed: int) -> None:
    """固定 Python、NumPy 和 PyTorch 随机种子，保证实验可复现。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clear_pt_files(directory: Path) -> None:
    """清理微调阶段产生的 checkpoint 文件，避免测试时误加载旧模型。"""

    directory.mkdir(parents=True, exist_ok=True)
    for file_path in directory.glob('*.pt'):
        file_path.unlink()


def get_model(dim, num_class, patch_size, pretrained_weights_path):
    """构建学生网络，并加载预训练 ConditionalTransformer 编码器权重。

    num_class 参数保留用于兼容旧入口；原型分类不再使用固定分类头。
    """

    del num_class
    from model import ConditionalTransformerFeatureExtractor

    model = ConditionalTransformerFeatureExtractor(dim=dim, patch_size=patch_size)
    state_dict = torch.load(pretrained_weights_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    return model


def _build_teacher(dim, patch_size, pretrained_weights_path):
    """构建冻结教师网络，教师网络只提供目标域弱增强原型。"""

    from model import ConditionalTransformerFeatureExtractor

    teacher = ConditionalTransformerFeatureExtractor(dim=dim, patch_size=patch_size)
    state_dict = torch.load(pretrained_weights_path, map_location=device)
    teacher.load_state_dict(state_dict, strict=False)
    teacher = teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    return teacher


def _fit_patch_size(patch, patch_size):
    """将 HWC 格式 patch 中心裁剪或反射填充到指定 patch_size。"""

    h, w, _ = patch.shape
    if h > patch_size or w > patch_size:
        top = max(0, (h - patch_size) // 2)
        left = max(0, (w - patch_size) // 2)
        patch = patch[top:top + patch_size, left:left + patch_size, :]

    h, w, _ = patch.shape
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h > 0 or pad_w > 0:
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        patch = np.pad(
            patch,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode='reflect',
        )
    return patch


def _prepare_source_domain(dataset_name, n_bands, patch_size, max_samples_per_class=200):
    """按 TEFSL 方式读取 Chikusei pickle，并整理为 class -> patch list。"""

    pickle_path = Path(dataset_path[dataset_name]['corrected']).with_name('Chikusei_imdb_128.pickle')
    if not pickle_path.exists():
        raise FileNotFoundError('Chikusei source pickle not found: {}'.format(pickle_path))

    with pickle_path.open('rb') as handle:
        source_imdb = pickle.load(handle)

    data_train = np.asarray(source_imdb['data'])
    labels_train = np.asarray(source_imdb['Labels'], dtype=np.int64).reshape(-1)
    if data_train.shape[-1] < n_bands:
        raise ValueError(
            'Chikusei source pickle has {} bands, fewer than requested {}.'.format(data_train.shape[-1], n_bands)
        )

    label_encoder = {label: idx for idx, label in enumerate(sorted(set(labels_train.tolist())))}
    class_to_patches = {}
    for label, patch in zip(labels_train, data_train):
        mapped_label = label_encoder[int(label)]
        patch = np.asarray(patch[..., :n_bands], dtype=np.float32)
        patch = _fit_patch_size(patch, patch_size)
        class_to_patches.setdefault(mapped_label, []).append(patch)

    return {
        label: np.asarray(patches[:max_samples_per_class], dtype=np.float32)
        for label, patches in class_to_patches.items()
        if len(patches) >= max_samples_per_class
    }


def _class_index_map(Y, candidate_indices=None):
    """把一维像素索引按类别整理，忽略标签为 0 的背景像素。"""

    y_flat = Y.reshape(-1)
    if candidate_indices is None:
        candidate_indices = np.where(y_flat > 0)[0]
    else:
        candidate_indices = np.asarray(candidate_indices)
        candidate_indices = candidate_indices[y_flat[candidate_indices] > 0]

    class_to_indices = {}
    for label in np.unique(y_flat[candidate_indices]):
        class_to_indices[int(label)] = candidate_indices[y_flat[candidate_indices] == label]
    return class_to_indices


def _to_channel_first(patches):
    """兼容 TEFSL 的 HWC patch 和本项目 generate_batch 输出的 CHW patch。"""

    if patches.ndim != 4:
        raise ValueError('episode patches should be a 4D array.')
    if patches.shape[1] == patches.shape[2] and patches.shape[-1] != patches.shape[1]:
        return np.transpose(patches, (0, 3, 1, 2))
    return patches


def _prepare_target_metatrain_data(X, Y, train_set, dataset_name, patch_size, repeat_times=20):
    """参考 TEFSL，将目标域 few-shot 训练样本增强为 class -> patch list。"""

    target_metatrain = {}
    for _ in range(repeat_times):
        loader = generate_batch(
            train_set,
            X,
            Y,
            dataset_name=dataset_name,
            patch_size=patch_size,
            batch_size=max(1, train_set.size),
            shuffle=True,
            mode='train',
            augment=True,
        )
        patches, labels = next(loader)
        labels = labels.reshape(-1).astype(np.int64)
        for label, patch in zip(labels, patches):
            target_metatrain.setdefault(int(label), []).append(np.asarray(patch, dtype=np.float32))

    return {
        label: np.asarray(patches, dtype=np.float32)
        for label, patches in target_metatrain.items()
        if len(patches) > 0
    }


def _sample_patch_episode(class_to_patches, n_way, n_shot, n_query):
    """从 class -> patch list 中采样一个 N-way K-shot episode。"""

    labels = list(class_to_patches.keys())
    n_way = min(n_way, len(labels))
    chosen_labels = random.sample(labels, n_way)
    support_patches, query_patches = [], []
    support_labels, query_labels = [], []

    for mapped_label, label in enumerate(chosen_labels):
        patches = class_to_patches[label]
        required = n_shot + n_query
        replace = patches.shape[0] < required
        sampled_ids = np.random.choice(np.arange(patches.shape[0]), size=required, replace=replace)
        sampled = patches[sampled_ids]
        support_patches.extend(sampled[:n_shot])
        query_patches.extend(sampled[n_shot:])
        support_labels.extend([mapped_label] * n_shot)
        query_labels.extend([mapped_label] * n_query)

    support_patches = _to_channel_first(np.asarray(support_patches, dtype=np.float32))
    query_patches = _to_channel_first(np.asarray(query_patches, dtype=np.float32))
    return (
        torch.tensor(support_patches, dtype=torch.float32),
        torch.tensor(support_labels, dtype=torch.long),
        torch.tensor(query_patches, dtype=torch.float32),
        torch.tensor(query_labels, dtype=torch.long),
        n_way,
    )


def _make_mask(batch_size, num_tokens, mask_ratio, device_):
    """生成 token mask，中心像素 token 始终可见。"""

    if mask_ratio <= 0:
        return torch.zeros((batch_size, num_tokens), dtype=torch.bool, device=device_)

    num_mask = min(num_tokens - 1, int(num_tokens * mask_ratio))
    base = np.concatenate(([1] * num_mask, [0] * (num_tokens - num_mask - 1)), axis=0)
    masks = []
    for _ in range(batch_size):
        permuted = np.random.permutation(base)
        masks.append(np.insert(permuted, num_tokens // 2, 0))
    return torch.tensor(np.asarray(masks), dtype=torch.bool, device=device_)


def _noise_schedule(pretrained_timesteps):
    """构建扩散加噪所需的累计 alpha 系数。"""

    if pretrained_timesteps <= 0:
        one = torch.ones(1, dtype=torch.float32, device=device)
        zero = torch.zeros(1, dtype=torch.float32, device=device)
        return one, zero

    betas = linear_beta_schedule(timesteps=pretrained_timesteps).float().to(device)
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return torch.sqrt(alphas_cumprod), torch.sqrt(1. - alphas_cumprod)


def _patches_to_tokens(patches, max_timesteps, mask_ratio, sqrt_alpha, sqrt_one_minus_alpha):
    """把 channel-first patch 转为 token 序列，并按指定强度做 mask 和扩散加噪。"""

    patches = patches.to(device)
    batch_size, channels, height, width = patches.shape
    tokens = patches.reshape(batch_size, channels, -1).transpose(1, 2)
    mask = _make_mask(batch_size, height * width, mask_ratio, tokens.device)

    if max_timesteps <= 0:
        timesteps = torch.zeros(batch_size, dtype=torch.long, device=tokens.device)
        return tokens, timesteps, mask

    timesteps = torch.randint(0, max_timesteps, (batch_size,), dtype=torch.long, device=tokens.device)
    noise = torch.randn_like(tokens)
    scale_clean = sqrt_alpha.gather(0, timesteps).reshape(batch_size, 1, 1)
    scale_noise = sqrt_one_minus_alpha.gather(0, timesteps).reshape(batch_size, 1, 1)
    tokens = scale_clean * tokens + scale_noise * noise
    return tokens, timesteps, mask


def _extract_features(model, patches, max_timesteps, mask_ratio, sqrt_alpha, sqrt_one_minus_alpha):
    """使用 ConditionalTransformer 提取增强后的 CLS 特征。"""

    tokens, timesteps, mask = _patches_to_tokens(
        patches,
        max_timesteps=max_timesteps,
        mask_ratio=mask_ratio,
        sqrt_alpha=sqrt_alpha,
        sqrt_one_minus_alpha=sqrt_one_minus_alpha,
    )
    return model(tokens.float(), timesteps, mask)


def _compute_prototypes(features, labels, n_way):
    """按 support 标签计算每个类别的原型向量。"""

    prototypes = []
    for class_id in range(n_way):
        class_features = features[labels == class_id]
        prototypes.append(class_features.mean(dim=0))
    return torch.stack(prototypes, dim=0)


def _prototype_logits(query_features, prototypes):
    """使用负欧氏距离作为原型分类 logits。"""

    return -torch.cdist(query_features, prototypes, p=2)


def _global_prototype_loss(student_support_features, teacher_support_features, support_labels, n_way):
    """全局原型蒸馏：让学生目标域原型对齐教师目标域原型。"""

    student_proto = _compute_prototypes(student_support_features, support_labels, n_way)
    teacher_proto = _compute_prototypes(teacher_support_features, support_labels, n_way)
    return (1. - F.cosine_similarity(student_proto, teacher_proto.detach(), dim=1)).mean()


def _local_contrastive_loss(student_query_features, history_query_features, tau=0.2):
    """局部对比蒸馏：当前学生特征与历史学生同一样本特征为正样本。"""

    student_query_features = F.normalize(student_query_features, dim=1)
    history_query_features = F.normalize(history_query_features.detach(), dim=1)
    logits = torch.matmul(student_query_features, history_query_features.t()) / tau
    targets = torch.arange(student_query_features.size(0), dtype=torch.long, device=student_query_features.device)
    return F.cross_entropy(logits, targets)


def _update_history_model(history_model, student_model, ema_decay=0.99):
    """使用 EMA 更新历史学生网络。"""

    with torch.no_grad():
        for history_param, student_param in zip(history_model.parameters(), student_model.parameters()):
            history_param.data.mul_(ema_decay).add_(student_param.data, alpha=1. - ema_decay)


def train(model, X_PCAMirror, Y, train_set, dataset_name='PU', patch_size=9, batch_size=64, epoches=120,
          lr=1e-2, shuffle=True, pretrained_timesteps=200, finetuned_timesteps=100, finetuned_mask_ratio=0.75,
          pretrained_weights_path=None):
    """执行跨域小样本微调。

    shuffle 参数保留用于兼容旧接口；episode 内部独立随机采样。
    """

    del shuffle
    if pretrained_weights_path is None:
        raise ValueError('pretrained_weights_path is required for cross-domain prototype distillation.')

    start_time = time.time()
    model = model.to(device)
    teacher = _build_teacher(
        dim=model.patch_embed.in_features,
        patch_size=patch_size,
        pretrained_weights_path=pretrained_weights_path,
    )
    history_model = copy.deepcopy(model).to(device)
    history_model.eval()
    for param in history_model.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
    lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)
    sqrt_alpha, sqrt_one_minus_alpha = _noise_schedule(pretrained_timesteps)

    source_dataset = 'CHI'
    source_classes = _prepare_source_domain(source_dataset, model.patch_embed.in_features, patch_size)
    target_index_classes = _class_index_map(Y, candidate_indices=train_set)
    target_classes = _prepare_target_metatrain_data(
        X_PCAMirror,
        Y,
        train_set,
        dataset_name,
        patch_size,
        repeat_times=20,
    )

    if not source_classes:
        raise ValueError('Chikusei source domain has no usable classes.')
    if not target_classes:
        raise ValueError('Target domain has no usable few-shot classes.')

    n_way = min(len(source_classes), len(target_classes))
    n_shot = 1
    n_query = 19
    weak_mask_ratio = min(0.15, finetuned_mask_ratio * 0.25)
    weak_timesteps = max(1, finetuned_timesteps // 4) if finetuned_timesteps > 0 else 0

    print(
        'CFSL setting | source: {} | target: {} | way: {} | shot: {} | query: {} | '
        'student mask: {:.2f} | teacher mask: {:.2f}'.format(
            source_dataset, dataset_name, n_way, n_shot, n_query, finetuned_mask_ratio, weak_mask_ratio
        )
    )

    train_loss_list = []
    for epoch in range(epoches):
        epoch_start = time.time()
        model.train()
        domain_logs = []

        for domain_name in ('source', 'target'):
            episode_classes = source_classes if domain_name == 'source' else target_classes
            support_patches, support_y, query_patches, query_y, episode_way = _sample_patch_episode(
                episode_classes,
                n_way=n_way,
                n_shot=n_shot,
                n_query=n_query,
            )

            support_y = support_y.to(device)
            query_y = query_y.to(device)

            student_support = _extract_features(
                model, support_patches, finetuned_timesteps, finetuned_mask_ratio,
                sqrt_alpha, sqrt_one_minus_alpha
            )
            student_query = _extract_features(
                model, query_patches, finetuned_timesteps, finetuned_mask_ratio,
                sqrt_alpha, sqrt_one_minus_alpha
            )
            prototypes = _compute_prototypes(student_support, support_y, episode_way)
            logits = _prototype_logits(student_query, prototypes)
            fsl_loss = F.cross_entropy(logits, query_y)

            global_loss = torch.zeros((), dtype=torch.float32, device=device)
            local_loss = torch.zeros((), dtype=torch.float32, device=device)
            if domain_name == 'target':
                with torch.no_grad():
                    teacher_support = _extract_features(
                        teacher, support_patches, weak_timesteps, weak_mask_ratio,
                        sqrt_alpha, sqrt_one_minus_alpha
                    )
                    history_query = _extract_features(
                        history_model, query_patches, weak_timesteps, weak_mask_ratio,
                        sqrt_alpha, sqrt_one_minus_alpha
                    )
                global_loss = _global_prototype_loss(student_support, teacher_support, support_y, episode_way)
                local_loss = _local_contrastive_loss(student_query, history_query)

            progress = (epoch + 1) / max(1, epoches)
            lambda_global = 1.0 * (1.0 - progress)
            lambda_local = 0.5 * progress
            total_loss = fsl_loss + lambda_global * global_loss + lambda_local * local_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            _update_history_model(history_model, model)

            domain_logs.append({
                'domain': domain_name,
                'total': float(total_loss.detach().cpu()),
                'fsl': float(fsl_loss.detach().cpu()),
                'global': float(global_loss.detach().cpu()),
                'local': float(local_loss.detach().cpu()),
            })

        lr_scheduler.step()
        avg_total = np.mean([item['total'] for item in domain_logs])
        avg_fsl = np.mean([item['fsl'] for item in domain_logs])
        avg_global = np.mean([item['global'] for item in domain_logs])
        avg_local = np.mean([item['local'] for item in domain_logs])
        train_loss_list.append([avg_total, avg_fsl, avg_global, avg_local])

        print(
            'Train | Epoch [{}/{}] | Loss: {:.6f} | FSL: {:.6f} | Global: {:.6f} | '
            'Local: {:.6f} | LR: {:.8f} | Time: {:.2f}s'.format(
                epoch + 1,
                epoches,
                avg_total,
                avg_fsl,
                avg_global,
                avg_local,
                lr_scheduler.get_last_lr()[0],
                time.time() - epoch_start,
            )
        )

        if epoch >= epoches - 3:
            CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), CHECKPOINT_DIR / ('epoch-' + str(epoch) + '.pt'))

    print('Training model consumes %.2f seconds' % (time.time() - start_time))
    return np.asarray(train_loss_list)
