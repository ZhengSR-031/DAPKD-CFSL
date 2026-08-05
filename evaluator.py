"""模型评估模块。

包含常规测试指标计算，以及整图 feature map 推理函数。
"""

import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

from data import (
    dataset_class_dict,
    dataset_size_dict,
    default_mirror_width,
    generate_batch,
    mirror_concatenate,
)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def test(model, X_PCAMirror, Y, test_set, dataset_name='PU', patch_size=9):
    """在测试集上评估模型，返回混淆矩阵、OA、AA、Kappa 和每类精度。"""

    y_pred = []
    y_true = []
    model = model.to(device)
    model.eval()
    start_time = time.time()
    with torch.no_grad():
        # 测试阶段不做数据增强，也不做 mask，使用完整 patch token 推理。
        test_loader = generate_batch(test_set, X_PCAMirror, Y,
                                     dataset_name=dataset_name,
                                     patch_size=patch_size, batch_size=1024,
                                     shuffle=False, mode='test')
        for x, y in test_loader:
            x = torch.Tensor(x)
            B, C, H, W = x.shape
            x = x.to(device)
            timesteps = torch.zeros(B).to(device)
            x = x.reshape(B, C, -1).transpose(1, 2)
            y_hat = model(x.float(), timesteps)
            y_pred.extend(y_hat.cpu().argmax(axis=1).tolist())
            y_true.extend(y.reshape(-1).tolist())

    print('Testing model consumes %.2f seconds' % (time.time() - start_time))

    class_dict = dataset_class_dict.get(dataset_name)
    # 将数字标签映射成类别名称，保证混淆矩阵按固定类别顺序统计。
    y_true = [class_dict[i] for i in y_true]
    y_pred = [class_dict[i] for i in y_pred]
    cm = confusion_matrix(y_true, y_pred, labels=class_dict)
    oa = accuracy_score(y_true, y_pred)
    mask = np.eye(cm.shape[0])
    acc_for_each_class = np.sum(cm * mask, axis=1) / np.sum(cm, axis=1)
    aa = acc_for_each_class.mean()
    kappa = cohen_kappa_score(y_true, y_pred)
    return cm, oa, aa, kappa, acc_for_each_class


def _extract_prototype_features(model, indices, X_PCAMirror, Y, dataset_name, patch_size, batch_size=1024):
    """批量提取原型分类所需的 CLS 特征。"""

    features = []
    labels = []
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        loader = generate_batch(
            indices,
            X_PCAMirror,
            Y,
            dataset_name=dataset_name,
            patch_size=patch_size,
            batch_size=batch_size,
            shuffle=False,
            mode='test',
        )
        for x, y in loader:
            x = torch.tensor(x, dtype=torch.float32, device=device)
            B, C, H, W = x.shape
            timesteps = torch.zeros(B, dtype=torch.long, device=device)
            x = x.reshape(B, C, -1).transpose(1, 2)
            feature = model(x, timesteps, mask=None)
            features.append(feature.cpu())
            labels.extend(y.reshape(-1).tolist())
    return torch.cat(features, dim=0), np.asarray(labels, dtype=np.int64)


def test_prototype(model, X_PCAMirror, Y, train_set, test_set, dataset_name='PU', patch_size=9, batch_size=1024):
    """使用目标域 support 原型进行 few-shot 测试。

    train_set 是目标域每类少量标注样本，用于构建类别原型；test_set 用于最终评估。
    """

    start_time = time.time()
    support_features, support_labels = _extract_prototype_features(
        model, train_set, X_PCAMirror, Y, dataset_name, patch_size, batch_size=batch_size
    )
    query_features, query_labels = _extract_prototype_features(
        model, test_set, X_PCAMirror, Y, dataset_name, patch_size, batch_size=batch_size
    )

    class_dict = dataset_class_dict.get(dataset_name)
    prototypes = []
    valid_class_ids = []
    for class_id in range(len(class_dict)):
        class_features = support_features[support_labels == class_id]
        if class_features.size(0) == 0:
            continue
        prototypes.append(class_features.mean(dim=0))
        valid_class_ids.append(class_id)

    if not prototypes:
        raise ValueError('target support set is empty, so few-shot prototypes cannot be built.')

    prototypes = torch.stack(prototypes, dim=0)
    distances = torch.cdist(query_features, prototypes, p=2)
    pred_position = torch.argmin(distances, dim=1).numpy()
    y_pred = [valid_class_ids[idx] for idx in pred_position.tolist()]
    y_true = query_labels.tolist()

    print('Prototype testing consumes %.2f seconds' % (time.time() - start_time))

    y_true = [class_dict[i] for i in y_true]
    y_pred = [class_dict[i] for i in y_pred]
    cm = confusion_matrix(y_true, y_pred, labels=class_dict)
    oa = accuracy_score(y_true, y_pred)
    mask = np.eye(cm.shape[0])
    acc_for_each_class = np.sum(cm * mask, axis=1) / np.maximum(np.sum(cm, axis=1), 1)
    aa = acc_for_each_class.mean()
    kappa = cohen_kappa_score(y_true, y_pred)
    return cm, oa, aa, kappa, acc_for_each_class


def lazy_test(model, X_PCAMirror, Y, dataset_name='PU', patch_size=9):
    """对整幅图逐像素推理，并把输出重新组织成 feature map。"""

    row, col, band = dataset_size_dict.get(dataset_name)
    test_set = np.arange(row * col)
    output_feature_map = []

    patch_radius = patch_size // 2
    # 整图推理时同样需要镜像填充，保证边界像素可裁出完整 patch。
    X_PCAMirror = mirror_concatenate(X_PCAMirror)
    b = default_mirror_width - patch_radius
    X_PCAMirror = X_PCAMirror[b: -b, b: -b]

    model = model.to(device)
    model.eval()
    with torch.no_grad():
        test_loader = generate_batch(test_set, X_PCAMirror, Y,
                                     dataset_name=dataset_name,
                                     patch_size=patch_size, batch_size=1024,
                                     shuffle=False, mode='test')

        for x, _ in test_loader:
            x = torch.Tensor(x)
            B, C, H, W = x.shape
            x = x.to(device)
            timesteps = torch.zeros(B).to(device)
            x = x.reshape(B, C, -1).transpose(1, 2)
            f = model(x.float(), timesteps)
            f = f.to("cpu").numpy()
            output_feature_map.append(f)

    output_feature_map = np.concatenate(output_feature_map, axis=0)
    print(output_feature_map.shape)
    output_feature_map = output_feature_map.reshape((row, col, -1))
    return output_feature_map
