import scipy.io as sio
import numpy as np
from sklearn.decomposition import PCA
import os
import cv2
import hdf5storage
from dataset_metadata import (
    color_map_dict,
    dataset_class_dict,
    dataset_name_dict,
    dataset_path,
    dataset_size_dict,
    false_color_dict,
    true_color_dict,
)


# 本文件负责高光谱数据加载、PCA 缓存、无 PCA 前 100 波段读取、
# 镜像填充、patch 生成、数据增强以及 few-shot 样本划分。


def _numeric_array_score(value):
    """给候选数值数组打分，用于从 MATLAB struct 中挑出真正的标签矩阵。"""

    if value is None:
        return -1
    value = np.asarray(value).squeeze()
    if value.size == 0 or not np.issubdtype(value.dtype, np.number):
        return -1
    if value.ndim < 2:
        return -1
    return value.size


def _unwrap_numeric_array(value, max_depth=8):
    """递归剥离 scipy/hdf5storage 读取出的 MATLAB struct/object，返回数值矩阵。

    Chikusei 的 GT 文件经常被读成 np.void 或 object array，不能直接与 0 比较。
    该函数会遍历 struct 字段和 object 元素，选择面积最大的二维数值数组作为标签。
    """

    if max_depth <= 0:
        return None

    if isinstance(value, dict):
        for key in ('GT', 'gt', 'groundtruth', 'ground_truth', 'label', 'labels'):
            if key in value:
                unwrapped = _unwrap_numeric_array(value[key], max_depth=max_depth - 1)
                if unwrapped is not None:
                    return unwrapped
        candidates = [
            _unwrap_numeric_array(v, max_depth=max_depth - 1)
            for k, v in value.items()
            if not str(k).startswith('__')
        ]
        candidates = [item for item in candidates if item is not None]
        return max(candidates, key=_numeric_array_score) if candidates else None

    if isinstance(value, np.void):
        candidates = [
            _unwrap_numeric_array(value[name], max_depth=max_depth - 1)
            for name in (value.dtype.names or [])
        ]
        candidates = [item for item in candidates if item is not None]
        return max(candidates, key=_numeric_array_score) if candidates else None

    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.number):
            return np.asarray(value).squeeze()

        candidates = []
        if value.dtype.names:
            candidates.extend(
                _unwrap_numeric_array(value[name], max_depth=max_depth - 1)
                for name in value.dtype.names
            )
        if value.dtype.kind in ('O', 'V'):
            candidates.extend(
                _unwrap_numeric_array(item, max_depth=max_depth - 1)
                for item in value.reshape(-1)
            )
        candidates = [item for item in candidates if item is not None]
        return max(candidates, key=_numeric_array_score) if candidates else None

    return None


def load_dataset(dataset_name: str, key: int):
    """加载指定数据集的原始数据、校正数据或标签。

    key 遵循项目约定：0 表示 raw，1 表示 corrected，2 表示 ground truth。
    """
    kv = {0: 'raw',
          1: 'corrected',
          2: 'gt'}

    path_dict = dataset_path[dataset_name]
    file_path = path_dict[kv[key]]

    # 优先判断并处理 .npy 文件，避免把 NumPy 缓存误交给 .mat 读取逻辑。
    if file_path.endswith('.npy'):
        data = np.load(file_path)
        print(data.shape)
        return data
    # 如果不是 .npy，继续原有的 .mat 读取逻辑。
    try:
        data = sio.loadmat(file_path)
        # print(data) # 调试时可打开
        if dataset_name == 'CHI' and key == 2:  # 添加Chikusei处理
            gt = _unwrap_numeric_array(data)
            if gt is None:
                raise ValueError('Cannot parse Chikusei ground-truth labels from {}.'.format(file_path))
            return gt.astype(np.int64)
        for item in data.items():
            if type(item[1]) is np.ndarray:
                return item[1]
    except Exception:
        data = hdf5storage.loadmat(file_path)

        if dataset_name == 'GF_HHK' and key == 1:
            return np.transpose(data, (1, 2, 0))
        elif dataset_name == 'CHI' and key == 1:  # 添加Chikusei处理
            data = data['chikusei']
            return np.transpose(data, (1, 2, 0))
        elif dataset_name == 'CHI' and key == 2:
            gt = _unwrap_numeric_array(data)
            if gt is None:
                raise ValueError('Cannot parse Chikusei ground-truth labels from {}.'.format(file_path))
            return gt.astype(np.int64)
        elif dataset_name == 'Houston18':  # 兼容万一以后又用了 Houston18 的 .mat 版本
            # 提取高光谱数据
            if isinstance(data, dict) and 'houstonU' in data:
                data = data['houstonU']
            # 兼容 Ground Truth 标签提取（如果有其他 key）
            elif isinstance(data, dict):
                for k in data.keys():
                    if not str(k).startswith('__'):
                        data = data[k]
                        break
            return data
        else:
            # 兜底方案：如果其他数据集也是字典，自动脱一层壳
            if isinstance(data, dict):
                for k in data.keys():
                    if not str(k).startswith('__'):
                        data = data[k]
                        break
            return data


def pca_processing(data, n_pc: int, whiten=False):
    """沿光谱维执行 PCA 降维，并恢复为 HSI 图像立方体格式。"""
    h, w, c = data.shape
    data = np.reshape(data, (-1, c))
    print(data.shape)
    pca = PCA(n_components=n_pc, whiten=whiten)
    data = pca.fit_transform(data)
    print(data.shape)
    return np.reshape(data, (h, w, n_pc))


default_mirror_width = 35


def mirror_concatenate(x, mirror_width=default_mirror_width):
    """对 HSI 图像做镜像填充，保证边界像素也能裁出完整 patch。"""

    return cv2.copyMakeBorder(x, mirror_width, mirror_width, mirror_width, mirror_width, cv2.BORDER_REFLECT)


def HSI_LazyProcessing(dataset_name='PU', n_pc=16, no_processing=False, whiten=True):
    """加载标签并返回 PCA 降维后的 HSI 数据；已有缓存时直接读取缓存。"""

    # patch_radius = patch_size // 2
    Y = load_dataset(dataset_name, key=2)
    assert n_pc > 0
    if whiten:
        pca_file_path = './save/pca_result/' + dataset_name + '_mirror_pca_whiten.npy'
    else:
        pca_file_path = './save/pca_result/' + dataset_name + '_mirror_pca.npy'

    if no_processing:
        # 直接使用原始光谱，不做 PCA；输出会被展平为二维矩阵。
        X_extension = load_dataset(dataset_name, key=1)
        row, col, band = X_extension.shape
        X_extension = X_extension.reshape((row * col, -1)).astype(np.float32)
        X_extension = (X_extension - np.mean(X_extension, axis=0)) / np.std(X_extension, axis=0)
        Y = Y.reshape(row * col, -1)
        return X_extension, Y, [row, col, band]

    if os.path.exists(pca_file_path) and n_pc != 0:
        # 已存在 PCA 缓存时直接读取，并截取本次实验需要的主成分数量。
        X_extension = np.load(pca_file_path)
        X_extension = X_extension[..., :n_pc]
    else:
        # 无缓存时先计算 PCA，再保存到 save/pca_result，避免下次重复计算。
        if not os.path.exists('./save/pca_result'):
            os.makedirs('./save/pca_result')
        X = load_dataset(dataset_name, key=1)
        [row, col, band] = X.shape
        X = pca_processing(X, n_pc=band, whiten=whiten)
        np.save(pca_file_path, X)
        X_extension = X[..., :n_pc]

    row, col = Y.shape
    band = X_extension.shape[2]
    Y = Y.reshape(row * col, -1)

    return X_extension, Y, [row, col, band]


def HSI_FirstBandsProcessing(dataset_name='PU', n_bands=100, normalize=True):
    """不做 PCA，直接读取 HSI 图像并保留前 n_bands 个原始光谱波段。

    该函数用于自监督预训练：不需要标签，只使用未标记图像；每个数据集按波段独立
    标准化，以减弱源域和目标域之间的数值尺度差异。
    """

    assert n_bands > 0
    X = load_dataset(dataset_name, key=1)
    row, col, band = X.shape
    if band < n_bands:
        raise ValueError(
            '{} 只有 {} 个光谱波段，少于请求的 {} 个波段。'.format(dataset_name, band, n_bands)
        )

    X = X[..., :n_bands].astype(np.float32)
    if normalize:
        flat = X.reshape((-1, n_bands))
        mean = np.mean(flat, axis=0, keepdims=True)
        std = np.std(flat, axis=0, keepdims=True)
        std[std == 0] = 1.0
        X = ((flat - mean) / std).reshape((row, col, n_bands)).astype(np.float32)

    return X, [row, col, n_bands]


def data_augmentation(patch):
    """对单个 patch 随机翻转或转置，进行轻量级空间增强。"""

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


def generate_batch(train_test_set, X_PCAMirror, Y, dataset_name='PU', patch_size=9, batch_size=64,
                   shuffle=True, mode='train', augment=False):
    """按照样本索引生成 mini-batch，输出 channel-first patch 和从 0 开始的标签。"""

    num_samples = train_test_set.size
    row, col, band = dataset_size_dict.get(dataset_name)
    patch_radius = patch_size // 2

    # 自动检测并补充边界 padding，保证任意像素都能裁出完整 patch。
    # 计算传入的 X_PCAMirror 当前已经具有的 padding 大小。
    pad_h = (X_PCAMirror.shape[0] - row) // 2
    pad_w = (X_PCAMirror.shape[1] - col) // 2

    # 如果 padding 不足，就临时用镜像边界补齐。
    if pad_h < patch_radius or pad_w < patch_radius:
        pad_h_extra = max(0, patch_radius - pad_h)
        pad_w_extra = max(0, patch_radius - pad_w)
        import cv2  # 局部导入用于兼容旧代码路径。
        X_PCAMirror = cv2.copyMakeBorder(X_PCAMirror, pad_h_extra, pad_h_extra, pad_w_extra, pad_w_extra,
                                         cv2.BORDER_REFLECT)
        # 更新当前 padding 大小，后续裁剪时按新尺寸定位。
        pad_h += pad_h_extra
        pad_w += pad_w_extra
    set_idx = np.arange(train_test_set.size)
    if shuffle:
        random_state = np.random.RandomState()
        random_state.shuffle(set_idx)
    train_test_set = train_test_set[set_idx]

    for i in range(0, num_samples, batch_size):
        # batch_i 存储当前 batch 中的一维像素索引。
        batch_i = train_test_set[np.arange(i, min(num_samples, i + batch_size))]
        batch_i_row = np.floor(batch_i * 1.0 / col).astype(np.int32)
        batch_i_col = (batch_i - batch_i_row * col).astype(np.int32)

        patches = []
        for j in range(batch_i.size):
            # 依据实际 padding 大小精准切片。
            r_start = batch_i_row[j] + pad_h - patch_radius
            r_end = batch_i_row[j] + pad_h + patch_radius + 1
            c_start = batch_i_col[j] + pad_w - patch_radius
            c_end = batch_i_col[j] + pad_w + patch_radius + 1

            patch = X_PCAMirror[r_start: r_end, c_start: c_end, :]

            # 防御式处理：如果切片被截断，就用 reflect 方式补齐。
            if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
                diff_h = max(0, patch_size - patch.shape[0])
                diff_w = max(0, patch_size - patch.shape[1])
                patch = np.pad(patch, ((0, diff_h), (0, diff_w), (0, 0)), mode='reflect')

            patch = data_augmentation(patch) if mode == 'train' and augment else patch
            patches.append(patch)

        patches = np.array(patches)
        patches = np.transpose(patches, (0, 3, 1, 2))
        labels = Y[batch_i, :] - 1
        yield patches, labels


def linear_beta_schedule(timesteps, scale=1.0):
    """生成 DDPM 常用的线性 beta 噪声调度。"""
    import torch
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)


def split_train_test_set(Y, dataset_name='PU', train_num=5, batch_size=64, seed=0):
    """按照每类固定样本数划分 few-shot 训练集和测试集索引。"""
    if isinstance(train_num, int):
        train_num = [train_num] * len(dataset_class_dict.get(dataset_name))
    elif isinstance(train_num, list):
        pass

    n_class = Y.max()
    train_set, test_set = [], []

    random_state = np.random.RandomState(seed=seed)
    for i in range(1, n_class + 1):
        index = np.where(Y == i)[0]
        # n_data 用于判断当前类别样本量是否足够支撑指定的训练样本数。
        n_data = index.shape[0]
        random_state.shuffle(index)

        print('Preparing training samples -- ' + str(i) + ' - ' + str(n_class))
        if train_num[i - 1] * 2 > n_data:
            train_set.extend(index[:int(np.ceil(n_data / 2))])
            test_set.extend(index[int(np.ceil(n_data / 2)):])
        else:
            train_set.extend(index[:train_num[i - 1]])
            test_set.extend(index[train_num[i - 1]:])

    if len(train_set) < batch_size:
        train_batch_size = len(train_set)
    else:
        train_batch_size = batch_size

    train_set, test_set = np.array(train_set), np.array(test_set)
    train_step = int(np.ceil(train_set.size / train_batch_size))
    test_step = int(np.ceil(test_set.size / batch_size))

    # train_set and test_set represent the index of train samples and test samples
    return train_set, train_step, test_set, test_step
