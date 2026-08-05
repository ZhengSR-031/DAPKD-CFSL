"""可视化工具模块。

包含标签图、分类图、图例、t-SNE/PCA 可视化和真/伪彩色图生成等辅助函数。
这些函数主要用于论文作图和实验结果检查。
"""

import matplotlib.pyplot as plt
from matplotlib import patches
from data import *

palette = ["red", "green", "blue",
           "cyan", "magenta", "yellow", "black",
           "orange", "deepskyblue", "chocolate", "brown", "lime"]
symbol = ["o", "^", "s", "p", "H", "D", "*", "P", "x", "d", ">", "1"]


def linear_stretch(data, q):
    """对图像数据做百分位线性拉伸，增强可视化对比度。

    data 为原始图像数据；q 控制上下百分位截断强度。
    """
    if q < 0 or q >= 50:
        raise ValueError("Parameter q is out of range!")
    h = np.percentile(data, 100 - q)
    l = np.percentile(data, q)
    data = np.clip(data, a_min=l, a_max=h)
    data = (data - l) * 1.0 / (h - l)
    return data


def draw_gt_picture(dataset_name: str):
    """绘制并保存指定数据集的 ground-truth 标签图。"""
    gt = load_dataset(dataset_name, key=2)
    print(gt.item(0))
    color_map = color_map_dict.get(dataset_name)
    gt_map = np.ones((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)

    cls = np.unique(gt)
    for c in cls:
        if c == 0: continue
        h_idx, w_idx = np.where(gt == c)
        gt_map[h_idx, w_idx, :] = color_map[c - 1]

    # edge = 1
    # gt_map_edge = np.zeros((gt.shape[0]+edge*2, gt.shape[1]+edge*2, 3), dtype=np.uint8)
    # gt_map_edge[edge:gt.shape[0]+edge, edge:gt.shape[1]+edge, :] = gt_map
    # plt.imsave('./save/gt_map/' + dataset_name + '_gt_map.svg', gt_map_edge)
    # plt.imshow(gt_map)
    # plt.axis('off')
    plt.figure()
    plt.imshow(gt_map, cmap='jet')
    plt.xticks([])
    plt.yticks([])
    plt.savefig('save/gt_map/' + dataset_name + '_gt_map.png', dpi=600, bbox_inches='tight', pad_inches=0,
                transparent=True)
    plt.show()


def draw_class_bar(dataset_name: str, bar_row, bar_col):
    """绘制类别颜色图例，bar_row/bar_col 控制图例布局。"""

    from matplotlib import rcParams
    config = {
        "mathtext.fontset": 'stix',
        "font.family": 'serif',
        "font.serif": ['Times New Roman'],
    }
    rcParams.update(config)

    save_path = 'save/class_bar'
    color_map = color_map_dict.get(dataset_name) * 1.0 / 255
    dataset_class = dataset_class_dict.get(dataset_name)
    # assert bar_col * bar_row == color_map.shape[0]

    bar_width = 0.1
    bar_height = 0.05
    bar_y_interval = 0.08

    for c in range(bar_col):
        fig = plt.figure()
        ax = fig.add_subplot(111, aspect='auto')
        for r in range(bar_row):
            bottom_idx = bar_row - r - 1
            idx = c * bar_row + bottom_idx
            color = color_map[idx, :]
            rect = patches.Rectangle((0.05, bar_y_interval * r + 0.05), bar_width, bar_height, color=color)
            ax.add_patch(rect)
            class_name = dataset_class[idx]
            plt.text(bar_width + 0.06, r * bar_y_interval + 0.05, class_name, fontsize=16)
        plt.xticks([])
        plt.yticks([])
        plt.axis('off')
        print(os.path.join(save_path, dataset_name, 'class_bar-col=' + str(c) + '.png'))
        plt.savefig(os.path.join(save_path, dataset_name, 'class_bar-col=' + str(c) + '.png'), bbox_inches='tight',
                    pad_inches=0.0, dpi=600)


def draw_false_color_picture(dataset_name: str):
    """根据 false_color_dict 中的波段组合绘制伪彩色图。"""
    try:
        hsi = load_dataset(dataset_name, key=1)
    except:
        hsi = load_dataset(dataset_name, key=0)
    false_color_bands = false_color_dict.get(dataset_name)
    print(hsi.shape)
    false_color_picture = hsi[:, :, false_color_bands]
    false_color_picture = false_color_picture.astype(np.float64)

    for b in range(false_color_picture.shape[-1]):
        false_color_picture[:, :, b] = linear_stretch(false_color_picture[:, :, b], 2)

    plt.imsave('save/false_color_picture/' + dataset_name + '_false_color_picture.svg', false_color_picture)
    plt.imshow(false_color_picture)
    plt.axis('off')
    plt.show()


def draw_true_color_picture(dataset_name: str):
    """根据 true_color_dict 中的波段组合绘制近似真彩色图。"""
    try:
        hsi = load_dataset(dataset_name, key=1)
    except:
        hsi = load_dataset(dataset_name, key=0)
    true_color_bands = true_color_dict.get(dataset_name)
    true_color_picture = hsi[:, :, true_color_bands]
    true_color_picture = true_color_picture.astype(np.float32)
    print(true_color_picture.shape)

    for b in range(true_color_picture.shape[-1]):
        true_color_picture[:, :, b] = linear_stretch(true_color_picture[:, :, b], 2)

    plt.imsave('save/true_color_picture/' + dataset_name + '_true_color_picture.svg', true_color_picture)
    plt.imshow(true_color_picture)
    plt.axis('off')
    plt.show()


def parameter_analysis(result_file_path: str, v: str, save_path: str,
                       splitter='\t', loc="lower right", ncol=2):
    """读取参数分析结果文本，并绘制带误差棒的 OA 曲线。"""

    f = open(result_file_path, 'r', encoding='utf-8')
    text = f.readlines()
    f.close()
    data = []
    for line in text:
        if line.strip() == '':
            continue
        data.append(line.strip().split(splitter))

    ticks = data[0][1:]
    datasets = []
    oa_max, oa_min = 0, 100
    for i, d in enumerate(data[1:]):
        means_stds = [oa.split('±') for oa in d[1:]]
        # mean_std = np.array(mean_std, dtype='float')
        x, y, yerr = [], [], []
        for j, mean_std in enumerate(means_stds):
            if len(mean_std) == 1:
                continue
            m, s = float(mean_std[0]), float(mean_std[1])
            if m + s > oa_max:
                oa_max = m + s
            if m - s < oa_min:
                oa_min = m - s
            x.append(j)
            y.append(m)
            yerr.append(s)
        plt.errorbar(x=x,
                     y=y,
                     yerr=yerr,
                     fmt=symbol[i] + '--',
                     color=palette[i],
                     elinewidth=1,
                     capsize=2,
                     ms=6,
                     )
        datasets.append(d[0])
    plt.legend(datasets, loc=loc, prop={"size": 14}, ncol=ncol)
    plt.xticks(np.arange(len(ticks)), labels=ticks, fontsize=14)
    plt.yticks(range(int(oa_min // 5 * 5), int((oa_max // 5 + 2) * 5), 5), fontsize=14)
    plt.xlabel(v, size=16)
    plt.ylabel("OA (%)", size=16)
    plt.grid(True)
    plt.savefig(os.path.join(save_path, v + '.png'), dpi=600, bbox_inches='tight', format='png', pad_inches=0,
                transparent=True, )
    plt.show()


def comparison_method_analysis(result_file_path: str, save_path: str):
    """读取不同方法的对比实验结果，并绘制带误差棒的对比曲线。"""

    f = open(result_file_path, 'r', encoding='utf-8')
    text = f.readlines()
    f.close()
    data = []
    for line in text:
        if line.strip() == '':
            continue
        data.append(line.strip().split('\t'))

    ticks = data[0][1:]
    models = []
    oa_max, oa_min = 0, 100
    for i, d in enumerate(data[1:]):
        mean_std = [oa.split('±') for oa in d[1:]]
        mean_std = np.array(mean_std, dtype='float')
        if (mean_std[:, 0] + mean_std[:, 1]).max() > oa_max:
            oa_max = (mean_std[:, 0] + mean_std[:, 1]).max()
        if (mean_std[:, 0] - mean_std[:, 1]).min() < oa_min:
            oa_min = (mean_std[:, 0] - mean_std[:, 1]).min()
        plt.errorbar(x=np.arange(len(ticks)),
                     y=mean_std[:, 0],
                     yerr=mean_std[:, 1],
                     fmt=symbol[-(len(palette) - len(data[1:]) + i + 1)] + '--',
                     color=palette[-(len(palette) - len(data[1:]) + i + 1)],
                     elinewidth=1,
                     capsize=2,
                     ms=6,
                     )
        models.append(d[0])
    plt.legend(models, loc='lower right')
    plt.xticks(np.arange(len(ticks)), labels=ticks, fontsize=14)
    plt.yticks(range(int(oa_min // 5 * 5), int((oa_max // 5 + 2) * 5), 5), fontsize=14)
    plt.xlabel("Number of training samples per class", size=16)
    plt.ylabel("OA (%)", size=16)
    plt.grid(True)
    dataset_name = result_file_path.split('/')[-1]
    plt.savefig(os.path.join(save_path, dataset_name.split('.')[0] + '.png'), dpi=600, bbox_inches='tight',
                pad_inches=0, transparent=True,
                format='png')
    plt.show()




def feature_separability(
        dataset_name,
        feature_map,
        label,
        save_path,
        perplexity=30,
        random_state=42,
        figsize=(5.5, 5.5),
        known_marker_size=30,
        unknown_marker_size=32,
        known_alpha=0.85,
        dpi=600):
    """Plot t-SNE visualization of learned features with publication-style markers."""

    from sklearn.manifold import TSNE

    os.makedirs(save_path, exist_ok=True)

    if feature_map.ndim != 3:
        raise ValueError(f"feature_map must be 3D [H, W, D], but got shape {feature_map.shape}")
    if label.ndim != 2:
        raise ValueError(f"label must be 2D [H, W], but got shape {label.shape}")
    if feature_map.shape[:2] != label.shape:
        raise ValueError(
            f"Spatial size mismatch: feature_map.shape[:2]={feature_map.shape[:2]}, label.shape={label.shape}"
        )

    color_map = np.array(color_map_dict.get(dataset_name), dtype=np.uint8)
    if color_map is None or len(color_map) == 0:
        raise ValueError(f"Cannot find color map for dataset: {dataset_name}")

    height, width, dim = feature_map.shape
    features = feature_map.reshape(height * width, dim)
    labels = label.reshape(height * width)

    valid_mask = labels != 0
    features = features[valid_mask]
    labels = labels[valid_mask]
    unique_classes = np.unique(labels)

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init='pca',
        random_state=random_state,
    )
    embedded = tsne.fit_transform(features)

    emb_min = embedded.min(axis=0)
    emb_max = embedded.max(axis=0)
    embedded = (embedded - emb_min) / (emb_max - emb_min + 1e-12)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')

    for cls_id in unique_classes:
        cls_indices = np.where(labels == cls_id)[0]
        cls_color_uint8 = color_map[int(cls_id) - 1]
        cls_color = cls_color_uint8.astype(np.float32) / 255.0

        if np.all(cls_color_uint8 == 255):
            ax.scatter(
                embedded[cls_indices, 0],
                embedded[cls_indices, 1],
                s=unknown_marker_size,
                facecolors='white',
                edgecolors='black',
                linewidths=0.6,
                alpha=1.0,
            )
        else:
            ax.scatter(
                embedded[cls_indices, 0],
                embedded[cls_indices, 1],
                s=known_marker_size,
                c=[cls_color],
                alpha=known_alpha,
                edgecolors='none',
            )

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()

    file_stem = f"{dataset_name}_perplexity={perplexity}"
    png_path = os.path.join(save_path, file_stem + ".png")
    svg_path = os.path.join(save_path, file_stem + ".svg")

    plt.savefig(
        png_path,
        dpi=dpi,
        bbox_inches='tight',
        pad_inches=0,
        transparent=False,
    )
    plt.savefig(
        svg_path,
        format='svg',
        bbox_inches='tight',
        pad_inches=0,
    )

    plt.show()
    plt.close(fig)


def _extract_visualization_features(model, indices, X_PCAMirror, Y, dataset_name, patch_size, batch_size, device):
    """Extract CLS features for prototype-based classification maps."""

    import torch

    features = []
    labels = []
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


def output_classification_map(model, X_PCAMirror, Y, dataset_name='PU', patch_size=9, model_name='model',
                              train_set=None, batch_size=2048, save_path='./save/classification_map'):
    """Generate full-image classification maps.

    The current DAPKD-CFSL test path uses a feature extractor plus support
    prototypes. Pass train_set to generate maps with the same classifier.
    Omitting train_set keeps the legacy direct-logit behavior.
    """

    import torch

    row, col, band = dataset_size_dict.get(dataset_name)
    palette_ = color_map_dict.get(dataset_name)
    test_set = np.arange(row * col)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    if train_set is None:
        classification_result = []
        with torch.no_grad():
            test_loader = generate_batch(test_set, X_PCAMirror, Y,
                                         dataset_name=dataset_name,
                                         patch_size=patch_size, batch_size=batch_size,
                                         shuffle=False, mode='test')

            for x, _ in test_loader:
                x = torch.tensor(x, dtype=torch.float32, device=device)
                B, C, H, W = x.shape
                timesteps = torch.zeros(B, dtype=torch.long, device=device)
                x = x.reshape(B, C, -1).transpose(1, 2)
                y_hat = model(x, timesteps)
                classification_result.extend(y_hat.cpu().argmax(axis=1).tolist())
    else:
        support_features, support_labels = _extract_visualization_features(
            model, train_set, X_PCAMirror, Y, dataset_name, patch_size, batch_size, device
        )
        prototypes = []
        valid_class_ids = []
        for class_id in range(len(dataset_class_dict.get(dataset_name))):
            class_features = support_features[support_labels == class_id]
            if class_features.size(0) == 0:
                continue
            prototypes.append(class_features.mean(dim=0))
            valid_class_ids.append(class_id)

        if not prototypes:
            raise ValueError('target support set is empty, so classification map cannot be generated.')

        prototypes = torch.stack(prototypes, dim=0).to(device)
        classification_result = []
        with torch.no_grad():
            loader = generate_batch(
                test_set,
                X_PCAMirror,
                Y,
                dataset_name=dataset_name,
                patch_size=patch_size,
                batch_size=batch_size,
                shuffle=False,
                mode='test',
            )
            for x, _ in loader:
                x = torch.tensor(x, dtype=torch.float32, device=device)
                B, C, H, W = x.shape
                timesteps = torch.zeros(B, dtype=torch.long, device=device)
                x = x.reshape(B, C, -1).transpose(1, 2)
                query_features = model(x, timesteps, mask=None)
                distances = torch.cdist(query_features, prototypes, p=2)
                pred_position = torch.argmin(distances, dim=1).cpu().numpy()
                classification_result.extend(valid_class_ids[idx] for idx in pred_position.tolist())

    classification_result = np.array(classification_result, dtype=np.int64).reshape((row, col))
    classification_map = palette_[classification_result].reshape((row, col, -1)).astype(np.uint8)
    if os.path.exists(save_path) is not True:
        os.makedirs(save_path)

    background_path = os.path.join(save_path, dataset_name + "_" + str(model_name) + '_background.png')
    plt.figure()
    plt.imshow(classification_map, cmap='jet')
    plt.xticks([])
    plt.yticks([])
    plt.savefig(background_path, bbox_inches='tight', pad_inches=0, transparent=True, dpi=300)
    plt.close()

    no_background_map = classification_map.copy()
    no_background_map[Y.reshape((row, col)) == 0, :] = np.array([0, 0, 0], dtype='uint8')
    no_background_path = os.path.join(save_path, dataset_name + "_" + str(model_name) + '_nobackground.png')
    plt.figure()
    plt.imshow(no_background_map, cmap='jet')
    plt.xticks([])
    plt.yticks([])
    plt.savefig(no_background_path, bbox_inches='tight', pad_inches=0, transparent=True, dpi=300)
    plt.close()

    return background_path, no_background_path


def calculate_feature_dispersion(dataset_name, feature_map, label):
    """计算各类别平均特征向量之间的离散度，用于量化特征可分性。"""

    perplexities = {'IP': 35, 'PU': 90, 'Salinas': 90}
    perplexity = perplexities.get(dataset_name)

    from sklearn import manifold
    from sklearn.decomposition import PCA
    n_class = label.max()
    print(n_class)
    row, col, band = dataset_size_dict.get(dataset_name)
    feature_map = feature_map.reshape((row * col, -1))
    label = label.reshape((row * col))
    idx = np.where(label != 0)[0]
    feature_map = feature_map[idx, :]
    label = label[idx]

    tsne = manifold.TSNE(n_components=2, init='pca', perplexity=float(perplexity))

    feature_map = tsne.fit_transform(feature_map)
    # x_min, x_max = X_tsne.min(0), X_tsne.max(0)
    # X_norm = (X_tsne - x_min) / (x_max - x_min)
    # feature_map = X_norm
    # del X_tsne, x_min, x_max

    # pca = PCA(n_components=n_class, whiten=True)
    # feature_map = pca.fit_transform(feature_map)

    # feature_map = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min())

    class_mean_vector = np.zeros((n_class, feature_map.shape[1]))
    Sb = np.zeros((n_class, n_class))
    for c in range(n_class):
        x_c = feature_map[label == c + 1]
        class_mean_vector[c, :] = np.mean(x_c, axis=0)

    for i in range(n_class):
        for j in range(n_class):
            if j == i:
                continue
            class_diff = class_mean_vector[i, :] - class_mean_vector[j, :]
            class_diff = np.mat(class_diff)
            sb = class_diff.transpose() * class_diff
            Sb[i, j] = np.mean(np.abs(sb))

    diversion = Sb.sum() / (n_class * (n_class - 1))
    print('%.2f' % diversion)


def DrawCluster(label, cluster, classcount, id):
    """根据聚类中心距离估计类别之间的可分性。"""

    # tsne = manifold.TSNE(n_components=classcount,init='pca')
    # cluster = tsne.fit_transform(cluster)
    x = np.zeros([classcount, classcount])
    y = np.zeros([classcount, classcount])
    for i in range(classcount):
        xx1 = cluster[np.where(label == i + 1)]
        x[i, :] = np.mean(xx1, axis=0)
    for i in range(classcount):
        for j in range(classcount):
            if j != i:
                Sb = np.dot(x[i, :] - x[j, :], np.transpose(x[i, :] - x[j, :]))
                y[i, j] = np.mean(np.abs(Sb))

    other = np.zeros([classcount, 1])

    for i in range(classcount):
        a = 0
        for j in range(classcount):
            if i != j:
                a = a + np.abs(y[i, j])
        other[i] = a / (classcount - 1)
    # print(other)
    print(id + '----Evaluation of divisibility:', np.mean(other))


if __name__ == '__main__':
    gt = draw_gt_picture('IP')
    false_color = draw_false_color_picture('Houston18')
    true_color = draw_true_color_picture('Houston18')

    # file_path = './save/parameter_analysis/DAPKD/pretrained_mask_ratio.txt'
    # v = 'Mask ratio'
    # # v = 'Input dimension'
    # parameter_analysis(result_file_path=file_path, v=v,
    #                    save_path='./save/parameter_analysis/DAPKD',
    #                    splitter='\t', loc="lower right", ncol=2)
    #
    # file_path = './save/comparison_method_analysis/DAPKD/LongKou.txt'
    # comparison_method_analysis(result_file_path=file_path, save_path='./save/comparison_method_analysis/DAPKD')
    #
    # ## ----- feature_separability map ----- #
    # feature_map_path = './save/feature_separability'
    # model_name = 'PCA'
    # dataset_name = 'Houston'
    # row, col, band = dataset_size_dict.get(dataset_name)
    # save_path = os.path.join(feature_map_path, model_name, model_name + '_' + dataset_name)
    # feature_map_path = os.path.join(feature_map_path, model_name, model_name + '_' + dataset_name, 'feature_map.npy')
    # feature_map = np.load(feature_map_path)
    # if model_name == 'PCA':
    #     dim = 36
    #     feature_map = feature_map[:, :, :dim]
    # label = load_dataset(dataset_name=dataset_name, key=2)
    # perplexity = [80, 90, 100, 110, 120, 130]
    # for p in perplexity:
    #     feature_separability(dataset_name=dataset_name, feature_map=feature_map, label=label, save_path=save_path,
    #                          perplexity=p)
    # calculate_feature_dispersion(dataset_name=dataset_name, feature_map=feature_map, label=label)

    # ----- classification map ----- #
    import torch

    # from loop_train_test import Model_EMA
    dataset_name = 'SA'
    model_path = './save/models'
    dim = 100
    patch_size = 11
    row, col, band = dataset_size_dict.get(dataset_name)
    n_class = len(dataset_class_dict.get(dataset_name))
    model_files = os.listdir(model_path)
    state_dicts = []
    for m in model_files:
        if m.split('.')[-1] == 'pt':
            print(m + ' is pt file, continue!')
            state_dicts.append(torch.load(os.path.join(model_path, m)))

    X_PCAMirror, Y, _ = HSI_LazyProcessing(dataset_name=dataset_name, n_pc=dim, no_processing=False,
                                           whiten=True)
    # X_PCAMirror-Padding
    patch_radius = patch_size // 2
    X_PCAMirror = mirror_concatenate(X_PCAMirror)
    b = default_mirror_width - patch_radius
    X_PCAMirror = X_PCAMirror[b: -b, b: -b]
    # model = Model_EMA(n_class=n_class, state_dicts=state_dicts, raw_dim=band, dim=dim, patch_size=patch_size)
    from model import DAPKD_test

    model = DAPKD_test(dim=dim, num_class=n_class, patch_size=patch_size)
    model.load_state_dict(state_dicts[-1], strict=False)
    output_classification_map(model, X_PCAMirror, Y, dataset_name=dataset_name, patch_size=patch_size,
                              model_name='4-150-0.75-92.55')

    # ----- draw class bar ----- #
    draw_class_bar(dataset_name='CHI', bar_row=1, bar_col=9)

    # ----- analyse feature separability ----- #
    # dataset = ['IP', 'PU', 'Salinas']
    # path = './save/feature_separability'
    # ablations = ['SPFormer_ablation_MHSP_CTM',
    #              'SPFormer_ablation_MHSP',
    #              'SPFormer_ablation_CTM',
    #              'SPFormer']
    # for dataset_name in dataset:
    #     print()
    #     print(dataset_name)
    #     label = load_dataset(dataset_name=dataset_name, key=2)
    #     for ablation in ablations:
    #         ablation_dir = ablation + '_' + dataset_name
    #         feature_map = np.load(os.path.join(path, ablation, ablation_dir, 'feature_map.npy'))
    #         calculate_feature_dispersion(dataset_name=dataset_name, feature_map=feature_map, label=label)
