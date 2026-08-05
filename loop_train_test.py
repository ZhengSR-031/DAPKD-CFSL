"""实验编排模块。

负责串联数据加载、few-shot 划分、训练、测试、指标打印和结果保存。
训练细节在 trainer.py 中，测试细节在 evaluator.py 中。
"""

from pathlib import Path

import numpy as np
import torch

from data import (
    HSI_FirstBandsProcessing,
    dataset_class_dict,
    default_mirror_width,
    load_dataset,
    mirror_concatenate,
    split_train_test_set,
)
from evaluator import lazy_test, test, test_prototype
from experiment_config import DEFAULT_SEEDS
from trainer import CHECKPOINT_DIR, clear_pt_files, device, get_model, set_random_seed, train
from visualization import output_classification_map


RESULT_DIR = Path('./save/result')


def _per_class_binary_metrics(cm):
    """根据混淆矩阵计算每个类别的一对其余类指标。"""

    total = cm.sum()
    rows = cm.sum(axis=1)
    cols = cm.sum(axis=0)
    details = []
    for idx in range(cm.shape[0]):
        tp = cm[idx, idx]
        fn = rows[idx] - tp
        fp = cols[idx] - tp
        tn = total - tp - fn - fp
        positive_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        negative_recall = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * precision * positive_recall / (precision + positive_recall) \
            if (precision + positive_recall) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        class_oa = (tp + tn) / total if total > 0 else 0.0
        class_aa = (positive_recall + negative_recall) / 2
        expected_acc = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total * total) if total > 0 else 0.0
        class_kappa = (class_oa - expected_acc) / (1 - expected_acc) if expected_acc < 1 else 0.0
        details.append({
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'tn': tn,
            'class_oa': class_oa,
            'class_aa': class_aa,
            'class_kappa': class_kappa,
            'precision': precision,
            'recall': positive_recall,
            'f1': f1,
            'iou': iou,
        })
    return details


def _format_run_metrics(dataset_name, seed, run, cm, oa, aa, kappa, acc_for_each_class, train_losses=None):
    """生成单个 seed/run 的详细文本指标报告。"""

    class_names = dataset_class_dict.get(dataset_name)
    class_details = _per_class_binary_metrics(cm)
    support = np.sum(cm, axis=1)
    correct = np.diag(cm)
    lines = [
        '=' * 80,
        'Dataset: {}'.format(dataset_name),
        'Seed: {}'.format(seed),
        'Run: {}'.format(run),
        '-' * 80,
        'Overall Accuracy (OA): {:.6f} ({:.2f}%)'.format(oa, oa * 100),
        'Average Accuracy (AA): {:.6f} ({:.2f}%)'.format(aa, aa * 100),
        'Kappa: {:.6f}'.format(kappa),
        '-' * 80,
        'Per-class metrics, calculated as one-vs-rest for OA/AA/Kappa:',
        '{:<4} {:<24} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8}'.format(
            'ID', 'Class', 'Correct', 'Total', 'OA', 'AA', 'Kappa', 'Prec', 'Recall', 'F1', 'IoU'
        ),
    ]
    for idx, class_name in enumerate(class_names):
        detail = class_details[idx]
        lines.append(
            '{:<4} {:<24} {:>8} {:>8} {:>7.2f}% {:>7.2f}% {:>8.4f} {:>7.2f}% {:>7.2f}% {:>7.2f}% {:>7.2f}%'.format(
                idx + 1,
                class_name[:24],
                int(correct[idx]),
                int(support[idx]),
                detail['class_oa'] * 100,
                detail['class_aa'] * 100,
                detail['class_kappa'],
                detail['precision'] * 100,
                detail['recall'] * 100,
                detail['f1'] * 100,
                detail['iou'] * 100,
            )
        )

    lines.extend([
        '-' * 80,
        'Confusion matrix:',
        np.array2string(cm),
    ])
    if train_losses is not None and len(train_losses) > 0:
        train_losses = np.asarray(train_losses)
        if train_losses.ndim == 2:
            total_losses = train_losses[:, 0]
            last_detail = train_losses[-1]
        else:
            total_losses = train_losses.reshape(-1)
            last_detail = None
        lines.extend([
            '-' * 80,
            'Training loss:',
            'First epoch total loss: {:.6f}'.format(total_losses[0]),
            'Last epoch total loss: {:.6f}'.format(total_losses[-1]),
            'Best epoch total loss: {:.6f}'.format(total_losses.min()),
        ])
        if last_detail is not None and last_detail.size >= 4:
            lines.extend([
                'Last epoch FSL loss: {:.6f}'.format(last_detail[1]),
                'Last epoch global PKD loss: {:.6f}'.format(last_detail[2]),
                'Last epoch local contrastive loss: {:.6f}'.format(last_detail[3]),
            ])
    return '\n'.join(lines) + '\n'


def _format_summary_metrics(dataset_name, train_num, metrics, per_class_details):
    """生成跨 seed/run 的均值和标准差汇总报告。"""

    class_names = dataset_class_dict.get(dataset_name)
    metrics = np.asarray(metrics)
    flat_metrics = metrics.reshape(-1, 3)
    metric_names = ['class_oa', 'class_aa', 'class_kappa', 'precision', 'recall', 'f1', 'iou']
    per_class_summary = {
        name: np.asarray([[class_detail[name] for class_detail in run_detail] for run_detail in per_class_details])
        for name in metric_names
    }

    lines = [
        '=' * 80,
        'Summary',
        'Dataset: {}'.format(dataset_name),
        'Train samples per class: {}'.format(train_num),
        'Total evaluated runs: {}'.format(flat_metrics.shape[0]),
        '-' * 80,
        '{:<8} {:>12} {:>12}'.format('Metric', 'Mean', 'Std'),
        '{:<8} {:>11.2f}% {:>11.2f}%'.format('OA', flat_metrics[:, 0].mean() * 100, flat_metrics[:, 0].std() * 100),
        '{:<8} {:>11.2f}% {:>11.2f}%'.format('AA', flat_metrics[:, 1].mean() * 100, flat_metrics[:, 1].std() * 100),
        '{:<8} {:>12.6f} {:>12.6f}'.format('Kappa', flat_metrics[:, 2].mean(), flat_metrics[:, 2].std()),
        '-' * 80,
        'Per-class one-vs-rest summary:',
        '{:<4} {:<24} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}'.format(
            'ID', 'Class', 'OA', 'AA', 'Kappa', 'Prec', 'Recall', 'F1', 'IoU'
        ),
    ]
    for idx, class_name in enumerate(class_names):
        lines.append(
            '{:<4} {:<24} {:>8.2f}% {:>8.2f}% {:>9.4f} {:>8.2f}% {:>8.2f}% {:>8.2f}% {:>8.2f}%'.format(
                idx + 1,
                class_name[:24],
                per_class_summary['class_oa'][:, idx].mean() * 100,
                per_class_summary['class_aa'][:, idx].mean() * 100,
                per_class_summary['class_kappa'][:, idx].mean(),
                per_class_summary['precision'][:, idx].mean() * 100,
                per_class_summary['recall'][:, idx].mean() * 100,
                per_class_summary['f1'][:, idx].mean() * 100,
                per_class_summary['iou'][:, idx].mean() * 100,
            )
        )
    lines.extend([
        '-' * 80,
        'Per-class standard deviation:',
        '{:<4} {:<24} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}'.format(
            'ID', 'Class', 'OA', 'AA', 'Kappa', 'Prec', 'Recall', 'F1', 'IoU'
        ),
    ])
    for idx, class_name in enumerate(class_names):
        lines.append(
            '{:<4} {:<24} {:>8.2f}% {:>8.2f}% {:>9.4f} {:>8.2f}% {:>8.2f}% {:>8.2f}% {:>8.2f}%'.format(
                idx + 1,
                class_name[:24],
                per_class_summary['class_oa'][:, idx].std() * 100,
                per_class_summary['class_aa'][:, idx].std() * 100,
                per_class_summary['class_kappa'][:, idx].std(),
                per_class_summary['precision'][:, idx].std() * 100,
                per_class_summary['recall'][:, idx].std() * 100,
                per_class_summary['f1'][:, idx].std() * 100,
                per_class_summary['iou'][:, idx].std() * 100,
            )
        )
    return '\n'.join(lines) + '\n'


def _save_text(path, content):
    """把文本内容保存到指定路径，自动创建父目录。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf-8')


def loop_train_test(dataset_name, run_times, num_PC, train_num, patch_size, batch_size, lr, epoch,
                    pretrained_weights_path, pretrained_timesteps, finetuned_timesteps, finetuned_mask_ratio):
    """运行单个目标数据集的完整微调-测试实验流程。"""

    print('>' * 10, 'Loading Data', '<' * 10)
    X_PCAMirror, [row, col, band] = HSI_FirstBandsProcessing(dataset_name=dataset_name, n_bands=num_PC, normalize=True)
    Y = load_dataset(dataset_name, key=2).reshape(row * col, -1)

    print('>' * 10, 'Start Experiment', '<' * 10)
    n_class = len(dataset_class_dict.get(dataset_name))

    patch_radius = patch_size // 2
    X_PCAMirror = mirror_concatenate(X_PCAMirror)
    b = default_mirror_width - patch_radius
    X_PCAMirror = X_PCAMirror[b: -b, b: -b]

    metrics = []
    per_class_details = []
    for seed in DEFAULT_SEEDS:
        # 每个 seed 对应一次 few-shot 样本划分，便于统计稳定性。
        set_random_seed(seed)

        seed_dir = RESULT_DIR / dataset_name / str(train_num) / str(seed)
        seed_dir.mkdir(parents=True, exist_ok=True)
        for file_path in seed_dir.glob('*.npy'):
            file_path.unlink()

        train_set, train_step, test_set, test_step = \
            split_train_test_set(Y, dataset_name=dataset_name, train_num=train_num, batch_size=batch_size, seed=seed)

        metric = []

        print('Seed: %d' % seed)
        for run in range(run_times):
            # 每轮实验从同一预训练权重开始微调，并清理上轮 checkpoint。
            clear_pt_files(CHECKPOINT_DIR)
            print('Round: %d' % run)
            model = get_model(dim=num_PC, num_class=n_class, patch_size=patch_size,
                              pretrained_weights_path=pretrained_weights_path)
            print('Model Params: ' + str(sum(torch.numel(parameter) for parameter in model.parameters())))
            model = model.to(device)
            train_losses = train(model, X_PCAMirror, Y, train_set, dataset_name=dataset_name, patch_size=patch_size,
                                 batch_size=batch_size, epoches=epoch, lr=lr,
                                 pretrained_timesteps=pretrained_timesteps,
                                 finetuned_timesteps=finetuned_timesteps,
                                 finetuned_mask_ratio=finetuned_mask_ratio,
                                 pretrained_weights_path=pretrained_weights_path)
            train_log = ['epoch,total_loss,fsl_loss,global_loss,local_loss']
            train_log.extend([
                '{},{:.8f},{:.8f},{:.8f},{:.8f}'.format(i + 1, loss[0], loss[1], loss[2], loss[3])
                for i, loss in enumerate(train_losses)
            ])
            # 保存逐 epoch 训练 loss，便于后续画曲线或排查训练异常。
            _save_text(seed_dir / ('train_loss_' + str(run) + '.txt'), '\n'.join(train_log) + '\n')

            print('>' * 10, 'Start Testing', '<' * 10)
            model_files = sorted(CHECKPOINT_DIR.glob('*.pt'))
            if not model_files:
                raise FileNotFoundError(f'No checkpoint files were saved in {CHECKPOINT_DIR}.')

            from model import ConditionalTransformerFeatureExtractor
            model = ConditionalTransformerFeatureExtractor(dim=num_PC, patch_size=patch_size)
            model = model.to(device)
            model.load_state_dict(torch.load(model_files[-1], map_location=device), strict=False)

            cm, oa, aa, kappa, acc_for_each_class = test_prototype(
                model,
                X_PCAMirror,
                Y,
                train_set,
                test_set,
                dataset_name=dataset_name,
                patch_size=patch_size,
                batch_size=batch_size,
            )
            map_name = 'seed{}_run{}'.format(seed, run)
            background_map_path, no_background_map_path = output_classification_map(
                model,
                X_PCAMirror,
                Y,
                dataset_name=dataset_name,
                patch_size=patch_size,
                model_name=map_name,
                train_set=train_set,
                batch_size=max(batch_size, 2048),
            )
            print('Classification maps saved: {}, {}'.format(background_map_path, no_background_map_path))
            run_report = _format_run_metrics(
                dataset_name,
                seed,
                run,
                cm,
                oa,
                aa,
                kappa,
                acc_for_each_class,
                train_losses=train_losses,
            )
            print(run_report)
            _save_text(seed_dir / ('metrics_run_' + str(run) + '.txt'), run_report)
            # 保存当前 seed/run 的完整指标文本，同时保留原有 npy 结果。
            _save_text(seed_dir / ('metrics_run_' + str(run) + '.txt'), run_report)
            metric.append([oa, aa, kappa])
            per_class_details.append(_per_class_binary_metrics(cm))

            np.save(seed_dir / ('confusion_matrix_' + str(run) + '.npy'), cm)
            np.save(seed_dir / ('acc_for_each_class_' + str(run) + '.npy'), acc_for_each_class)
        metrics.append(metric)

    np.save(RESULT_DIR / dataset_name / str(train_num) / 'metrics.npy', np.array(metrics))
    metrics = np.array(metrics)
    summary_report = _format_summary_metrics(dataset_name, train_num, metrics, per_class_details)
    print(summary_report)
    # 保存跨 seed/run 的汇总指标，通常用于论文表格或实验记录。
    print(summary_report)
    _save_text(RESULT_DIR / dataset_name / str(train_num) / 'metrics_summary.txt', summary_report)


__all__ = [
    'loop_train_test',
    'train',
    'test',
    'test_prototype',
    'lazy_test',
    'get_model',
    'set_random_seed',
    'clear_pt_files',
]
