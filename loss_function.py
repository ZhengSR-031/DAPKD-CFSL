"""损失函数模块。

包含常规 Focal Loss、结合扩散 SNR 的分类损失，以及用于重建任务的 MSE 损失。
"""

import torch.nn as nn
import torch


class FocalLoss(nn.Module):
    """标准 Focal Loss，用于缓解类别不均衡分类问题。"""

    def __init__(self, n_class, alpha=1, gamma=0):
        super(FocalLoss, self).__init__()
        self.alpha = torch.Tensor([alpha] * n_class)
        self.gamma = gamma

    def forward(self, y_hat, y):
        """计算分类 logits 与真实标签之间的 Focal Loss。"""

        self.alpha = self.alpha.to(y_hat.device)
        pred_sm = y_hat.softmax(dim=-1)
        pt = pred_sm.gather(dim=1, index=y.view(-1, 1))
        alpha = self.alpha.gather(dim=-1, index=y)
        loss = -alpha * (1 - pt)**self.gamma * pt.log()
        return loss.mean()


class SNREnhanced_FocalLoss(nn.Module):
    """SNR 增强版 Focal Loss，根据扩散信噪比动态调整难样本权重。"""

    def __init__(self, scale=1.0):
        super(SNREnhanced_FocalLoss, self).__init__()
        self.scale = scale

    def forward(self, y_hat, y, snr):
        """根据分类预测、标签和当前扩散步的 SNR 计算损失。"""

        pred_sm = y_hat.softmax(dim=-1)
        pt = pred_sm.gather(dim=1, index=y.view(-1, 1))
        snr = snr.to(y.device)
        loss = -1 * (1 - pt) ** (2 * torch.sigmoid(-snr * self.scale)).unsqueeze(1) * pt.log()
        return loss.mean()


class SNREnhanced_MSELoss(nn.Module):
    """SNR 加权的 MSE 重建损失，用于扩散去噪/重建任务。"""

    def __init__(self, scale=1.2):
        super(SNREnhanced_MSELoss, self).__init__()
        self.scale = scale
        self.loss_func = nn.MSELoss(reduction='none')

    def forward(self, x_hat, x, snr):
        """计算重建结果与原始输入之间的 SNR 加权均方误差。"""

        B, N, C = x.shape
        loss = self.loss_func(x_hat, x)
        loss = loss.reshape(B, N * C)
        snr = snr.to(x.device)
        loss = loss.mean(dim=1) * torch.exp(-snr)
        return loss.mean() * self.scale


class NLLLossWrapper(nn.Module):
    """NLLLoss 的简单封装，保留给需要 nn.Module 风格接口的实验。"""

    def __init__(self):
        super(NLLLossWrapper, self).__init__()
        self.loss_func = nn.NLLLoss()

    def forward(self, y_hat, y):
        """转发到底层 NLLLoss。"""

        return self.loss_func(y_hat, y)


# 保留旧名称，避免已有代码通过 nllloss() 调用时报错。
nllloss = NLLLossWrapper

