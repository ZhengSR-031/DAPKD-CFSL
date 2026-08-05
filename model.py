"""DAPKD 模型结构定义。

包含时间步编码、Transformer 基础模块、预训练模型、微调模型和测试模型。
预训练模型同时执行扩散去噪和 masked autoencoding；微调/测试模型使用 CLS token 做分类。
"""

import torch
import torch.nn as nn
import numpy as np
import math


# 模型文件本身不绑定 device，训练/测试脚本负责把模型和数据移动到 GPU 或 CPU。


class sinusoidal_time_embedding(nn.Module):
    """正弦余弦时间步编码，用于把扩散 timestep 映射为向量。"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        """根据输入 timestep 生成对应的时间嵌入。"""

        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


# 正弦余弦位置编码，参考 Transformer 常用实现。
# https://github.com/jadore801120/attention-is-all-you-need-pytorch/blob/master/transformer/Models.py#L31
def get_sinusoid_encoding_table(n_position, d_hid):
    """生成固定的正弦余弦位置编码表。"""

    # 当前实现使用 NumPy 构造，再转换为 torch.Tensor。
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # 偶数维使用 sin。
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # 奇数维使用 cos。

    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


class SinusoidalPosEmb(nn.Module):
    """另一种正弦时间/位置编码封装，保留给实验兼容。"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class time_mlp(nn.Module):
    """将正弦时间嵌入进一步投影到模型隐空间。"""

    def __init__(self, in_features, out_features):
        super(time_mlp, self).__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.SiLU(),
            nn.Linear(out_features, out_features),
        )

    def forward(self, t):
        time_emb = self.time_mlp(t)
        return time_emb


class Attention(nn.Module):
    """多头自注意力模块，供编码器和解码器 Transformer block 复用。"""

    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # 拆分 query/key/value。

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    """Transformer block 中的前馈网络。"""

    def __init__(self, in_features, hidden_features=None):
        super().__init__()
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):
    """标准 Transformer block：LayerNorm + Attention + MLP 残差结构。"""

    def __init__(self, dim, num_heads, mlp_ratio=4.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ConditionalTransformerBlock(nn.Module):
    """带 timestep 条件调制的 Transformer block，使用自适应 LayerNorm。"""

    def __init__(self, dim, num_heads, mlp_ratio=4.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))
        self.AdaptiveNorm = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 4)
        )

    def forward(self, x, t):
        attn_scale, attn_shift, mlp_scale, mlp_shift = self.AdaptiveNorm(t).chunk(4, dim=-1)
        x = x + self.attn(self.norm1(x) * (1 + attn_scale) + attn_shift)
        x = x + self.mlp(self.norm2(x) * (1 + mlp_scale) + mlp_shift)
        return x


class DAPKD_pretrain(nn.Module):
    """DAPKD 自监督预训练模型：同时学习扩散去噪和 mask token 重建。"""

    def __init__(self, dim, patch_size, num_heads=4, mlp_ratio=4.):
        super(DAPKD_pretrain, self).__init__()
        self.patch_embed = nn.Linear(dim, dim * 2)
        num_tokens = patch_size ** 2
        self.time_token = sinusoidal_time_embedding(dim=dim * 4)
        self.time_mlp = time_mlp(in_features=dim * 4, out_features=dim * 2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim * 2))
        self.pos_embed_e = get_sinusoid_encoding_table(num_tokens + 2, dim * 2)

        # 编码器：只处理未被 mask 的可见 token。
        self.encoder_block1 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block2 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block3 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block4 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)

        # 编码器到解码器的投影层。
        self.en2de_norm = nn.LayerNorm(dim * 2)
        self.encoder_to_decoder = nn.Linear(dim * 2, dim * 2)
        self.masked_token = nn.Parameter(torch.zeros(1, 1, dim * 2))
        self.pos_embed_d = get_sinusoid_encoding_table(num_tokens + 2, dim * 2)

        # 扩散解码器：预测加噪后可见 token 的去噪结果。
        self.decoder_dfs_conv1 = nn.Linear(dim * 4, dim * 2)
        self.decoder_dfs_blk1 = TransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.decoder_dfs_conv2 = nn.Linear(dim * 4, dim * 2)
        self.decoder_dfs_blk2 = TransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.decoder_dfs_conv3 = nn.Linear(dim * 4, dim * 2)
        self.decoder_dfs_blk3 = TransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.decoder_dfs_conv4 = nn.Linear(dim * 4, dim * 2)
        self.decoder_dfs_blk4 = TransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)

        # MAE 解码器：重建被 mask 的 token。
        self.decoder_mae_blk1 = TransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.decoder_mae_blk2 = TransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)

        # 两个任务各自的输出头。
        self.dfs_norm = nn.LayerNorm(dim * 2)
        self.dfs_head = nn.Linear(dim * 2, dim)
        self.mae_norm = nn.LayerNorm(dim * 2)
        self.mae_head = nn.Linear(dim * 2, dim)

        # 可学习 token 初始化。
        nn.init.trunc_normal_(self.cls_token, std=.02)
        nn.init.trunc_normal_(self.masked_token, std=.02)

    def forward(self, x, timesteps, mask):
        """返回可见 token 的去噪结果和被 mask token 的重建结果。"""

        B, N, C = x.shape
        x = self.patch_embed(x)
        time_token = self.time_mlp(self.time_token(timesteps))
        time_token = time_token.unsqueeze(dim=1)
        x = torch.cat((time_token, x), dim=1)

        cls_token = self.cls_token
        x = torch.cat((cls_token.tile(dims=(B, 1, 1)), x), dim=1)
        x = x + self.pos_embed_e.expand(B, -1, -1).type_as(x).to(x.device).clone().detach()

        # 编码阶段：拼接 cls/time token 后，只保留未 mask 的 token。
        cls_time_mask = torch.zeros((B, 2)).to(x.device)
        mask = torch.cat((cls_time_mask, mask), dim=1).bool()
        B, N, C = x.shape
        x_vis = x[~mask].reshape(B, -1, C)
        skip = []
        x_vis = self.encoder_block1(x_vis, time_token)
        skip.append(x_vis)
        x_vis = self.encoder_block2(x_vis, time_token)
        skip.append(x_vis)
        x_vis = self.encoder_block3(x_vis, time_token)
        skip.append(x_vis)
        x_vis = self.encoder_block4(x_vis, time_token)
        skip.append(x_vis)

        # 将编码器输出映射到解码器空间。
        x_vis = self.en2de_norm(x_vis)
        x_vis = self.encoder_to_decoder(x_vis)

        # 扩散解码分支：通过 skip connection 融合不同层的可见 token 表征。
        x_bar = torch.cat((x_vis, skip.pop()), dim=-1)
        x_bar = self.decoder_dfs_conv1(x_bar)
        x_bar = self.decoder_dfs_blk1(x_bar)
        x_bar = torch.cat((x_bar, skip.pop()), dim=-1)
        x_bar = self.decoder_dfs_conv2(x_bar)
        x_bar = self.decoder_dfs_blk2(x_bar)
        x_bar = torch.cat((x_bar, skip.pop()), dim=-1)
        x_bar = self.decoder_dfs_conv3(x_bar)
        x_bar = self.decoder_dfs_blk3(x_bar)
        x_bar = torch.cat((x_bar, skip.pop()), dim=-1)
        x_bar = self.decoder_dfs_conv4(x_bar)
        x_bar = self.decoder_dfs_blk4(x_bar)

        # MAE 解码分支：把可见 token 与 mask token 拼回完整序列后重建。
        pos_embed_d = self.pos_embed_d.expand(B, -1, -1).type_as(x).to(x.device).clone().detach()
        B, N, C = x.shape
        pos_embed_vis = pos_embed_d[~mask].reshape(B, -1, C)
        pos_embed_mask = pos_embed_d[mask].reshape(B, -1, C)
        x_full = torch.cat(
            [x_vis + pos_embed_vis, self.masked_token.expand(B, pos_embed_mask.shape[1], -1) + pos_embed_mask], dim=1)
        x_full = self.decoder_mae_blk1(x_full)
        x_full = self.decoder_mae_blk2(x_full)

        # 输出两个自监督任务的预测结果。
        denoise = self.dfs_head(self.dfs_norm(x_bar))
        reconstruct = self.mae_head(self.mae_norm(x_full[:, -pos_embed_mask.shape[1]:, :]))

        return denoise[:, 2:, :], reconstruct


class ConditionalTransformerFeatureExtractor(nn.Module):
    """跨域小样本学习使用的 Conditional Transformer 特征提取器。

    该模型只保留预训练模型中的 patch embedding、time embedding、CLS token、
    条件 Transformer 编码器和最终 LayerNorm。层名称与 DAPKD_pretrain 保持一致，
    便于直接加载自监督预训练得到的编码器权重，并把 CLS token 作为原型分类特征。
    """

    def __init__(self, dim, patch_size, num_heads=4, mlp_ratio=4.):
        super(ConditionalTransformerFeatureExtractor, self).__init__()
        self.patch_embed = nn.Linear(dim, dim * 2)
        num_tokens = patch_size ** 2
        self.time_token = sinusoidal_time_embedding(dim=dim * 4)
        self.time_mlp = time_mlp(in_features=dim * 4, out_features=dim * 2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim * 2))
        self.pos_embed_e = get_sinusoid_encoding_table(num_tokens + 2, dim * 2)

        # 编码器结构与预训练阶段一致，保证教师网络和学生网络都使用 ConditionalTransformer。
        self.encoder_block1 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block2 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block3 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block4 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.en2de_norm = nn.LayerNorm(dim * 2)

        nn.init.trunc_normal_(self.cls_token, std=.02)

    def forward(self, x, timesteps, mask=None):
        """输出每个 HSI patch 的 CLS 特征。

        Args:
            x: 形状为 [B, N, C] 的 token 序列，N 为 patch_size ** 2。
            timesteps: 扩散时间步，训练时用于条件归一化，测试时通常为 0。
            mask: 可选的 bool mask，形状为 [B, N]；True 表示该 token 被遮挡。
        """

        B, N, C = x.shape
        x = self.patch_embed(x)
        time_token = self.time_mlp(self.time_token(timesteps))
        time_token = time_token.unsqueeze(dim=1)
        x = torch.cat((time_token, x), dim=1)

        cls_token = self.cls_token
        x = torch.cat((cls_token.tile(dims=(B, 1, 1)), x), dim=1)
        x = x + self.pos_embed_e.expand(B, -1, -1).type_as(x).to(x.device).clone().detach()

        # mask 只作用于空间光谱 token，CLS token 和 time token 始终保留。
        if mask is not None:
            cls_time_mask = torch.zeros((B, 2), device=x.device)
            mask = torch.cat((cls_time_mask, mask.to(x.device)), dim=1).bool()
            x = x[~mask].reshape(B, -1, x.shape[-1])

        x = self.encoder_block1(x, time_token)
        x = self.encoder_block2(x, time_token)
        x = self.encoder_block3(x, time_token)
        x = self.encoder_block4(x, time_token)
        x = self.en2de_norm(x)
        return x[:, 0, :]


class DAPKD_finetune(nn.Module):
    """DAPKD 微调模型：复用预训练编码器，并用 CLS token 做分类。"""

    def __init__(self, dim, num_class, patch_size, num_heads=4, mlp_ratio=4.):
        super(DAPKD_finetune, self).__init__()
        self.patch_embed = nn.Linear(dim, dim * 2)
        num_tokens = patch_size ** 2
        self.time_token = sinusoidal_time_embedding(dim=dim * 4)
        self.time_mlp = time_mlp(in_features=dim * 4, out_features=dim * 2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim * 2))
        self.pos_embed_e = get_sinusoid_encoding_table(num_tokens + 2, dim * 2)

        # encoder
        self.encoder_block1 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block2 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block3 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block4 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)

        # encoder to decoder
        self.en2de_norm = nn.LayerNorm(dim * 2)
        self.cls_token_classifier = nn.Linear(dim * 2, num_class)

        # initialize
        nn.init.trunc_normal_(self.cls_token, std=.02)

    def forward(self, x, timesteps, mask):
        """训练阶段使用与预训练一致的 mask 协议，对 HSI patch 进行分类。"""

        B, N, C = x.shape
        x = self.patch_embed(x)
        time_token = self.time_mlp(self.time_token(timesteps))
        time_token = time_token.unsqueeze(dim=1)
        x = torch.cat((time_token, x), dim=1)

        cls_token = self.cls_token
        x = torch.cat((cls_token.tile(dims=(B, 1, 1)), x), dim=1)
        x = x + self.pos_embed_e.expand(B, -1, -1).type_as(x).to(x.device).clone().detach()

        # 训练阶段仍然 mask 部分上下文 token，以保持与预训练任务一致。
        cls_time_mask = torch.zeros((B, 2)).to(x.device)
        mask = torch.cat((cls_time_mask, mask), dim=1).bool()
        B, N, C = x.shape
        x_vis = x[~mask].reshape(B, -1, C)
        x_vis = self.encoder_block1(x_vis, time_token)
        x_vis = self.encoder_block2(x_vis, time_token)
        x_vis = self.encoder_block3(x_vis, time_token)
        x_vis = self.encoder_block4(x_vis, time_token)

        # 取 CLS token 表征作为分类头输入。
        x_vis = self.en2de_norm(x_vis)
        x_cls_token = x_vis[:, 0, :]
        y_hat_cls = self.cls_token_classifier(x_cls_token)

        return y_hat_cls
        # 可选返回 x_cls_token，用于特征可分性实验。


class DAPKD_test(nn.Module):
    """DAPKD 测试模型：推理阶段不 mask，使用完整 patch token 进行预测。"""

    def __init__(self, dim, num_class, patch_size, num_heads=4, mlp_ratio=4.):
        super(DAPKD_test, self).__init__()
        self.patch_embed = nn.Linear(dim, dim * 2)
        num_tokens = patch_size ** 2
        self.time_token = sinusoidal_time_embedding(dim=dim * 4)
        self.time_mlp = time_mlp(in_features=dim * 4, out_features=dim * 2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim * 2))
        self.pos_embed_e = get_sinusoid_encoding_table(num_tokens + 2, dim * 2)

        # 测试阶段只需要编码器和分类头。
        self.encoder_block1 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block2 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block3 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)
        self.encoder_block4 = ConditionalTransformerBlock(dim=dim * 2, num_heads=num_heads, mlp_ratio=mlp_ratio)

        # encoder to decoder
        self.en2de_norm = nn.LayerNorm(dim * 2)

        # 分类输出头。
        self.cls_token_classifier = nn.Linear(dim * 2, num_class)

    def forward(self, x, timesteps):
        """测试阶段使用完整 patch token 进行分类。"""

        B, N, C = x.shape
        x = self.patch_embed(x)
        time_token = self.time_mlp(self.time_token(timesteps))
        time_token = time_token.unsqueeze(dim=1)
        x = torch.cat((time_token, x), dim=1)

        cls_token = self.cls_token
        x = torch.cat((cls_token.tile(dims=(B, 1, 1)), x), dim=1)
        x = x + self.pos_embed_e.expand(B, -1, -1).type_as(x).to(x.device).clone().detach()

        # 推理阶段不做 mask，所有 token 都进入编码器。
        x_vis = x
        x_vis = self.encoder_block1(x_vis, time_token)
        x_vis = self.encoder_block2(x_vis, time_token)
        x_vis = self.encoder_block3(x_vis, time_token)
        x_vis = self.encoder_block4(x_vis, time_token)

        # 取 CLS token 作为整块 patch 的分类表征。
        x_vis = self.en2de_norm(x_vis)
        x_cls_token = x_vis[:, 0, :]
        y_hat_cls = self.cls_token_classifier(x_cls_token)

        return y_hat_cls
        # 可选返回 x_cls_token，用于特征可分性实验。


if __name__ == '__main__':
    # 简单自检：构造随机输入，验证预训练 forward 是否可运行。
    x = torch.rand((4, 32, 9, 9))
    timesteps = torch.randint(100, (4,))
    num_tokens = 9 * 9
    elements = np.concatenate(([1] * (num_tokens // 2), [0] * (num_tokens // 2)), axis=0)
    mask = []
    for _ in range(4):
        elements = np.random.permutation(elements)
        mask.append(np.insert(elements, num_tokens // 2, 0))
    mask = torch.Tensor(np.array(mask))
    model = DAPKD_pretrain(dim=32, patch_size=9)
    B, C, H, W = x.shape
    x = x.reshape(B, C, -1).transpose(1, 2)
    denoise, reconstruct = model(x, timesteps, mask)

    # # mask ratio = 0.5 / train stage
    # x = torch.rand((4, 32, 9, 9))
    # timesteps = torch.randint(100, (4,))
    # num_tokens = 9 * 9
    # elements = np.concatenate(([1] * (num_tokens // 2), [0] * (num_tokens // 2)), axis=0)
    # mask = []
    # for _ in range(4):
    #     elements = np.random.permutation(elements)
    #     mask.append(np.insert(elements, num_tokens // 2, 0))
    # mask = torch.Tensor(np.array(mask))
    # model = DAPKD_finetune(dim=32, num_class=9, patch_size=9)
    # B, C, H, W = x.shape
    # x = x.reshape(B, C, -1).transpose(1, 2)
    # x_cls_token, denoise, reconstruct = model(x, timesteps, mask)

    # # test stage
    # x = torch.rand((4, 32, 9, 9))
    # timesteps = torch.zeros(4)
    # model = DAPKD_test(dim=32, num_class=9, patch_size=9)
    # B, C, H, W = x.shape
    # x = x.reshape(B, C, -1).transpose(1, 2)
    # x_cls_token = model(x, timesteps)
