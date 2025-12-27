import math
import os
from typing import List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class DepthwiseGaussianBlur(nn.Module):
    """
    可微高斯模糊（深度可分离），支持多sigma混合：
    - 输入: x [B, C, H, W]
    - 预先构造若干个 1D 高斯核，进行横、竖向 depthwise 卷积
    - 输出: 由 softmax 权重融合的可变模糊图像
    """
    def __init__(self, channels: int, sigmas: List[float] = (0.5, 1.0, 2.0, 4.0), kernel_size: Optional[int] = None):
        super().__init__()
        self.channels = channels
        self.sigmas = list(sigmas)
        self.kernels_h = nn.ModuleList()
        self.kernels_v = nn.ModuleList()

        for sigma in self.sigmas:
            k = kernel_size if kernel_size is not None else max(3, int(2 * math.ceil(3 * sigma) + 1))
            if k % 2 == 0:
                k += 1
            # 1D gaussian
            coords = torch.arange(k) - (k - 1) / 2
            g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
            g = g / (g.sum() + 1e-8)
            weight_h = g.view(1, 1, 1, k).repeat(channels, 1, 1, 1)
            weight_v = g.view(1, 1, k, 1).repeat(channels, 1, 1, 1)
            conv_h = nn.Conv2d(channels, channels, kernel_size=(1, k), groups=channels, bias=False, padding=(0, k // 2))
            conv_v = nn.Conv2d(channels, channels, kernel_size=(k, 1), groups=channels, bias=False, padding=(k // 2, 0))
            conv_h.weight.data = weight_h
            conv_v.weight.data = weight_v
            for p in conv_h.parameters():
                p.requires_grad = False
            for p in conv_v.parameters():
                p.requires_grad = False
            self.kernels_h.append(conv_h)
            self.kernels_v.append(conv_v)

    def forward(self, x: torch.Tensor, mix_weights: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]
        mix_weights: [B, K, H, W]，K 为 sigma 数目，对每个位置的核权重（softmax 后）
        """
        assert x.dim() == 4
        b, c, h, w = x.shape
        k = len(self.sigmas)
        assert mix_weights.shape == (b, k, h, w)
        outs = []
        for i in range(k):
            y = self.kernels_h[i](x)
            y = self.kernels_v[i](y)
            outs.append(y)
        y_stack = torch.stack(outs, dim=1)  # [B, K, C, H, W]
        mix = mix_weights.unsqueeze(2)      # [B, K, 1, H, W]
        y = (y_stack * mix).sum(dim=1)      # [B, C, H, W]
        return y


class SmallFeatureExtractor(nn.Module):
    """
    轻量卷积特征提取器，用于预测 mask 与核混合权重。
    """
    def __init__(self, in_channels: int = 3, hidden_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LearnableFoveation(nn.Module):
    """
    MaskBlend 最小可行版：
    - 预测连续遮罩 M ∈ (0,1) 与多核混合权重 W (softmax)
    - 输出 y = M ⊙ x + (1 − M) ⊙ Blur_mix(x)
    - 附带预算损失与 TV 平滑正则
    """
    def __init__(
        self,
        image_size: Tuple[int, int] = (224, 224),
        num_kernels: int = 4,
        sigmas: Optional[List[float]] = None,
        budget_ratio: float = 0.3,
        lambda_budget: float = 1e-2,
        lambda_tv: float = 1e-3,
    ):
        super().__init__()
        self.h, self.w = image_size
        self.num_kernels = int(num_kernels)
        self.sigmas = sigmas if sigmas is not None else [0.5, 1.0, 2.0, 4.0][: self.num_kernels]
        self.feature = SmallFeatureExtractor(3, 32)
        self.mask_head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(16, 1, 1), nn.Sigmoid()
        )
        self.kernel_head = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, self.num_kernels, 1)
        )
        self.blur = DepthwiseGaussianBlur(channels=3, sigmas=self.sigmas)

        # 预算与正则
        self.register_buffer('budget_target', torch.tensor(float(budget_ratio)))
        self.lambda_budget = float(lambda_budget)
        self.lambda_tv = float(lambda_tv)

        # 最近一次前向的正则项（供外部读取与记录）
        self.last_regularization = {
            'fov_budget_loss': torch.tensor(0.0),
            'fov_tv_loss': torch.tensor(0.0),
        }

    @staticmethod
    def tv_loss(x: torch.Tensor) -> torch.Tensor:
        dh = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
        dw = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
        return dh + dw

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [B, 3, H, W] ∈ [0,1]
        return: y, mask
        """
        assert x.dim() == 4 and x.shape[1] == 3
        feats = self.feature(x)
        mask = self.mask_head(feats).clamp(0.0, 1.0)
        kernel_logits = self.kernel_head(feats)
        kernel_mix = F.softmax(kernel_logits, dim=1)

        x_blur = self.blur(x, kernel_mix)
        y = mask * x + (1.0 - mask) * x_blur

        # 正则项
        mask_mean = mask.mean()
        budget_loss = (mask_mean - self.budget_target).abs()
        tv = self.tv_loss(mask)
        self.last_regularization = {
            'fov_budget_loss': budget_loss.detach(),
            'fov_tv_loss': tv.detach(),
        }
        reg = self.lambda_budget * budget_loss + self.lambda_tv * tv
        # 将正则以附加属性返回（不直接加在 y 上）
        y.regularization = reg
        y.mask = mask
        return y, mask


class STNFoveation(nn.Module):
    """
    简化版 STN 注视模型：预测 (cx, cy, s) 并进行仿射采样，作为清晰区域；
    输出与模糊背景融合。
    """
    def __init__(
        self,
        image_size: Tuple[int, int] = (224, 224),
        background_sigmas: List[float] = (2.0, 4.0),
        lambda_tv: float = 1e-3,
    ):
        super().__init__()
        self.h, self.w = image_size
        self.locnet = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 3),
        )
        # 初始化 (cx, cy, s) ~ (0,0,0) 表示中心和单位尺度
        with torch.no_grad():
            self.locnet[-1].weight.zero_()
            self.locnet[-1].bias.zero_()

        self.blur_bg = DepthwiseGaussianBlur(channels=3, sigmas=list(background_sigmas))
        self.lambda_tv = float(lambda_tv)
        self.last_regularization = {
            'fov_tv_loss': torch.tensor(0.0),
        }

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        theta_raw = self.locnet(x)  # [B, 3] -> (tx, ty, log_scale)
        tx = torch.tanh(theta_raw[:, 0])
        ty = torch.tanh(theta_raw[:, 1])
        s = torch.sigmoid(theta_raw[:, 2]) * 0.8 + 0.2  # s ∈ (0.2, 1.0)

        # 将 (tx, ty, s) 转为仿射矩阵：先缩放再平移
        zeros = torch.zeros_like(s)
        theta = torch.stack([
            s, zeros, tx,
            zeros, s, ty
        ], dim=1).view(-1, 2, 3)

        grid = F.affine_grid(theta, size=(b, c, h, w), align_corners=False)
        fovea = F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)

        # 背景模糊
        w_bg = torch.zeros(b, self.blur_bg.kernels_h.__len__(), h, w, device=x.device)
        w_bg[:, 0, :, :] = 0.3
        if w_bg.shape[1] > 1:
            w_bg[:, 1, :, :] = 0.7
        bg = self.blur_bg(x, F.softmax(w_bg, dim=1))
        # 简单融合：中心区域由 fovea 提供，使用软掩码（依据采样位移）
        # 这里用 fovea 的梯度图近似掩码平滑性
        mask = torch.clamp(1.0 - ((fovea - x).abs().mean(dim=1, keepdim=True) * 5.0), 0.0, 1.0)
        y = mask * fovea + (1.0 - mask) * bg

        tv = ((mask[:, :, 1:, :] - mask[:, :, :-1, :]).abs().mean() + (mask[:, :, :, 1:] - mask[:, :, :, :-1]).abs().mean())
        self.last_regularization = {
            'fov_tv_loss': tv.detach(),
        }
        y.regularization = self.lambda_tv * tv
        y.mask = mask
        return y, mask


class DynamicTokenRouter(nn.Module):
    """
    动态 token 门控（特征级最小实现）：
    - 输入 tokens: [B, K, D]
    - 输出聚合后的特征: [B, D]
    """
    def __init__(self, token_dim: int, hidden_dim: int = 512, max_tokens: int = 64, lambda_entropy: float = 1e-3):
        super().__init__()
        self.max_tokens = int(max_tokens)
        self.scorer = nn.Sequential(
            nn.Linear(token_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.lambda_entropy = float(lambda_entropy)
        self.last_regularization = {
            'token_entropy': torch.tensor(0.0),
        }

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        assert tokens.dim() == 3  # [B, K, D]
        b, k, d = tokens.shape
        if k > self.max_tokens:
            tokens = tokens[:, : self.max_tokens, :]
            k = self.max_tokens
        scores = self.scorer(tokens).squeeze(-1)  # [B, K]
        weights = F.softmax(scores, dim=-1)       # [B, K]
        agg = torch.bmm(weights.unsqueeze(1), tokens).squeeze(1)  # [B, D]
        # 记录熵以鼓励稀疏选择
        entropy = -(weights * (weights.clamp_min(1e-8).log())).sum(dim=-1).mean()
        self.last_regularization = {
            'token_entropy': entropy.detach(),
        }
        agg.regularization = self.lambda_entropy * entropy
        return agg


class GlimpsePolicy(nn.Module):
    """
    软选择多处“凝视”区域，产生软掩码并与背景融合（可作 RL 的可微近似）。
    """
    def __init__(self, image_size: Tuple[int, int] = (224, 224), num_glimpses: int = 3, sigma: float = 0.15):
        super().__init__()
        self.h, self.w = image_size
        self.num_glimpses = int(num_glimpses)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 2 * num_glimpses)
        )
        self.log_scale = nn.Parameter(torch.zeros(1))
        self.sigma = float(sigma)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        # 生成若干二维高斯的中心（归一化）
        cxcy = self.fc(x)  # [B, 2G]
        cx = torch.tanh(cxcy[:, 0::2]).unsqueeze(-1).unsqueeze(-1)
        cy = torch.tanh(cxcy[:, 1::2]).unsqueeze(-1).unsqueeze(-1)

        # 构造坐标网格
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=x.device),
            torch.linspace(-1, 1, w, device=x.device),
            indexing='ij',
        )
        xx = xx.view(1, 1, h, w)
        yy = yy.view(1, 1, h, w)

        # 累加多个高斯形成软掩码
        mask = 0.0
        for i in range(self.num_glimpses):
            dx = (xx - cx[:, i : i + 1]) ** 2
            dy = (yy - cy[:, i : i + 1]) ** 2
            m = torch.exp(-(dx + dy) / (2 * (self.sigma ** 2)))
            mask = mask + m
        mask = torch.clamp(mask, 0.0, 1.0)

        # 背景统一中等模糊
        blur = DepthwiseGaussianBlur(channels=3, sigmas=[2.0, 4.0])
        w_bg = torch.zeros(b, 2, h, w, device=x.device)
        w_bg[:, 0] = 0.4
        w_bg[:, 1] = 0.6
        bg = blur(x, F.softmax(w_bg, dim=1))
        y = mask * x + (1.0 - mask) * bg
        # 平滑性正则
        tv = (mask[:, :, 1:, :] - mask[:, :, :-1, :]).abs().mean() + (mask[:, :, :, 1:] - mask[:, :, :, :-1]).abs().mean()
        y.regularization = 1e-3 * tv
        y.mask = mask
        return y, mask


