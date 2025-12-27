import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class IntraClassGeometricConsistency(nn.Module):
    """
    类内几何一致性约束：保持视觉样本与对应EEG原型之间的欧氏距离在跨模态上保持一致。

    用法：
    - 维护每个类别的EEG与视觉原型（指数滑动平均）。
    - 对于一个batch，计算：
      d_img = ||z_img - proto_eeg[label]||_2
      d_eeg = ||z_eeg - proto_img[label]||_2
      使 d_img 与 d_eeg 一致（L1/L2）。
    - 还可加入类内紧致度约束：样本靠近同类跨模态原型。
    """
    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        momentum: float = 0.9,
        distance: str = "l2",
        lambda_align: float = 1.0,
        lambda_compact: float = 0.1,
        normalize: bool = True,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.momentum = momentum
        self.distance = distance
        self.lambda_align = lambda_align
        self.lambda_compact = lambda_compact
        self.normalize = normalize

        proto_eeg = torch.zeros(num_classes, feature_dim)
        proto_img = torch.zeros(num_classes, feature_dim)
        if device is not None:
            proto_eeg = proto_eeg.to(device)
            proto_img = proto_img.to(device)
        self.register_buffer("proto_eeg", proto_eeg)
        self.register_buffer("proto_img", proto_img)
        self.register_buffer("proto_eeg_init", torch.zeros(num_classes, dtype=torch.bool))
        self.register_buffer("proto_img_init", torch.zeros(num_classes, dtype=torch.bool))

    def _dist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.distance == "l2":
            return torch.norm(x - y, dim=-1)
        elif self.distance == "l1":
            return torch.abs(x - y).sum(dim=-1)
        else:
            # cosine distance
            x_n = F.normalize(x, dim=-1)
            y_n = F.normalize(y, dim=-1)
            return 1.0 - (x_n * y_n).sum(dim=-1)

    @torch.no_grad()
    def _update_proto(self, z: torch.Tensor, labels: torch.Tensor, which: str):
        # z: [B, D]
        # 按类别求均值后更新EMA原型
        device = z.device
        for c in labels.unique():
            c = c.item()
            mask = (labels == c)
            if mask.any():
                z_c = z[mask].mean(dim=0)
                if self.normalize:
                    z_c = F.normalize(z_c, dim=-1)
                if which == "eeg":
                    if not self.proto_eeg_init[c]:
                        self.proto_eeg[c] = z_c
                        self.proto_eeg_init[c] = True
                    else:
                        self.proto_eeg[c] = self.momentum * self.proto_eeg[c] + (1 - self.momentum) * z_c
                else:
                    if not self.proto_img_init[c]:
                        self.proto_img[c] = z_c
                        self.proto_img_init[c] = True
                    else:
                        self.proto_img[c] = self.momentum * self.proto_img[c] + (1 - self.momentum) * z_c

    def forward(
        self,
        eeg_semantic: torch.Tensor,
        img_semantic: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            eeg_semantic: [B, D]
            img_semantic: [B, D]
            labels: [B] 类别id（若不可用，可用样本索引作为伪标签或对角index）
        Returns:
            {
                'geo_align_loss': 标量
                'geo_compact_loss': 标量
                'geo_total_loss': 标量
            }
        """
        if self.normalize:
            eeg_semantic = F.normalize(eeg_semantic, dim=-1)
            img_semantic = F.normalize(img_semantic, dim=-1)

        with torch.no_grad():
            self._update_proto(eeg_semantic, labels, which="eeg")
            self._update_proto(img_semantic, labels, which="img")

        # 取对应类别的跨模态原型
        eeg_proto_for_img = self.proto_eeg[labels]
        img_proto_for_eeg = self.proto_img[labels]

        d_img = self._dist(img_semantic, eeg_proto_for_img)
        d_eeg = self._dist(eeg_semantic, img_proto_for_eeg)

        align_loss = F.l1_loss(d_img, d_eeg)

        # 紧致度：样本靠近对应跨模态原型
        compact_img = d_img.mean()
        compact_eeg = d_eeg.mean()
        compact_loss = compact_img + compact_eeg

        total = self.lambda_align * align_loss + self.lambda_compact * compact_loss

        return {
            'geo_align_loss': align_loss,
            'geo_compact_loss': compact_loss,
            'geo_total_loss': total,
        }
