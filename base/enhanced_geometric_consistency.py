import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple, List
from torch import Tensor


class EnhancedIntraClassGeometricConsistency(nn.Module):
    """
    增强版类内几何一致性约束，包含多种技术创新：
    1. 多尺度原型学习
    2. 自适应原型更新
    3. 对抗式原型学习
    4. 层次化原型结构
    5. 原型置信度估计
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
        # 技术创新参数
        multi_scale: bool = False,
        num_scales: int = 3,
        adaptive_proto_update: bool = False,
        adversarial_proto: bool = False,
        hierarchical_proto: bool = False,
        proto_confidence: bool = False,
        **kwargs
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.momentum = momentum
        self.distance = distance
        self.lambda_align = lambda_align
        self.lambda_compact = lambda_compact
        self.normalize = normalize
        
        # 技术创新开关
        self.multi_scale = multi_scale
        self.num_scales = num_scales
        self.adaptive_proto_update = adaptive_proto_update
        self.adversarial_proto = adversarial_proto
        self.hierarchical_proto = hierarchical_proto
        self.proto_confidence = proto_confidence
        
        # 基础原型
        proto_eeg = torch.zeros(num_classes, feature_dim)
        proto_img = torch.zeros(num_classes, feature_dim)
        if device is not None:
            proto_eeg = proto_eeg.to(device)
            proto_img = proto_img.to(device)
            
        self.register_buffer("proto_eeg", proto_eeg)
        self.register_buffer("proto_img", proto_img)
        self.register_buffer("proto_eeg_init", torch.zeros(num_classes, dtype=torch.bool))
        self.register_buffer("proto_img_init", torch.zeros(num_classes, dtype=torch.bool))
        
        # 技术创新1: 多尺度原型学习
        if self.multi_scale:
            self.scale_projectors = nn.ModuleList()
            self.multi_scale_protos_eeg = nn.ParameterList()
            self.multi_scale_protos_img = nn.ParameterList()
            
            current_dim = feature_dim
            for scale in range(num_scales):
                if scale == 0:
                    # 原始尺度
                    self.scale_projectors.append(nn.Identity())
                else:
                    # 降维投影
                    next_dim = max(64, current_dim // 2)
                    self.scale_projectors.append(
                        nn.Sequential(
                            nn.Linear(current_dim, next_dim),
                            nn.ReLU(),
                            nn.LayerNorm(next_dim)
                        )
                    )
                    current_dim = next_dim
                
                # 每个尺度的原型
                scale_proto_eeg = torch.zeros(num_classes, current_dim)
                scale_proto_img = torch.zeros(num_classes, current_dim)
                if device is not None:
                    scale_proto_eeg = scale_proto_eeg.to(device)
                    scale_proto_img = scale_proto_img.to(device)
                
                self.multi_scale_protos_eeg.append(nn.Parameter(scale_proto_eeg))
                self.multi_scale_protos_img.append(nn.Parameter(scale_proto_img))
        
        # 技术创新2: 自适应原型更新参数
        if self.adaptive_proto_update:
            self.confidence_weight = kwargs.get('confidence_weight', 0.3)
            self.min_momentum = kwargs.get('min_momentum', 0.7)
            self.max_momentum = kwargs.get('max_momentum', 0.95)
            self.register_buffer("proto_confidence_eeg", torch.ones(num_classes))
            self.register_buffer("proto_confidence_img", torch.ones(num_classes))
        
        # 技术创新3: 对抗式原型学习
        if self.adversarial_proto:
            self.adv_proto_eps = kwargs.get('adv_proto_eps', 0.1)
            self.adv_proto_weight = kwargs.get('adv_proto_weight', 0.1)
        
        # 技术创新4: 层次化原型结构
        if self.hierarchical_proto:
            self.num_hierarchy = kwargs.get('num_hierarchy', 2)
            self.super_proto_weight = kwargs.get('super_proto_weight', 0.1)
            
            # 构建层次化结构
            self.hierarchy_assignment = self._build_hierarchy(num_classes, self.num_hierarchy)
            
            # 超类原型
            num_super_classes = len(set(self.hierarchy_assignment.values()))
            super_proto_eeg = torch.zeros(num_super_classes, feature_dim)
            super_proto_img = torch.zeros(num_super_classes, feature_dim)
            if device is not None:
                super_proto_eeg = super_proto_eeg.to(device)
                super_proto_img = super_proto_img.to(device)
            
            self.register_buffer("super_proto_eeg", super_proto_eeg)
            self.register_buffer("super_proto_img", super_proto_img)
        
        # 技术创新5: 原型置信度估计
        if self.proto_confidence:
            self.confidence_type = kwargs.get('confidence_type', 'entropy')
            self.confidence_threshold = kwargs.get('confidence_threshold', 0.8)
            self.consistency_weight = kwargs.get('consistency_weight', 0.2)

    def _build_hierarchy(self, num_classes: int, num_levels: int) -> Dict[int, int]:
        """构建类别的层次化分配"""
        # 简单的均匀分配策略，实际应用中可以基于语义相似性
        classes_per_super = max(1, num_classes // (num_levels ** 2))
        hierarchy = {}
        for i in range(num_classes):
            super_class = i // classes_per_super
            hierarchy[i] = min(super_class, num_levels ** 2 - 1)
        return hierarchy

    def _compute_adaptive_momentum(self, confidence: Tensor) -> Tensor:
        """基于置信度计算自适应动量参数"""
        # 高置信度 -> 高动量(稳定)，低置信度 -> 低动量(快速适应)
        adaptive_momentum = self.min_momentum + (self.max_momentum - self.min_momentum) * confidence
        return adaptive_momentum

    def _generate_adversarial_prototypes(
        self, 
        proto_eeg: Tensor, 
        proto_img: Tensor, 
        features_eeg: Tensor, 
        features_img: Tensor, 
        labels: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """生成对抗性原型扰动"""
        proto_eeg_adv = proto_eeg.clone()
        proto_img_adv = proto_img.clone()
        
        # 计算梯度并添加扰动
        proto_eeg_adv.requires_grad_(True)
        proto_img_adv.requires_grad_(True)
        
        # 简化的对抗损失
        selected_proto_eeg = proto_eeg_adv[labels]
        selected_proto_img = proto_img_adv[labels]
        
        dist_eeg = F.mse_loss(features_eeg, selected_proto_img)
        dist_img = F.mse_loss(features_img, selected_proto_eeg)
        adv_loss = dist_eeg + dist_img
        
        # 计算梯度
        grad_eeg = torch.autograd.grad(adv_loss, proto_eeg_adv, retain_graph=True)[0]
        grad_img = torch.autograd.grad(adv_loss, proto_img_adv, retain_graph=True)[0]
        
        # 添加扰动
        proto_eeg_adv = proto_eeg + self.adv_proto_eps * F.normalize(grad_eeg, dim=-1)
        proto_img_adv = proto_img + self.adv_proto_eps * F.normalize(grad_img, dim=-1)
        
        return proto_eeg_adv.detach(), proto_img_adv.detach()

    def _estimate_prototype_confidence(
        self, 
        features: Tensor, 
        prototype: Tensor, 
        labels: Tensor,
        confidence_type: str = 'entropy'
    ) -> Tensor:
        """估计原型的置信度"""
        if confidence_type == 'entropy':
            # 基于特征分布熵估计置信度
            selected_proto = prototype[labels]
            distances = F.pairwise_distance(features, selected_proto)
            # 距离越小，置信度越高
            confidence = torch.exp(-distances)
        elif confidence_type == 'consistency':
            # 基于类内一致性估计置信度
            confidence = torch.ones_like(labels, dtype=torch.float)
            for label in labels.unique():
                mask = (labels == label)
                if mask.sum() > 1:
                    class_features = features[mask]
                    class_proto = prototype[label]
                    # 计算类内特征的一致性
                    consistency = 1.0 / (1.0 + torch.var(class_features, dim=0).mean())
                    confidence[mask] = consistency
        else:
            confidence = torch.ones_like(labels, dtype=torch.float)
            
        return confidence

    @torch.no_grad()
    def _update_prototype_enhanced(
        self, 
        features: Tensor, 
        labels: Tensor, 
        which: str
    ):
        """增强版原型更新"""
        device = features.device
        unique_labels = labels.unique()
        
        for c in unique_labels:
            c_idx = c.item()
            mask = (labels == c)
            if mask.any():
                class_features = features[mask].mean(dim=0)
                if self.normalize:
                    class_features = F.normalize(class_features, dim=-1)
                
                # 获取当前原型
                if which == "eeg":
                    current_proto = self.proto_eeg[c_idx]
                    is_init = self.proto_eeg_init[c_idx]
                else:
                    current_proto = self.proto_img[c_idx]
                    is_init = self.proto_img_init[c_idx]
                
                # 计算更新动量
                momentum = self.momentum
                if self.adaptive_proto_update:
                    # 估计置信度
                    if which == "eeg":
                        confidence = self.proto_confidence_eeg[c_idx]
                    else:
                        confidence = self.proto_confidence_img[c_idx]
                    momentum = self._compute_adaptive_momentum(confidence)
                
                # 更新原型
                if not is_init:
                    new_proto = class_features
                    if which == "eeg":
                        self.proto_eeg[c_idx] = new_proto
                        self.proto_eeg_init[c_idx] = True
                    else:
                        self.proto_img[c_idx] = new_proto
                        self.proto_img_init[c_idx] = True
                else:
                    new_proto = momentum * current_proto + (1 - momentum) * class_features
                    if which == "eeg":
                        self.proto_eeg[c_idx] = new_proto
                    else:
                        self.proto_img[c_idx] = new_proto
                
                # 更新置信度
                if self.adaptive_proto_update:
                    new_confidence = self._estimate_prototype_confidence(
                        features[mask], 
                        new_proto.unsqueeze(0), 
                        torch.zeros(mask.sum(), device=device, dtype=torch.long),
                        confidence_type='entropy'
                    ).mean()
                    
                    if which == "eeg":
                        self.proto_confidence_eeg[c_idx] = new_confidence
                    else:
                        self.proto_confidence_img[c_idx] = new_confidence

    def _dist(self, x: Tensor, y: Tensor) -> Tensor:
        """计算距离"""
        if self.distance == "l2":
            return torch.norm(x - y, dim=-1)
        elif self.distance == "l1":
            return torch.abs(x - y).sum(dim=-1)
        else:
            # cosine distance
            x_n = F.normalize(x, dim=-1)
            y_n = F.normalize(y, dim=-1)
            return 1.0 - (x_n * y_n).sum(dim=-1)

    def forward(
        self,
        eeg_semantic: Tensor,
        img_semantic: Tensor,
        labels: Tensor,
    ) -> Dict[str, Tensor]:
        """
        前向传播，包含所有技术创新
        """
        if self.normalize:
            eeg_semantic = F.normalize(eeg_semantic, dim=-1)
            img_semantic = F.normalize(img_semantic, dim=-1)

        # 更新原型
        self._update_prototype_enhanced(eeg_semantic, labels, which="eeg")
        self._update_prototype_enhanced(img_semantic, labels, which="img")

        # 基础几何一致性损失
        eeg_proto_for_img = self.proto_eeg[labels]
        img_proto_for_eeg = self.proto_img[labels]
        
        d_img = self._dist(img_semantic, eeg_proto_for_img)
        d_eeg = self._dist(eeg_semantic, img_proto_for_eeg)
        
        align_loss = F.l1_loss(d_img, d_eeg)
        compact_loss = d_img.mean() + d_eeg.mean()
        
        total_loss = self.lambda_align * align_loss + self.lambda_compact * compact_loss
        
        results = {
            'geo_align_loss': align_loss,
            'geo_compact_loss': compact_loss,
            'geo_total_loss': total_loss,
        }
        
        # 技术创新1: 多尺度损失
        if self.multi_scale:
            multi_scale_loss = 0.0
            current_eeg = eeg_semantic
            current_img = img_semantic
            
            for scale, projector in enumerate(self.scale_projectors):
                if scale > 0:
                    current_eeg = projector(current_eeg)
                    current_img = projector(current_img)
                
                # 在当前尺度上计算损失
                scale_align_loss = F.mse_loss(current_eeg, current_img)
                multi_scale_loss += scale_align_loss
            
            results['multi_scale_loss'] = multi_scale_loss / len(self.scale_projectors)
            results['geo_total_loss'] = results['geo_total_loss'] + 0.1 * results['multi_scale_loss']
        
        # 技术创新3: 对抗式原型学习（仅在训练且开启梯度时启用，避免验证阶段无梯度报错）
        if self.adversarial_proto and self.training and torch.is_grad_enabled():
            proto_eeg_adv, proto_img_adv = self._generate_adversarial_prototypes(
                self.proto_eeg, self.proto_img, eeg_semantic, img_semantic, labels
            )
            # 对抗损失
            eeg_proto_adv_for_img = proto_eeg_adv[labels]
            img_proto_adv_for_eeg = proto_img_adv[labels]
            d_img_adv = self._dist(img_semantic, eeg_proto_adv_for_img)
            d_eeg_adv = self._dist(eeg_semantic, img_proto_adv_for_eeg)
            adv_loss = F.l1_loss(d_img_adv, d_eeg_adv)
            results['adversarial_loss'] = adv_loss
            results['geo_total_loss'] = results['geo_total_loss'] + self.adv_proto_weight * adv_loss
        
        # 技术创新4: 层次化损失
        if self.hierarchical_proto:
            hierarchical_loss = 0.0
            for label in labels.unique():
                mask = (labels == label)
                super_class = self.hierarchy_assignment[label.item()]
                
                if mask.sum() > 0:
                    class_eeg_features = eeg_semantic[mask]
                    class_img_features = img_semantic[mask]
                    
                    # 与超类原型的距离
                    super_eeg_proto = self.super_proto_eeg[super_class]
                    super_img_proto = self.super_proto_img[super_class]
                    
                    super_dist_eeg = self._dist(class_eeg_features, super_eeg_proto.unsqueeze(0)).mean()
                    super_dist_img = self._dist(class_img_features, super_img_proto.unsqueeze(0)).mean()
                    
                    hierarchical_loss += F.l1_loss(super_dist_eeg, super_dist_img)
            
            results['hierarchical_loss'] = hierarchical_loss
            results['geo_total_loss'] = results['geo_total_loss'] + self.super_proto_weight * hierarchical_loss
        
        # 技术创新5: 置信度损失
        if self.proto_confidence:
            confidence_loss = 0.0
            for label in labels.unique():
                mask = (labels == label)
                if mask.sum() > 1:  # 需要多个样本来计算置信度
                    class_eeg_features = eeg_semantic[mask]
                    class_img_features = img_semantic[mask]
                    
                    # 估计类内一致性
                    eeg_consistency = 1.0 / (1.0 + torch.var(class_eeg_features, dim=0).mean())
                    img_consistency = 1.0 / (1.0 + torch.var(class_img_features, dim=0).mean())
                    
                    confidence_loss += F.l1_loss(eeg_consistency, img_consistency)
            
            results['confidence_loss'] = confidence_loss
            results['geo_total_loss'] = results['geo_total_loss'] + self.consistency_weight * confidence_loss
        
        return results
