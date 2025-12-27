"""
Neural Semantic Geometry Module
实现神经语义几何假设的核心组件
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List, Optional
import numpy as np
from scipy.stats import spearmanr


class NeuralSemanticGeometry(nn.Module):
    """
    神经语义几何假设的实现：
    1. 局部邻域一致性 (Local Neighborhood Consistency)
    2. 距离序关系保持 (Distance Order Preservation) 
    3. 几何同构性约束 (Geometric Isomorphism)
    """
    
    def __init__(
        self,
        k_neighbors: int = 10,
        lambda_neighbor: float = 1.0,
        lambda_order: float = 0.5,
        lambda_isomorphism: float = 0.3,
        distance_metric: str = "cosine",
        temperature: float = 0.1,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.k_neighbors = k_neighbors
        self.lambda_neighbor = lambda_neighbor
        self.lambda_order = lambda_order  
        self.lambda_isomorphism = lambda_isomorphism
        self.distance_metric = distance_metric
        self.temperature = temperature
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 用于记录邻域一致性的累积统计
        self.register_buffer("neighbor_consistency_history", torch.tensor(0.0))
        self.register_buffer("update_count", torch.tensor(0))
        
    def compute_distance_matrix(self, features: torch.Tensor) -> torch.Tensor:
        """计算特征间的距离矩阵"""
        if self.distance_metric == "cosine":
            # 余弦距离: 1 - cosine_similarity
            features_norm = F.normalize(features, dim=-1)
            similarity = torch.mm(features_norm, features_norm.t())
            distance = 1.0 - similarity
        elif self.distance_metric == "euclidean":
            # 欧氏距离
            features_expanded = features.unsqueeze(1)  # [B, 1, D]
            features_transposed = features.unsqueeze(0)  # [1, B, D]
            distance = torch.sqrt(((features_expanded - features_transposed) ** 2).sum(dim=2))
        else:
            raise ValueError(f"Unsupported distance metric: {self.distance_metric}")
        return distance
    
    def get_k_neighbors(self, distance_matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取每个样本的k近邻"""
        # 排除自身 (对角线设为无穷大)
        distance_matrix = distance_matrix + torch.eye(distance_matrix.size(0), device=distance_matrix.device) * float('inf')
        
        # 获取k近邻的索引和距离
        k = min(self.k_neighbors, distance_matrix.size(0) - 1)
        neighbor_distances, neighbor_indices = torch.topk(distance_matrix, k, dim=1, largest=False)
        
        return neighbor_indices, neighbor_distances
    
    def compute_neighbor_consistency_loss(
        self, 
        brain_features: torch.Tensor, 
        visual_features: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算局部邻域一致性损失
        要求：概念A在视觉空间的k近邻应与其在脑空间的k近邻高度重叠
        """
        # 计算两个模态的距离矩阵
        brain_dist = self.compute_distance_matrix(brain_features)
        visual_dist = self.compute_distance_matrix(visual_features)
        
        # 获取k近邻
        brain_neighbors, _ = self.get_k_neighbors(brain_dist)  # [B, k]
        visual_neighbors, _ = self.get_k_neighbors(visual_dist)  # [B, k]
        
        # 计算邻域重叠率
        batch_size = brain_features.size(0)
        neighbor_overlaps = []
        
        for i in range(batch_size):
            brain_set = set(brain_neighbors[i].cpu().numpy())
            visual_set = set(visual_neighbors[i].cpu().numpy())
            overlap = len(brain_set & visual_set)
            overlap_ratio = overlap / self.k_neighbors
            neighbor_overlaps.append(overlap_ratio)
        
        # 将重叠率转换为损失（重叠率越高，损失越低）
        dev = brain_features.device
        overlap_tensor = torch.tensor(neighbor_overlaps, device=dev)
        consistency_loss = 1.0 - overlap_tensor.mean()
        
        # 更新历史统计
        with torch.no_grad():
            current_consistency = overlap_tensor.mean()
            self.neighbor_consistency_history = (
                self.neighbor_consistency_history * self.update_count + current_consistency
            ) / (self.update_count + 1)
            self.update_count += 1
        
        metrics = {
            "neighbor_overlap_ratio": overlap_tensor.mean().item(),
            "neighbor_consistency_history": self.neighbor_consistency_history.item()
        }
        
        return consistency_loss, metrics
    
    def compute_distance_order_loss(
        self, 
        brain_features: torch.Tensor, 
        visual_features: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算距离序关系保持损失
        要求："A比B更接近C"的三元关系在两个空间中保持一致
        """
        brain_dist = self.compute_distance_matrix(brain_features)
        visual_dist = self.compute_distance_matrix(visual_features)
        
        batch_size = brain_features.size(0)
        
        # 随机采样三元组 (anchor, positive, negative)
        num_triplets = min(batch_size * 2, 100)  # 控制计算复杂度
        order_consistencies = []
        
        for _ in range(num_triplets):
            # 随机选择三个不同的样本
            indices = torch.randperm(batch_size, device=brain_features.device)[:3]
            a, b, c = indices[0], indices[1], indices[2]
            
            # 在脑空间中：d(a,b) vs d(a,c)
            brain_ab = brain_dist[a, b]
            brain_ac = brain_dist[a, c]
            brain_order = (brain_ab < brain_ac).float()  # 1 if b closer to a than c
            
            # 在视觉空间中：d(a,b) vs d(a,c)  
            visual_ab = visual_dist[a, b]
            visual_ac = visual_dist[a, c]
            visual_order = (visual_ab < visual_ac).float()  # 1 if b closer to a than c
            
            # 序关系一致性
            order_consistency = (brain_order == visual_order).float()
            order_consistencies.append(order_consistency)
        
        if order_consistencies:
            order_tensor = torch.stack(order_consistencies)
            order_loss = 1.0 - order_tensor.mean()
            order_accuracy = order_tensor.mean().item()
        else:
            order_loss = torch.tensor(0.0, device=brain_features.device)
            order_accuracy = 0.0
        
        metrics = {
            "distance_order_accuracy": order_accuracy,
            "num_triplets_sampled": len(order_consistencies)
        }
        
        return order_loss, metrics
    
    def compute_geometric_isomorphism_loss(
        self, 
        brain_features: torch.Tensor, 
        visual_features: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算几何同构性损失
        要求：两个空间的距离矩阵之间保持结构相似性
        """
        brain_dist = self.compute_distance_matrix(brain_features)
        visual_dist = self.compute_distance_matrix(visual_features)
        
        # 方法1：距离矩阵的Frobenius范数差异
        # 先标准化距离矩阵到[0,1]范围
        brain_dist_norm = (brain_dist - brain_dist.min()) / (brain_dist.max() - brain_dist.min() + 1e-8)
        visual_dist_norm = (visual_dist - visual_dist.min()) / (visual_dist.max() - visual_dist.min() + 1e-8)
        
        frobenius_loss = F.mse_loss(brain_dist_norm, visual_dist_norm)
        
        # 方法2：距离矩阵的秩相关系数
        brain_flat = brain_dist.flatten().detach().cpu().numpy()
        visual_flat = visual_dist.flatten().detach().cpu().numpy()
        
        try:
            rank_corr, _ = spearmanr(brain_flat, visual_flat)
            rank_corr = float(rank_corr) if not np.isnan(rank_corr) else 0.0
        except:
            rank_corr = 0.0
        
        # 将相关系数转换为损失（相关系数越高，损失越低）
        correlation_loss = 1.0 - abs(rank_corr)
        correlation_loss_tensor = torch.tensor(correlation_loss, device=brain_features.device)
        
        # 综合损失
        isomorphism_loss = 0.5 * frobenius_loss + 0.5 * correlation_loss_tensor
        
        metrics = {
            "frobenius_distance": frobenius_loss.item(),
            "rank_correlation": rank_corr,
            "geometric_isomorphism_score": 1.0 - isomorphism_loss.item()
        }
        
        return isomorphism_loss, metrics
    
    def forward(
        self, 
        brain_features: torch.Tensor, 
        visual_features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播：计算神经语义几何损失
        
        Args:
            brain_features: [B, D] 脑信号特征
            visual_features: [B, D] 视觉特征
            
        Returns:
            包含各种损失和指标的字典
        """
        batch_size = brain_features.size(0)
        
        # 确保特征已标准化
        brain_features = F.normalize(brain_features, dim=-1)
        visual_features = F.normalize(visual_features, dim=-1)
        
        # 1. 局部邻域一致性损失
        neighbor_loss, neighbor_metrics = self.compute_neighbor_consistency_loss(
            brain_features, visual_features
        )
        
        # 2. 距离序关系保持损失
        order_loss, order_metrics = self.compute_distance_order_loss(
            brain_features, visual_features
        )
        
        # 3. 几何同构性损失
        isomorphism_loss, iso_metrics = self.compute_geometric_isomorphism_loss(
            brain_features, visual_features
        )
        
        # 总损失
        total_loss = (
            self.lambda_neighbor * neighbor_loss +
            self.lambda_order * order_loss +
            self.lambda_isomorphism * isomorphism_loss
        )
        
        return {
            # 损失项
            "nsg_neighbor_loss": neighbor_loss,
            "nsg_order_loss": order_loss, 
            "nsg_isomorphism_loss": isomorphism_loss,
            "nsg_total_loss": total_loss,
            
            # 指标
            "nsg_neighbor_overlap": torch.tensor(neighbor_metrics["neighbor_overlap_ratio"], device=brain_features.device),
            "nsg_order_accuracy": torch.tensor(order_metrics["distance_order_accuracy"], device=brain_features.device),
            "nsg_rank_correlation": torch.tensor(iso_metrics["rank_correlation"], device=brain_features.device),
            "nsg_isomorphism_score": torch.tensor(iso_metrics["geometric_isomorphism_score"], device=brain_features.device),
        }
    
    def get_geometry_metrics(self) -> Dict[str, float]:
        """获取几何结构的评估指标"""
        return {
            "neighbor_consistency_history": self.neighbor_consistency_history.item(),
            "total_updates": self.update_count.item(),
        }


class AdaptiveNeuralSemanticGeometry(NeuralSemanticGeometry):
    """
    自适应神经语义几何模块
    根据训练进度动态调整k值和损失权重
    """
    
    def __init__(self, *args, **kwargs):
        # 提取自适应参数
        self.adaptive_k = kwargs.pop("adaptive_k", True)
        self.min_k = kwargs.pop("min_k", 5)
        self.max_k = kwargs.pop("max_k", 20)
        self.warmup_epochs = kwargs.pop("warmup_epochs", 10)
        
        super().__init__(*args, **kwargs)
        
        self.register_buffer("current_epoch", torch.tensor(0))
        
    def set_epoch(self, epoch: int):
        """设置当前epoch，用于自适应调整"""
        self.current_epoch = torch.tensor(epoch)
        
        if self.adaptive_k:
            # 随着训练进行，逐渐增加k值
            progress = min(epoch / self.warmup_epochs, 1.0)
            self.k_neighbors = int(self.min_k + (self.max_k - self.min_k) * progress)
    
    def forward(self, brain_features: torch.Tensor, visual_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        # 在训练早期降低几何约束的权重
        if self.current_epoch < self.warmup_epochs:
            warmup_factor = self.current_epoch / self.warmup_epochs
            original_weights = (self.lambda_neighbor, self.lambda_order, self.lambda_isomorphism)
            
            self.lambda_neighbor *= warmup_factor
            self.lambda_order *= warmup_factor  
            self.lambda_isomorphism *= warmup_factor
            
            result = super().forward(brain_features, visual_features)
            
            # 恢复原始权重
            self.lambda_neighbor, self.lambda_order, self.lambda_isomorphism = original_weights
            
            return result
        else:
            return super().forward(brain_features, visual_features)
