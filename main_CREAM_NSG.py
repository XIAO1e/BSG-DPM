"""
BSG-DPM: Brain Signal to Image Generation with Geometric Consistency
Complete implementation integrating Neural Semantic Geometry hypothesis
"""

import argparse, os, json, shutil, time
from omegaconf import OmegaConf
import pytorch_lightning as pl
from pytorch_lightning import seed_everything, Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.loggers import TensorBoardLogger
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import open_clip

# user lib
from base.utils import update_config, ClipLoss, instantiate_from_config, get_device
from base.learnable_foveation import LearnableFoveation, STNFoveation, GlimpsePolicy, DynamicTokenRouter
from base.data_eeg import load_eeg_data
from base.data_meg import load_meg_data
from base.geometric_consistency import IntraClassGeometricConsistency
from base.enhanced_geometric_consistency import EnhancedIntraClassGeometricConsistency
from base.neural_semantic_geometry import NeuralSemanticGeometry, AdaptiveNeuralSemanticGeometry

device = get_device('auto')


def load_model(config, train_loader, test_loader):
    model = {}
    for k, v in config['models'].items():
        model[k] = instantiate_from_config(v)
    pl_model = PLModel(model, config, train_loader, test_loader)
    return pl_model


class PLModel(pl.LightningModule):
    def __init__(self, model, config, train_loader, test_loader):
        super().__init__()
        self.config = config
        for key, value in model.items():
            setattr(self, f"{key}", value)
        self.criterion = ClipLoss()

        # Geometric consistency (original GEO module)
        gc_cfg = config.get('geometric_consistency', {})
        self.use_geo = bool(gc_cfg.get('enable', False))
        self.w_geo = float(config.get('train', {}).get('loss_weights', {}).get('w_geo', 0.0))
        self.geo = None
        if self.use_geo:
            base_kwargs = dict(
                feature_dim=int(config.get('z_dim', 1024)),
                num_classes=int(gc_cfg.get('num_classes', 2000)),
                momentum=float(gc_cfg.get('momentum', 0.9)),
                distance=str(gc_cfg.get('distance', 'l2')),
                lambda_align=float(gc_cfg.get('lambda_align', 1.0)),
                lambda_compact=float(gc_cfg.get('lambda_compact', 0.1)),
                normalize=True,
                device=self.device if hasattr(self, 'device') else None,
            )
            use_enhanced = bool(gc_cfg.get('adaptive_proto_update', False)
                                or gc_cfg.get('adversarial_proto', False)
                                or gc_cfg.get('hierarchical_proto', False)
                                or gc_cfg.get('proto_confidence', False))
            if use_enhanced:
                extra = {}
                for k in [
                    'confidence_weight', 'min_momentum', 'max_momentum',
                    'adv_proto_eps', 'adv_proto_weight',
                    'num_hierarchy', 'super_proto_weight',
                    'confidence_type', 'confidence_threshold', 'consistency_weight',
                ]:
                    v = gc_cfg.get(k, None)
                    if v is not None:
                        extra[k] = v
                self.geo = EnhancedIntraClassGeometricConsistency(**base_kwargs, **extra)
            else:
                self.geo = IntraClassGeometricConsistency(**base_kwargs)

        # Neural Semantic Geometry (newly added NSG module)
        nsg_cfg = config.get('neural_semantic_geometry', {})
        self.use_nsg = bool(nsg_cfg.get('enable', False))
        self.w_nsg = float(config.get('train', {}).get('loss_weights', {}).get('w_nsg', 0.1))
        self.nsg = None
        if self.use_nsg:
            nsg_kwargs = dict(
                k_neighbors=int(nsg_cfg.get('k_neighbors', 10)),
                lambda_neighbor=float(nsg_cfg.get('lambda_neighbor', 1.0)),
                lambda_order=float(nsg_cfg.get('lambda_order', 0.5)),
                lambda_isomorphism=float(nsg_cfg.get('lambda_isomorphism', 0.3)),
                distance_metric=str(nsg_cfg.get('distance_metric', 'cosine')),
                temperature=float(nsg_cfg.get('temperature', 0.1)),
                device=self.device if hasattr(self, 'device') else None,
            )
            
            # Whether to use adaptive version
            use_adaptive = bool(nsg_cfg.get('adaptive', False))
            if use_adaptive:
                adaptive_kwargs = dict(
                    adaptive_k=bool(nsg_cfg.get('adaptive_k', True)),
                    min_k=int(nsg_cfg.get('min_k', 5)),
                    max_k=int(nsg_cfg.get('max_k', 20)),
                    warmup_epochs=int(nsg_cfg.get('warmup_epochs', 10)),
                )
                self.nsg = AdaptiveNeuralSemanticGeometry(**nsg_kwargs, **adaptive_kwargs)
            else:
                self.nsg = NeuralSemanticGeometry(**nsg_kwargs)

        # metrics accumulators
        self.all_predicted_classes = []
        self.all_true_labels = []
        self.mAP_total = 0.0
        self.match_similarities = []

        self.save_hyperparameters(ignore=["model", "train_loader", "test_loader"])

        # Learnable foveation (optional)
        fov_cfg = config.get('learnable_foveation', {})
        self.use_fov = bool(fov_cfg.get('enable', False))
        self.w_fov_reg = float(config.get('train', {}).get('loss_weights', {}).get('w_fov_reg', 0.0))
        self.foveation = None
        self.dynamic_token = None
        self.clip_model = None
        self.clip_pre_norm = transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
        self.clip_size = tuple(fov_cfg.get('image_size', (224, 224)))
        if self.use_fov:
            fov_type = str(fov_cfg.get('type', 'maskblend')).lower()
            if fov_type == 'maskblend':
                self.foveation = LearnableFoveation(
                    image_size=self.clip_size,
                    num_kernels=int(fov_cfg.get('num_kernels', 4)),
                    sigmas=fov_cfg.get('sigmas', None),
                    budget_ratio=float(fov_cfg.get('budget_ratio', 0.3)),
                    lambda_budget=float(fov_cfg.get('lambda_budget', 1e-2)),
                    lambda_tv=float(fov_cfg.get('lambda_tv', 1e-3)),
                )
            elif fov_type == 'stn':
                self.foveation = STNFoveation(
                    image_size=self.clip_size,
                    background_sigmas=fov_cfg.get('background_sigmas', (2.0, 4.0)),
                    lambda_tv=float(fov_cfg.get('lambda_tv', 1e-3)),
                )
            elif fov_type == 'glimpse':
                self.foveation = GlimpsePolicy(
                    image_size=self.clip_size,
                    num_glimpses=int(fov_cfg.get('num_glimpses', 3)),
                    sigma=float(fov_cfg.get('sigma', 0.15)),
                )
            else:
                raise ValueError(f"Unknown foveation type: {fov_type}")

            # Dynamic token aggregation (optional)
            dyn_cfg = fov_cfg.get('dynamic_token', {})
            if bool(dyn_cfg.get('enable', False)):
                token_dim = int(config.get('z_dim', 1024))
                self.dynamic_token = DynamicTokenRouter(
                    token_dim=token_dim,
                    hidden_dim=int(dyn_cfg.get('hidden_dim', 512)),
                    max_tokens=int(dyn_cfg.get('max_tokens', 64)),
                    lambda_entropy=float(dyn_cfg.get('lambda_entropy', 1e-3)),
                )

    def setup(self, stage):
        pass

        # Lazy load CLIP image encoder for online path
        if self.use_fov and (self.clip_model is None):
            try:
                vision_bb = self.config.get('data', {}).get('model_type', 'RN50')
                device = self.device if hasattr(self, 'device') else 'cuda'
                self.clip_model, self._clip_preprocess, _ = open_clip.create_model_and_transforms(vision_bb, device=device)
                for p in self.clip_model.parameters():
                    p.requires_grad = False
                self.clip_model.eval()
                # Only use resize + toTensor, normalization is handled by self.clip_pre_norm
                self.to_tensor = transforms.Compose([
                    transforms.Resize(self.clip_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                    transforms.ToTensor(),
                ])
            except Exception as e:
                print(f"[warn] CLIP init failed for foveation: {e}")

    def on_train_epoch_start(self):
        """Update NSG module's epoch information at the start of each epoch"""
        if self.use_nsg and hasattr(self.nsg, 'set_epoch'):
            self.nsg.set_epoch(self.current_epoch)

    def forward(self, batch):
        eeg = batch['eeg']
        # Image path -> online features (if learnable foveation is enabled)
        if self.use_fov and (self.clip_model is not None) and ('img_path' in batch):
            img_z = self._compute_img_features_online(batch)
        else:
            img_z = batch['img_features']

        # Optional: dynamic token aggregation, fused with global image features
        dyn_reg = torch.tensor(0.0, device=eeg.device)
        if (self.dynamic_token is not None) and ('img_local_tokens' in batch):
            tokens = batch['img_local_tokens']
            if isinstance(tokens, list):
                try:
                    tokens = torch.stack(tokens, dim=0)
                except Exception:
                    # Fallback: ignore dynamic tokens
                    tokens = None
            if isinstance(tokens, torch.Tensor) and tokens.dim() == 3:
                tokens = tokens.to(eeg.device)  # [B, K, D]
                agg = self.dynamic_token(tokens)  # [B, D]
                dyn_reg = getattr(agg, 'regularization', torch.tensor(0.0, device=eeg.device))
                # Fuse with global features (simple average fusion)
                if isinstance(img_z, torch.Tensor) and img_z.dim() == 2:
                    if img_z.size(0) == agg.size(0) and img_z.size(1) == agg.size(1):
                        img_z = 0.5 * (img_z + agg)

        eeg_z = self.brain(eeg)
        img_z = F.normalize(img_z, dim=-1)
        logit_scale = self.brain.softplus(self.brain.logit_scale)
        eeg_loss, img_loss, logits_per_image = self.criterion(eeg_z, img_z, logit_scale)
        sup_loss = 0.5 * (eeg_loss.mean() + img_loss.mean())
        # Save dynamic regularization for aggregation in training_step
        self._last_dyn_reg = dyn_reg
        return eeg_z, img_z, logits_per_image, sup_loss

    def _compute_img_features_online(self, batch):
        paths = batch['img_path']
        if isinstance(paths, (list, tuple)):
            paths = list(paths)
        # dataset 中图片根路径约定：data_dir/../Image_set_Resize/{img}
        data_dir = self.config.get('data', {}).get('data_dir', '')
        base_img_root = os.path.join(data_dir, '../Image_set_Resize')
        imgs = []
        for p in paths:
            full_p = os.path.join(base_img_root, p)
            img = Image.open(full_p).convert('RGB')
            x = self.to_tensor(img)  # [3,H,W] in [0,1]
            imgs.append(x)
        x = torch.stack(imgs, dim=0).to(self.device)

        # 可学习注视
        y, _ = self.foveation(x)
        # 追加正则项记录（在 training_step 中累加）
        self._last_fov_reg = getattr(y, 'regularization', torch.tensor(0.0, device=self.device))

        x_norm = self.clip_pre_norm(y)
        feats = self.clip_model.encode_image(x_norm)
        feats = F.normalize(feats, dim=-1)
        return feats

    def training_step(self, batch, batch_idx):
        idx = batch['idx']
        bsz = idx.shape[0]
        eeg_z, img_z, logits, sup_loss = self(batch)

        # CREAM modules (如果启用)
        cm_loss = torch.tensor(0.0, device=self.device)
        labels = torch.ones(bsz, dtype=torch.long, device=self.device)  # 默认所有样本为 medium
        if self.use_cream and self.cdp is not None and self.cm is not None:
            # diag similarity from logits (after scale)
            diag_sim = torch.diagonal(logits)
            labels, weights = self.cdp.partition(diag_sim.detach(), idx)

            # 一致性挖掘：针对非easy样本
            cm_mask = labels != 0
            cm_out = self.cm(F.normalize(eeg_z, dim=-1), F.normalize(img_z, dim=-1), cm_mask)
            cm_loss = cm_out["cm_loss"]

        # 原有的几何一致性损失
        geo_loss = torch.tensor(0.0, device=self.device)
        if self.use_geo and self.geo is not None:
            try:
                labels_for_geo = batch.get('label', torch.arange(bsz, device=self.device))
                geo_out = self.geo(F.normalize(eeg_z, dim=-1), F.normalize(img_z, dim=-1), labels_for_geo)
                geo_loss = geo_out['geo_total_loss']
            except Exception as e:
                print(f"[warn] geo computation failed: {e}")
                geo_loss = torch.tensor(0.0, device=self.device)

        # 新增的神经语义几何损失
        nsg_loss = torch.tensor(0.0, device=self.device)
        nsg_metrics = {}
        if self.use_nsg and self.nsg is not None:
            try:
                nsg_out = self.nsg(F.normalize(eeg_z, dim=-1), F.normalize(img_z, dim=-1))
                nsg_loss = nsg_out['nsg_total_loss']
                
                # 记录NSG指标
                for key, value in nsg_out.items():
                    if key.startswith('nsg_') and key != 'nsg_total_loss':
                        nsg_metrics[key] = value
                        
            except Exception as e:
                print(f"[warn] NSG computation failed: {e}")
                nsg_loss = torch.tensor(0.0, device=self.device)

        # 总损失
        fov_reg = torch.tensor(0.0, device=self.device)
        if self.use_fov and hasattr(self, '_last_fov_reg'):
            fov_reg = self._last_fov_reg
        dyn_reg = torch.tensor(0.0, device=self.device)
        if hasattr(self, '_last_dyn_reg'):
            dyn_reg = self._last_dyn_reg
        total = sup_loss + cm_loss + self.w_geo * geo_loss + self.w_nsg * nsg_loss + self.w_fov_reg * (fov_reg + dyn_reg)

        # 记录损失
        self.log('train_loss', total, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log('sup_loss', sup_loss, on_step=True, on_epoch=True, logger=True)
        self.log('cm_loss', cm_loss, on_step=True, on_epoch=True, logger=True)
        self.log('geo_loss', geo_loss, on_step=True, on_epoch=True, logger=True)
        self.log('nsg_loss', nsg_loss, on_step=True, on_epoch=True, logger=True)
        if self.use_fov:
            self.log('fov_reg', fov_reg, on_step=True, on_epoch=True, logger=True)
            if hasattr(self, '_last_dyn_reg'):
                self.log('dyn_reg', dyn_reg, on_step=True, on_epoch=True, logger=True)

        # 记录NSG指标
        for key, value in nsg_metrics.items():
            self.log(key, value, on_step=True, on_epoch=True, logger=True)

        # 记录质量分布（仅当启用 CREAM 时）
        if self.use_cream:
            easy_ratio = (labels == 0).float().mean()
            medium_ratio = (labels == 1).float().mean()
            hard_ratio = (labels == 2).float().mean()
            self.log('easy_ratio', easy_ratio, on_step=True, on_epoch=True, logger=True)
            self.log('medium_ratio', medium_ratio, on_step=True, on_epoch=True, logger=True)
            self.log('hard_ratio', hard_ratio, on_step=True, on_epoch=True, logger=True)

        return total

    def validation_step(self, batch, batch_idx):
        return self._shared_eval_step(batch, batch_idx, 'val')

    def test_step(self, batch, batch_idx):
        return self._shared_eval_step(batch, batch_idx, 'test')

    def _shared_eval_step(self, batch, batch_idx, prefix):
        eeg_z, img_z, logits, loss = self(batch)
        batch_size = eeg_z.shape[0]

        # 计算top-k准确率
        similarities = F.cosine_similarity(eeg_z.unsqueeze(1), img_z.unsqueeze(0), dim=2)
        predicted_classes = torch.argmax(similarities, dim=1)
        true_labels = torch.arange(batch_size, device=self.device)

        top1_acc = (predicted_classes == true_labels).float().mean()
        
        # Top-5准确率
        _, top5_pred = torch.topk(similarities, 5, dim=1)
        top5_acc = (top5_pred == true_labels.unsqueeze(1)).any(dim=1).float().mean()

        # 计算mAP
        sorted_similarities, sorted_indices = torch.sort(similarities, dim=1, descending=True)
        ranks = (sorted_indices == true_labels.unsqueeze(1)).nonzero(as_tuple=True)[1] + 1
        ap_scores = 1.0 / ranks.float()
        mAP = ap_scores.mean()

        # 对角相似度（匹配相似度）
        diag_similarities = torch.diagonal(similarities)
        match_similarity = diag_similarities.mean()

        # 记录指标
        self.log(f'{prefix}_loss', loss, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}_top1_accuracy', top1_acc, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}_top5_accuracy', top5_acc, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}_mAP', mAP, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=batch_size)
        self.log(f'{prefix}_match_similarity', match_similarity, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=batch_size)

        # 如果启用NSG，也计算验证时的几何指标
        if self.use_nsg and self.nsg is not None and prefix == 'test':
            try:
                nsg_out = self.nsg(F.normalize(eeg_z, dim=-1), F.normalize(img_z, dim=-1))
                for key, value in nsg_out.items():
                    if key.startswith('nsg_') and 'loss' not in key:
                        self.log(f'{prefix}_{key}', value, on_step=False, on_epoch=True, logger=True, sync_dist=True, batch_size=batch_size)
            except Exception as e:
                print(f"[warn] NSG validation computation failed: {e}")

        return {
            f'{prefix}_loss': loss,
            f'{prefix}_top1_accuracy': top1_acc,
            f'{prefix}_top5_accuracy': top5_acc,
            f'{prefix}_mAP': mAP,
            f'{prefix}_match_similarity': match_similarity
        }

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=float(self.config.get('train', {}).get('learning_rate', 1e-4)),
            weight_decay=float(self.config.get('train', {}).get('weight_decay', 1e-4))
        )
        
        scheduler_config = self.config.get('train', {}).get('scheduler', {})
        if scheduler_config.get('enable', False):
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=int(scheduler_config.get('T_max', 50)),
                eta_min=float(scheduler_config.get('eta_min', 1e-6))
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val_loss",
                },
            }
        return optimizer

    def on_test_epoch_end(self):
        """测试结束时保存详细结果"""
        try:
            results = {}
            
            # 基础指标（更稳健地从 callback_metrics 或 logged_metrics 读取）
            metric_keys = ['test_loss', 'test_top1_accuracy', 'test_top5_accuracy', 'test_mAP', 'test_match_similarity']
            for key in metric_keys:
                val = None
                try:
                    cm = getattr(self.trainer, 'callback_metrics', {})
                    if isinstance(cm, dict) and key in cm:
                        val = cm[key]
                except Exception:
                    pass
                if val is None:
                    try:
                        lm = getattr(self.trainer, 'logged_metrics', {})
                        if isinstance(lm, dict) and key in lm:
                            val = lm[key]
                    except Exception:
                        pass
                if val is not None:
                    try:
                        results[key.replace('test_', '')] = float(val.detach().cpu())
                    except Exception:
                        try:
                            results[key.replace('test_', '')] = float(val)
                        except Exception:
                            pass
            
            # NSG指标
            if self.use_nsg:
                nsg_metrics = {}
                for key, value in self.trainer.callback_metrics.items():
                    if key.startswith('test_nsg_'):
                        metric_name = key.replace('test_nsg_', '')
                        nsg_metrics[metric_name] = float(value)
                
                if nsg_metrics:
                    results['nsg_metrics'] = nsg_metrics
                
                # 获取NSG模块的历史统计
                if hasattr(self.nsg, 'get_geometry_metrics'):
                    geometry_metrics = self.nsg.get_geometry_metrics()
                    results['geometry_history'] = geometry_metrics
            
            # 训练/测试时间
            if hasattr(self, '_train_start_time') and hasattr(self, '_train_end_time'):
                results['train_time_seconds'] = float(self._train_end_time - self._train_start_time)
            elif hasattr(self, '_train_start_time'):
                results['train_time_seconds'] = float(time.time() - self._train_start_time)

            if hasattr(self, '_test_start_time'):
                results['test_time_seconds'] = float(time.time() - self._test_start_time)
            
            # 保存到JSON文件
            output_dir = self.config.get('output_dir', 'exp_nsg/v1')
            os.makedirs(output_dir, exist_ok=True)
            
            results_file = os.path.join(output_dir, 'test_results.json')
            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
                
            print(f"Results saved to {results_file}")
            
        except Exception as e:
            print(f"Error saving test results: {e}")

    def on_train_start(self):
        super().on_train_start()
        self._train_start_time = time.time()
        try:
            td = getattr(self.trainer, 'train_dataloader', None)
            if td is not None and hasattr(td, 'dataset'):
                n = len(td.dataset)
                if self.use_cream and self.cdp is not None:
                    self.cdp.init_memory(n, self.device)
        except Exception as e:
            print(f"[warn] cdp init failed on_train_start: {e}")

    def on_train_end(self):
        try:
            self._train_end_time = time.time()
        except Exception:
            pass

    def on_test_start(self):
        try:
            self._test_start_time = time.time()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory')
    parser.add_argument('--gpus', type=str, default='0', help='GPU IDs to use')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='Hold-out ratio from training set when no explicit val set is provided')
    
    opt = parser.parse_args()
    
    # 设置随机种子
    seed_everything(opt.seed)
    
    # 加载配置
    config = OmegaConf.load(opt.config)
    if opt.output_dir:
        config['output_dir'] = opt.output_dir
    
    # 数据加载
    if config.get('dataset', 'eeg') == 'eeg':
        train_loader, val_loader, test_loader = load_eeg_data(config)
    else:
        train_loader, val_loader, test_loader = load_meg_data(config)
    
    # 兜底：若 val_loader 等于 test_loader（未显式提供验证集），
    # 则从训练集按 --val_ratio 切分独立验证集，仅用于 early stopping/模型选择
    try:
        from torch.utils.data import DataLoader as _DL, random_split as _random_split
        import torch as _torch
        if id(val_loader) == id(test_loader):
            full_train_dataset = train_loader.dataset
            g = _torch.Generator().manual_seed(int(config.get('seed', opt.seed)))
            val_ratio = float(opt.val_ratio)
            val_len = max(1, int(len(full_train_dataset) * val_ratio))
            train_len = len(full_train_dataset) - val_len
            train_subset, val_subset = _random_split(full_train_dataset, [train_len, val_len], generator=g)

            class _IndexedSubset(_torch.utils.data.Dataset):
                def __init__(self, dataset, indices):
                    self.dataset = dataset
                    self.indices = list(indices)
                def __len__(self):
                    return len(self.indices)
                def __getitem__(self, i):
                    sample = self.dataset[self.indices[i]]
                    # 无论底层样本是否已有 idx，都覆盖为子集内的连续索引，
                    # 以保证与 cdp.init_memory(num_samples=len(train_dataset)) 对齐
                    if isinstance(sample, dict):
                        sample['idx'] = i
                    return sample

            train_dataset = _IndexedSubset(full_train_dataset, train_subset.indices)
            val_dataset = _IndexedSubset(full_train_dataset, val_subset.indices)

            bs_train = int(config.get('data', {}).get('train_batch_size', 64))
            bs_val = int(config.get('data', {}).get('val_batch_size', 64))
            bs_test = int(config.get('data', {}).get('test_batch_size', 64))

            train_loader = _DL(
                train_dataset,
                batch_size=bs_train,
                shuffle=True,
                drop_last=False,
                num_workers=8,
                pin_memory=True,
                persistent_workers=True,
                prefetch_factor=2,
            )
            val_loader = _DL(
                val_dataset,
                batch_size=bs_val,
                shuffle=False,
                drop_last=False,
                num_workers=8,
                pin_memory=True,
                persistent_workers=True,
                prefetch_factor=2,
            )
            # 保持测试集不变，仅统一 DataLoader 参数
            test_loader = _DL(
                test_loader.dataset,
                batch_size=bs_test,
                shuffle=False,
                drop_last=False,
                num_workers=8,
                pin_memory=True,
                persistent_workers=True,
                prefetch_factor=2,
            )
    except Exception as _e:
        print(f"[warn] val fallback split failed: {_e}")
    
    # 模型加载
    model = load_model(config, train_loader, test_loader)
    
    # 初始化模型参数：运行一次虚拟前向传播
    # 这对于使用延迟初始化的 backbone (如 BaseModel) 至关重要
    print("Initializing model parameters with a dummy forward pass...")
    with torch.no_grad():
        try:
            sample_batch = next(iter(train_loader))
            mini_batch = {
                'eeg': sample_batch['eeg'][:2],  # 保持在 CPU，模型此时还未移到 GPU
                'img_features': sample_batch['img_features'][:2] if 'img_features' in sample_batch else None
            }
            # 运行前向传播来初始化所有延迟加载的层
            _ = model(mini_batch)
            print("✅ Model parameters initialized successfully.")
        except Exception as e:
            print(f"⚠️  Model initialization failed (continuing anyway): {e}")
    
    # 训练器配置
    trainer_kwargs = {
        'max_epochs': int(config.get('train', {}).get('epochs', 50)),
        'accelerator': 'gpu',
        'devices': [int(x) for x in opt.gpus.split(',')],
        'precision': config.get('train', {}).get('precision', 32),
        'gradient_clip_val': float(config.get('train', {}).get('gradient_clip_val', 1.0)),
        'accumulate_grad_batches': int(config.get('train', {}).get('accumulate_grad_batches', 1)),
    }
    
    # 回调函数
    callbacks = []
    
    # 模型检查点
    checkpoint_callback = ModelCheckpoint(
        monitor='val_top1_accuracy',
        mode='max',
        save_top_k=1,
        save_last=True,
        dirpath=config.get('output_dir', 'exp_nsg/v1'),
        filename='best_model'
    )
    callbacks.append(checkpoint_callback)
    
    # 早停
    early_stop_callback = EarlyStopping(
        monitor='val_top1_accuracy',
        mode='max',
        patience=int(config.get('train', {}).get('early_stopping_patience', 10)),
        verbose=True
    )
    callbacks.append(early_stop_callback)
    
    trainer_kwargs['callbacks'] = callbacks
    
    # 日志
    # 日志目录：优先 save_log_dir，其次 output_dir/tensorboard_logs
    log_root = config.get('save_log_dir', None)
    if log_root is None:
        log_root = os.path.join(config.get('output_dir', 'exp_nsg/v1'), 'tensorboard_logs')
    logger = TensorBoardLogger(
        save_dir=log_root,
        name='',
        version=None
    )
    trainer_kwargs['logger'] = logger
    
    # 创建训练器
    trainer = Trainer(**trainer_kwargs)
    
    # 训练
    trainer.fit(model, train_loader, val_loader)
    
    # 测试
    trainer.test(model, test_loader, ckpt_path='best')
    
    print("Training and testing completed!")


if __name__ == '__main__':
    main()
