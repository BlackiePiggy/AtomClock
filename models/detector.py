"""
models/detector.py
主异常检测模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

class AtomicClockAnomalyDetector(nn.Module):
    """原子钟异常检测主模型"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 局部特征编码器 (TCN)
        from .tcn import TCNEncoder
        self.local_encoder = TCNEncoder(
            input_size=config.data.n_sensors,
            num_channels=config.model.tcn_channels,
            kernel_size=config.model.kernel_size,
            dropout=config.model.tcn_dropout,
            output_size=config.model.hidden_dim
        )
        
        # 全局特征编码器 (Transformer)
        from .transformer import TransformerEncoder, FiLMLayer
        self.global_encoder = TransformerEncoder(
            d_model=config.data.n_sensors,
            n_heads=config.model.n_heads,
            d_ff=config.model.d_ff,
            n_layers=2,
            dropout=config.model.transformer_dropout
        )
        
        # 趋势特征编码器
        trend_feat_dim = config.data.n_sensors * 3  # slope, acceleration, rolling_std
        self.trend_encoder = nn.Sequential(
            nn.Linear(trend_feat_dim, 128),
            nn.ReLU(),
            nn.Dropout(config.model.tcn_dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        # 条件化层（用于跨卫星适应）
        self.film_layer = FiLMLayer(
            input_dim=config.model.hidden_dim,
            condition_dim=32  # 卫星嵌入维度
        )
        
        # 卫星嵌入
        self.satellite_embedding = nn.Embedding(50, 32)  # 假设最多50个卫星
        
        # 特征融合
        fusion_input_dim = config.model.hidden_dim + config.data.n_sensors + 32
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, config.model.hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(config.model.tcn_dropout),
            nn.Linear(config.model.hidden_dim * 2, config.model.hidden_dim)
        )
        
        # VAE组件
        self.fc_mu = nn.Linear(config.model.hidden_dim, config.model.latent_dim)
        self.fc_logvar = nn.Linear(config.model.hidden_dim, config.model.latent_dim)
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(config.model.latent_dim, config.model.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.model.hidden_dim, config.model.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.model.hidden_dim, config.data.n_sensors)
        )
        
        # 预测头
        self.predictor = nn.Sequential(
            nn.Linear(config.model.hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, config.data.n_sensors)
        )
        
    def encode(self, local, global_ctx, trend_features, satellite_id=None):
        """编码输入特征"""
        batch_size = local.size(0)
        
        # 1. 编码局部特征
        local_feat = self.local_encoder(local)  # [B, hidden_dim]
        
        # 2. 编码全局特征
        global_feat = self.global_encoder(global_ctx)  # [B, seq, n_sensors]
        global_feat = global_feat.mean(dim=1)  # [B, n_sensors]
        
        # 3. 编码趋势特征
        trend_feat = trend_features.reshape(batch_size, -1)
        if trend_feat.size(1) != self.trend_encoder[0].in_features:
            # 调整维度
            target_dim = self.trend_encoder[0].in_features
            if trend_feat.size(1) < target_dim:
                padding = torch.zeros(batch_size, target_dim - trend_feat.size(1), 
                                     device=trend_feat.device)
                trend_feat = torch.cat([trend_feat, padding], dim=1)
            else:
                trend_feat = trend_feat[:, :target_dim]
        
        trend_feat = self.trend_encoder(trend_feat)  # [B, 32]
        
        # 4. 条件化（如果提供了卫星ID）
        if satellite_id is not None:
            satellite_emb = self.satellite_embedding(satellite_id)
            local_feat = self.film_layer(local_feat, satellite_emb)
        
        # 5. 特征融合
        combined = torch.cat([local_feat, global_feat, trend_feat], dim=-1)
        fused = self.fusion(combined)  # [B, hidden_dim]
        
        return fused
    
    def reparameterize(self, mu, logvar):
        """VAE重参数化"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, local, global_ctx, trend_features, mask=None, satellite_id=None):
        """前向传播"""
        # 编码
        hidden = self.encode(local, global_ctx, trend_features, satellite_id)
        
        # VAE潜在空间
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        z = self.reparameterize(mu, logvar)
        
        # 解码
        reconstruction = self.decoder(z)
        
        # 预测
        prediction = self.predictor(hidden)
        
        return {
            'reconstruction': reconstruction,
            'prediction': prediction,
            'mu': mu,
            'logvar': logvar,
            'hidden': hidden
        }
    
    def loss_function(self, outputs, targets, mask=None):
        """计算损失函数"""
        # 重构损失
        recon_loss = F.huber_loss(
            outputs['reconstruction'], 
            targets['reconstruction'],
            delta=1.0
        )
        
        # KL散度损失
        kl_loss = -0.5 * torch.sum(
            1 + outputs['logvar'] - outputs['mu'].pow(2) - outputs['logvar'].exp()
        ) / outputs['mu'].size(0)
        
        # 预测损失
        if 'prediction' in targets:
            pred_loss = F.huber_loss(
                outputs['prediction'],
                targets['prediction'],
                delta=1.0
            )
        else:
            pred_loss = 0
        
        # 总损失
        total_loss = (
            self.config.training.recon_weight * recon_loss +
            0.001 * kl_loss +
            self.config.training.pred_weight * pred_loss
        )
        
        loss_dict = {
            'total': total_loss,
            'reconstruction': recon_loss.item() if torch.is_tensor(recon_loss) else recon_loss,
            'kl': kl_loss.item() if torch.is_tensor(kl_loss) else kl_loss,
            'prediction': pred_loss.item() if torch.is_tensor(pred_loss) else pred_loss
        }
        
        return total_loss, loss_dict

class EnsembleDetector(nn.Module):
    """集成多个检测器"""
    
    def __init__(self, models, weights=None):
        super().__init__()
        self.models = nn.ModuleList(models)
        
        if weights is None:
            weights = [1.0 / len(models)] * len(models)
        self.weights = weights
    
    def forward(self, *args, **kwargs):
        """集成预测"""
        outputs = []
        
        for model in self.models:
            with torch.no_grad():
                output = model(*args, **kwargs)
                outputs.append(output)
        
        # 加权平均
        ensemble_output = {}
        for key in outputs[0].keys():
            if torch.is_tensor(outputs[0][key]):
                weighted_sum = sum(
                    w * out[key] for w, out in zip(self.weights, outputs)
                )
                ensemble_output[key] = weighted_sum
        
        return ensemble_output