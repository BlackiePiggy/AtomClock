"""
training/anomaly_detector.py
异常检测器
"""

import torch
import numpy as np
from scipy import stats
from typing import Dict, List, Optional, Tuple
import pickle

class AnomalyDetector:
    """异常检测和评分"""
    
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = torch.device(config.training.device)
        
        # 阈值和统计参数
        self.threshold = None
        self.pot_model = None
        self.baseline_scores = []
        self.statistics = {}
    
    def compute_anomaly_score(self, batch) -> np.ndarray:
        """
        计算异常分数
        
        Args:
            batch: 输入批次
            
        Returns:
            异常分数数组
        """
        self.model.eval()
        
        with torch.no_grad():
            local = batch['local'].to(self.device)
            global_ctx = batch['global'].to(self.device)
            trend_features = batch['trend_features'].to(self.device)
            original = batch['original'].to(self.device)
            
            # 模型推理
            outputs = self.model(local, global_ctx, trend_features)
            
            # 计算重构误差
            target = original.mean(dim=1)
            recon = outputs['reconstruction']
            
            # 多种误差度量
            mae = torch.abs(recon - target).mean(dim=1)
            mse = ((recon - target) ** 2).mean(dim=1)
            
            # KL散度作为额外的异常指标
            kl = -0.5 * torch.sum(
                1 + outputs['logvar'] - outputs['mu'].pow(2) - outputs['logvar'].exp(),
                dim=1
            )
            
            # 综合异常分数
            anomaly_score = (
                0.5 * mae + 
                0.3 * torch.sqrt(mse) + 
                0.2 * torch.sigmoid(kl / 10)
            )
        
        return anomaly_score.cpu().numpy()
    
    def fit_threshold(self, normal_loader, method='percentile', percentile=99):
        """
        基于正常数据拟合异常阈值
        
        Args:
            normal_loader: 正常数据的DataLoader
            method: 阈值方法 ('percentile', 'pot', 'kde')
            percentile: 百分位数
        """
        print("计算异常阈值...")
        all_scores = []
        
        # 收集正常数据的异常分数
        for batch in normal_loader:
            scores = self.compute_anomaly_score(batch)
            all_scores.extend(scores)
        
        self.baseline_scores = np.array(all_scores)
        
        if method == 'percentile':
            self.threshold = np.percentile(self.baseline_scores, percentile)
            
        elif method == 'pot':
            # Peaks Over Threshold方法
            self.threshold = self._fit_pot_threshold(self.baseline_scores)
            
        elif method == 'kde':
            # 核密度估计方法
            self.threshold = self._fit_kde_threshold(self.baseline_scores, percentile)
        
        # 计算统计信息
        self.statistics = {
            'mean': np.mean(self.baseline_scores),
            'std': np.std(self.baseline_scores),
            'median': np.median(self.baseline_scores),
            'q1': np.percentile(self.baseline_scores, 25),
            'q3': np.percentile(self.baseline_scores, 75)
        }
        
        print(f"异常阈值设定为: {self.threshold:.4f}")
        print(f"基线统计: 均值={self.statistics['mean']:.4f}, "
              f"标准差={self.statistics['std']:.4f}")
        
        return self.threshold
    
    def _fit_pot_threshold(self, scores):
        """POT方法拟合阈值"""
        from scipy.stats import genpareto
        
        # 初始阈值（95百分位）
        initial_threshold = np.percentile(scores, 95)
        exceedances = scores[scores > initial_threshold] - initial_threshold
        
        # 拟合广义帕累托分布
        shape, loc, scale = genpareto.fit(exceedances)
        
        # 计算高分位数对应的阈值
        target_quantile = 0.99
        threshold = initial_threshold + genpareto.ppf(target_quantile, shape, loc, scale)
        
        self.pot_model = {
            'initial_threshold': initial_threshold,
            'shape': shape,
            'loc': loc,
            'scale': scale
        }
        
        return threshold
    
    def _fit_kde_threshold(self, scores, percentile):
        """KDE方法拟合阈值"""
        from scipy.stats import gaussian_kde
        
        kde = gaussian_kde(scores)
        
        # 通过积分找到对应百分位的阈值
        x_range = np.linspace(scores.min(), scores.max(), 1000)
        pdf = kde(x_range)
        cdf = np.cumsum(pdf) / np.sum(pdf)
        
        threshold_idx = np.argmax(cdf >= percentile / 100)
        threshold = x_range[threshold_idx]
        
        return threshold
    
    def detect(self, batch) -> Dict:
        """
        检测异常
        
        Args:
            batch: 输入批次
            
        Returns:
            包含检测结果的字典
        """
        scores = self.compute_anomaly_score(batch)
        
        # 判断异常
        is_anomaly = scores > self.threshold if self.threshold else np.zeros_like(scores, dtype=bool)
        
        # 计算健康度（0-100）
        health_scores = self._compute_health_score(scores)
        
        # 计算置信度
        confidence = self._compute_confidence(scores)
        
        return {
            'anomaly_scores': scores,
            'is_anomaly': is_anomaly,
            'health_scores': health_scores,
            'confidence': confidence
        }
    
    def _compute_health_score(self, scores):
        """计算健康度分数"""
        if not self.statistics:
            return np.ones_like(scores) * 100
        
        # 基于z-score的健康度
        z_scores = (scores - self.statistics['mean']) / (self.statistics['std'] + 1e-8)
        
        # 映射到0-100
        health = 100 * np.exp(-np.abs(z_scores) / 2)
        health = np.clip(health, 0, 100)
        
        return health
    
    def _compute_confidence(self, scores):
        """计算检测置信度"""
        if not self.threshold:
            return np.ones_like(scores) * 0.5
        
        # 距离阈值的相对距离作为置信度
        distance = np.abs(scores - self.threshold)
        confidence = 1 - np.exp(-distance / (self.statistics['std'] + 1e-8))
        
        return np.clip(confidence, 0, 1)
    
    def detect_sequence(self, loader) -> Tuple[List, List, List]:
        """
        检测整个序列
        
        Returns:
            异常分数列表、健康度列表、时间戳列表
        """
        all_scores = []
        all_health = []
        all_timestamps = []
        
        for batch in loader:
            results = self.detect(batch)
            all_scores.extend(results['anomaly_scores'])
            all_health.extend(results['health_scores'])
            all_timestamps.extend(batch['timestamp'].numpy())
        
        return all_scores, all_health, all_timestamps
    
    def save(self, path):
        """保存检测器状态"""
        state = {
            'threshold': self.threshold,
            'pot_model': self.pot_model,
            'baseline_scores': self.baseline_scores,
            'statistics': self.statistics,
            'config': self.config
        }
        
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        
        print(f"异常检测器已保存: {path}")
    
    def load(self, path):
        """加载检测器状态"""
        with open(path, 'rb') as f:
            state = pickle.load(f)
        
        self.threshold = state['threshold']
        self.pot_model = state['pot_model']
        self.baseline_scores = state['baseline_scores']
        self.statistics = state['statistics']
        
        print(f"异常检测器已加载: {path}")