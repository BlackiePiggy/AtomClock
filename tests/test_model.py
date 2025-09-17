"""
tests/test_model.py
单元测试
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
import numpy as np
from pathlib import Path

# 导入要测试的模块
from config.config import Config
from models.detector import AtomicClockAnomalyDetector
from utils.data_preprocessing import DataPreprocessor
from utils.dataset import AtomicClockDataset
from training.trainer import Trainer
from training.anomaly_detector import AnomalyDetector

class TestConfig:
    """测试配置"""
    
    def test_config_creation(self):
        """测试配置创建"""
        config = Config()
        assert config.data.n_sensors == 9
        assert config.model.mask_ratio == 0.3
        assert config.training.batch_size == 32
    
    def test_config_update(self):
        """测试配置更新"""
        config = Config()
        config.update(batch_size=64, learning_rate=0.001)
        assert config.training.batch_size == 64
        assert config.training.learning_rate == 0.001

class TestDataPreprocessing:
    """测试数据预处理"""
    
    @pytest.fixture
    def sample_data(self):
        """生成样本数据"""
        np.random.seed(42)
        return np.random.randn(1000, 9)
    
    @pytest.fixture
    def preprocessor(self):
        """创建预处理器"""
        config = Config()
        return DataPreprocessor(config)
    
    def test_stl_decompose(self, preprocessor, sample_data):
        """测试STL分解"""
        trend, seasonal, residual = preprocessor.stl_decompose(sample_data)
        
        assert trend.shape == sample_data.shape
        assert seasonal.shape == sample_data.shape
        assert residual.shape == sample_data.shape
        
        # 验证分解的准确性（趋势+季节+残差应该等于原始数据）
        reconstructed = trend + seasonal + residual
        np.testing.assert_allclose(reconstructed, sample_data, rtol=1e-5)
    
    def test_trend_features(self, preprocessor, sample_data):
        """测试趋势特征提取"""
        trend = sample_data  # 简化测试
        features = preprocessor.extract_trend_features(trend)
        
        assert 'slope' in features
        assert 'acceleration' in features
        assert 'curvature' in features
        assert features['slope'].shape == trend.shape
    
    def test_normalization(self, preprocessor, sample_data):
        """测试数据标准化"""
        normalized = preprocessor.normalize_data(sample_data, method='robust', fit=True)
        
        assert normalized.shape == sample_data.shape
        assert np.abs(np.median(normalized)).max() < 1.0
    
    def test_window_creation(self, preprocessor):
        """测试窗口创建"""
        config = Config()
        config.data.window_size_local = 100
        config.data.step_size = 50
        preprocessor.config = config
        
        data = {
            'detrended': np.random.randn(500, 9),
            'trend': np.random.randn(500, 9),
            'original': np.random.randn(500, 9),
            'trend_features': {
                'slope': np.random.randn(500, 9),
                'acceleration': np.random.randn(500, 9),
                'rolling_std': np.random.randn(500, 9)
            }
        }
        
        windows = preprocessor.create_multiscale_windows(data)
        
        assert len(windows) > 0
        assert 'local' in windows[0]
        assert 'global' in windows[0]

class TestModel:
    """测试模型"""
    
    @pytest.fixture
    def config(self):
        """测试配置"""
        config = Config()
        config.data.n_sensors = 9
        config.model.tcn_channels = [32, 64]
        config.model.hidden_dim = 64
        config.model.latent_dim = 32
        return config
    
    @pytest.fixture
    def model(self, config):
        """创建模型"""
        return AtomicClockAnomalyDetector(config)
    
    def test_model_creation(self, model, config):
        """测试模型创建"""
        assert model is not None
        assert hasattr(model, 'local_encoder')
        assert hasattr(model, 'global_encoder')
        assert hasattr(model, 'decoder')
    
    def test_forward_pass(self, model, config):
        """测试前向传播"""
        batch_size = 4
        
        # 创建假数据
        local = torch.randn(batch_size, config.data.window_size_local, config.data.n_sensors)
        global_ctx = torch.randn(batch_size, config.data.window_size_global, config.data.n_sensors)
        trend_features = torch.randn(batch_size, 20, config.data.n_sensors * 3)
        
        # 前向传播
        outputs = model(local, global_ctx, trend_features)
        
        assert 'reconstruction' in outputs
        assert 'prediction' in outputs
        assert 'mu' in outputs
        assert 'logvar' in outputs
        
        assert outputs['reconstruction'].shape == (batch_size, config.data.n_sensors)
        assert outputs['prediction'].shape == (batch_size, config.data.n_sensors)
    
    def test_loss_function(self, model, config):
        """测试损失函数"""
        batch_size = 4
        
        outputs = {
            'reconstruction': torch.randn(batch_size, config.data.n_sensors),
            'prediction': torch.randn(batch_size, config.data.n_sensors),
            'mu': torch.randn(batch_size, config.model.latent_dim),
            'logvar': torch.randn(batch_size, config.model.latent_dim)
        }
        
        targets = {
            'reconstruction': torch.randn(batch_size, config.data.n_sensors),
            'prediction': torch.randn(batch_size, config.data.n_sensors)
        }
        
        loss, loss_dict = model.loss_function(outputs, targets)
        
        assert torch.is_tensor(loss)
        assert loss.item() > 0
        assert 'total' in loss_dict
        assert 'reconstruction' in loss_dict
        assert 'kl' in loss_dict

class TestDataset:
    """测试数据集"""
    
    @pytest.fixture
    def windows(self):
        """创建测试窗口"""
        windows = []
        for i in range(10):
            window = {
                'local': np.random.randn(100, 9),
                'global': np.random.randn(50, 9),
                'trend_features': {
                    'slope': np.random.randn(20, 9),
                    'acceleration': np.random.randn(20, 9),
                    'rolling_std': np.random.randn(20, 9)
                },
                'original': np.random.randn(100, 9),
                'timestamp': i * 100
            }
            windows.append(window)
        return windows
    
    def test_dataset_creation(self, windows):
        """测试数据集创建"""
        config = Config()
        dataset = AtomicClockDataset(windows, config, is_training=True)
        
        assert len(dataset) == len(windows)
        
        # 测试获取项
        item = dataset[0]
        assert 'local' in item
        assert 'global' in item
        assert 'trend_features' in item
        assert 'mask' in item
    
    def test_mask_creation(self, windows):
        """测试掩码创建"""
        config = Config()
        config.model.mask_ratio = 0.3
        dataset = AtomicClockDataset(windows, config, is_training=True)
        
        item = dataset[0]
        mask = item['mask']
        
        # 验证掩码比例
        mask_ratio = (mask == 0).float().mean()
        assert 0.2 < mask_ratio < 0.4  # 允许一些随机性

class TestAnomalyDetection:
    """测试异常检测"""
    
    @pytest.fixture
    def detector(self):
        """创建检测器"""
        config = Config()
        model = AtomicClockAnomalyDetector(config)
        return AnomalyDetector(model, config)
    
    def test_anomaly_scoring(self, detector):
        """测试异常评分"""
        batch = {
            'local': torch.randn(4, 100, 9),
            'global': torch.randn(4, 50, 9),
            'trend_features': torch.randn(4, 20, 27),
            'original': torch.randn(4, 100, 9)
        }
        
        scores = detector.compute_anomaly_score(batch)
        
        assert isinstance(scores, np.ndarray)
        assert len(scores) == 4
        assert all(s >= 0 for s in scores)
    
    def test_threshold_fitting(self, detector):
        """测试阈值拟合"""
        # 创建假的正常数据加载器
        from torch.utils.data import DataLoader, TensorDataset
        
        normal_data = []
        for _ in range(10):
            batch = {
                'local': torch.randn(1, 100, 9),
                'global': torch.randn(1, 50, 9),
                'trend_features': torch.randn(1, 20, 27),
                'original': torch.randn(1, 100, 9)
            }
            normal_data.append(batch)
        
        class FakeLoader:
            def __iter__(self):
                return iter(normal_data)
        
        normal_loader = FakeLoader()
        
        threshold = detector.fit_threshold(normal_loader, percentile=95)
        
        assert threshold is not None
        assert threshold > 0
        assert detector.threshold == threshold

class TestMetrics:
    """测试指标计算"""
    
    def test_classification_metrics(self):
        """测试分类指标"""
        from utils.metrics import MetricsCalculator
        
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0, 0, 1])
        y_score = np.array([0.1, 0.6, 0.8, 0.9, 0.2, 0.3, 0.1, 0.7])
        
        calculator = MetricsCalculator()
        metrics = calculator.calculate_classification_metrics(y_true, y_pred, y_score)
        
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'roc_auc' in metrics
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
    
    def test_regression_metrics(self):
        """测试回归指标"""
        from utils.metrics import MetricsCalculator
        
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.2, 2.8, 4.1, 4.9])
        
        calculator = MetricsCalculator()
        metrics = calculator.calculate_regression_metrics(y_true, y_pred)
        
        assert 'mae' in metrics
        assert 'mse' in metrics
        assert 'rmse' in metrics
        assert 'r2' in metrics
        assert metrics['mae'] >= 0
        assert metrics['mse'] >= 0

def test_integration():
    """集成测试"""
    # 创建小型配置
    config = Config()
    config.data.window_size_local = 50
    config.data.window_size_global = 20
    config.model.tcn_channels = [16, 32]
    config.model.hidden_dim = 32
    config.model.latent_dim = 16
    config.training.epochs = 2
    config.training.batch_size = 2
    
    # 生成合成数据
    np.random.seed(42)
    data = np.random.randn(200, 9)
    
    # 预处理
    preprocessor = DataPreprocessor(config)
    processed = preprocessor.preprocess_pipeline(data, is_training=True)
    windows = preprocessor.create_multiscale_windows(processed)
    
    # 创建数据集
    dataset = AtomicClockDataset(windows[:10], config, is_training=True)
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=2)
    
    # 创建模型
    model = AtomicClockAnomalyDetector(config)
    
    # 训练一个批次
    batch = next(iter(loader))
    outputs = model(
        batch['local'],
        batch['global'],
        batch['trend_features']
    )
    
    targets = {
        'reconstruction': batch['original'].mean(dim=1),
        'prediction': batch['original'].mean(dim=1)
    }
    
    loss, loss_dict = model.loss_function(outputs, targets)
    
    assert loss.item() > 0
    print("集成测试通过!")

if __name__ == "__main__":
    # 运行测试
    pytest.main([__file__, '-v'])

