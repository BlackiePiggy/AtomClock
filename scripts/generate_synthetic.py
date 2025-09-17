"""
scripts/generate_synthetic.py
生成合成数据用于测试
"""

import numpy as np
import pandas as pd
from typing import Tuple

def generate_synthetic_data(config, n_samples=10000, anomaly_ratio=0.05):
    """
    生成合成的原子钟数据
    
    Args:
        config: 配置对象
        n_samples: 样本数量
        anomaly_ratio: 异常比例
        
    Returns:
        train_data, val_data, test_data
    """
    np.random.seed(42)
    n_features = config.data.n_sensors
    
    # 生成时间序列
    t = np.linspace(0, 100, n_samples)
    data = np.zeros((n_samples, n_features))
    
    for i in range(n_features):
        # 基础信号成分
        # 1. 长期趋势
        trend = 0.001 * t + 0.05 * np.sin(0.005 * t)
        
        # 2. 季节性成分（日周期）
        seasonal = 0.3 * np.sin(2 * np.pi * t / 288 + i * np.pi / n_features)
        
        # 3. 高频成分
        high_freq = 0.1 * np.sin(10 * np.pi * t / 288)
        
        # 4. 噪声
        noise = 0.05 * np.random.randn(n_samples)
        
        # 组合信号
        data[:, i] = trend + seasonal + high_freq + noise + i * 0.5  # 偏移
        
        # 添加一些正常的波动
        if i % 3 == 0:
            # 偶尔的尖峰（正常）
            spike_indices = np.random.choice(n_samples, size=10, replace=False)
            data[spike_indices, i] += np.random.randn(10) * 0.2
    
    # 添加异常模式
    n_anomalies = int(n_samples * anomaly_ratio)
    anomaly_start = n_samples - n_anomalies
    
    # 异常类型1：指数衰减（模拟部件老化）
    for i in range(0, n_features, 2):
        decay = np.exp(-0.005 * np.arange(n_anomalies))
        data[anomaly_start:, i] *= (0.5 + 0.5 * decay)
    
    # 异常类型2：频率漂移（模拟振荡器问题）
    for i in range(1, n_features, 2):
        drift_freq = np.linspace(0, 0.5, n_anomalies)
        data[anomaly_start:, i] += 0.3 * np.sin(2 * np.pi * drift_freq * np.arange(n_anomalies))
    
    # 异常类型3：噪声增加（模拟信号质量下降）
    data[anomaly_start:, :] += np.random.randn(n_anomalies, n_features) * 0.15
    
    # 划分数据集
    # 使用正常数据训练和验证
    normal_data = data[:anomaly_start]
    train_end = int(len(normal_data) * 0.7)
    val_end = int(len(normal_data) * 0.85)
    
    train_data = normal_data[:train_end]
    val_data = normal_data[train_end:val_end]
    test_data = data[val_end:]  # 包含异常的数据
    
    print(f"合成数据生成完成:")
    print(f"  训练集: {len(train_data)} 样本 (全部正常)")
    print(f"  验证集: {len(val_data)} 样本 (全部正常)")
    print(f"  测试集: {len(test_data)} 样本 (包含{sum(range(len(test_data)) >= (anomaly_start - val_end))}个异常)")
    
    return train_data, val_data, test_data
