

# ===================== config/config.py =====================
"""
配置文件：定义所有配置参数
"""

from dataclasses import dataclass, field
from typing import List, Optional
import torch
import yaml
from pathlib import Path

@dataclass
class DataConfig:
    """数据相关配置"""
    data_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    metadata_dir: str = "data/metadata"
    
    # 采样参数
    sampling_rate: int = 1  # Hz
    resample_rate: Optional[str] = "5T"  # 5分钟重采样
    
    # 窗口参数
    window_size_local: int = 2048
    window_size_global: int = 288
    step_size: int = 512
    
    # 传感器信息
    n_sensors: int = 9
    sensor_names: List[str] = field(default_factory=lambda: [
        '氢钟A高压源电流',
        '氢钟A二次谐波幅度',
        '氢钟A变容二极管电压',
        '氢钟A晶振压控电压',
        '氢钟A锁定指示',
        '氢钟A电离泡光强',
        '氢钟A供电电压',
        '氢钟A-热敏',
        '氢钟A腔温'
    ])

@dataclass
class ModelConfig:
    """模型相关配置"""
    # TCN参数
    tcn_channels: List[int] = field(default_factory=lambda: [64, 128, 256])
    kernel_size: int = 3
    tcn_dropout: float = 0.1
    
    # Transformer参数
    n_heads: int = 4
    d_ff: int = 256
    transformer_dropout: float = 0.1
    
    # 模型结构
    hidden_dim: int = 128
    latent_dim: int = 64
    
    # 自监督参数
    mask_ratio: float = 0.3
    noise_level: float = 0.01

@dataclass
class TrainingConfig:
    """训练相关配置"""
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 100
    early_stopping_patience: int = 10
    
    # 优化器参数
    optimizer: str = "AdamW"
    scheduler: str = "CosineAnnealingLR"
    
    # 损失权重
    recon_weight: float = 1.0
    pred_weight: float = 0.3
    trend_weight: float = 0.2
    
    # 设备
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    num_workers: int = 4
    pin_memory: bool = True

@dataclass
class AnomalyConfig:
    """异常检测相关配置"""
    threshold_percentile: float = 99.0
    health_warning_level: float = 50.0
    health_critical_level: float = 30.0
    
    # POT参数
    pot_threshold_init: float = 0.95
    pot_n_bootstrap: int = 1000
    
    # 告警策略
    min_consecutive_anomalies: int = 3
    anomaly_window: int = 10

@dataclass
class Config:
    """总配置"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    
    # 项目路径
    project_dir: Path = Path(__file__).parent.parent
    checkpoint_dir: Path = None
    log_dir: Path = None
    output_dir: Path = None
    
    def __post_init__(self):
        if self.checkpoint_dir is None:
            self.checkpoint_dir = self.project_dir / "checkpoints"
        if self.log_dir is None:
            self.log_dir = self.project_dir / "logs"
        if self.output_dir is None:
            self.output_dir = self.project_dir / "outputs"
        
        # 创建必要的目录
        for dir_path in [self.checkpoint_dir, self.log_dir, self.output_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def save(self, path: str):
        """保存配置到YAML文件"""
        with open(path, 'w') as f:
            yaml.dump(self.__dict__, f)
    
    @classmethod
    def load(cls, path: str):
        """从YAML文件加载配置"""
        with open(path, 'r') as f:
            config_dict = yaml.load(f, Loader=yaml.FullLoader)
        return cls(**config_dict)
    
    def update(self, **kwargs):
        """更新配置参数"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                # 尝试更新子配置
                for sub_config in [self.data, self.model, self.training, self.anomaly]:
                    if hasattr(sub_config, key):
                        setattr(sub_config, key, value)
                        break

# 创建默认配置实例
default_config = Config()