"""
utils/dataset.py
PyTorch数据集类
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Optional

class AtomicClockDataset(Dataset):
    """原子钟时序数据集"""
    
    def __init__(self, windows: List[Dict], config, is_training: bool = True):
        """
        Args:
            windows: 预处理后的窗口列表
            config: 配置对象
            is_training: 是否为训练模式
        """
        self.windows = windows
        self.config = config
        self.is_training = is_training
        
        # 过滤无效窗口
        self.valid_windows = self._filter_valid_windows()
        
    def _filter_valid_windows(self) -> List[Dict]:
        """过滤无效窗口"""
        valid_windows = []
        for window in self.windows:
            if window['local'] is not None and len(window['local']) > 0:
                valid_windows.append(window)
        return valid_windows
    
    def __len__(self):
        return len(self.valid_windows)
    
    def __getitem__(self, idx):
        window = self.valid_windows[idx]
        
        # 转换为张量
        local = torch.FloatTensor(window['local'])
        
        # 处理全局数据
        if window['global'] is not None:
            global_ctx = torch.FloatTensor(window['global'])
        else:
            global_ctx = torch.zeros(self.config.data.window_size_global, 
                                    self.config.data.n_sensors)
        
        # 处理趋势特征
        if window['trend_features'] is not None:
            # 将趋势特征字典转换为张量
            trend_feat_list = []
            for key in ['slope', 'acceleration', 'rolling_std']:
                if key in window['trend_features']:
                    trend_feat_list.append(window['trend_features'][key])
            
            if trend_feat_list:
                trend_feat = np.concatenate(trend_feat_list, axis=1)
                trend_feat = torch.FloatTensor(trend_feat[:20])  # 限制长度
            else:
                trend_feat = torch.zeros(20, self.config.data.n_sensors * 3)
        else:
            trend_feat = torch.zeros(20, self.config.data.n_sensors * 3)
        
        # 原始数据（用于计算损失）
        if window['original'] is not None:
            original = torch.FloatTensor(window['original'])
        else:
            original = local.clone()
        
        # 创建掩码（训练时）
        if self.is_training:
            mask = self.create_mask(local.shape)
        else:
            mask = torch.ones_like(local)
        
        # 添加噪声（训练时）
        if self.is_training and self.config.model.noise_level > 0:
            local = self.add_noise(local)
        
        return {
            'local': local,
            'global': global_ctx,
            'trend_features': trend_feat,
            'original': original,
            'mask': mask,
            'timestamp': window['timestamp']
        }
    
    def create_mask(self, shape):
        """创建随机掩码用于自监督学习"""
        mask = torch.ones(shape)
        
        # 时间掩码
        n_mask_time = int(shape[0] * self.config.model.mask_ratio)
        mask_indices = torch.randperm(shape[0])[:n_mask_time]
        mask[mask_indices] = 0
        
        # 通道掩码（较少）
        if np.random.random() < 0.2:  # 20%概率掩码通道
            n_mask_channel = np.random.randint(1, shape[1] // 2)
            channel_indices = torch.randperm(shape[1])[:n_mask_channel]
            mask[:, channel_indices] = 0
        
        return mask
    
    def add_noise(self, data: torch.Tensor) -> torch.Tensor:
        """添加噪声进行数据增强"""
        noise = torch.randn_like(data) * self.config.model.noise_level
        return data + noise
    
    def collate_fn(self, batch):
        """自定义批处理函数"""
        # 可以在这里添加批处理级别的数据增强
        return torch.utils.data.dataloader.default_collate(batch)

def create_dataloaders(train_windows: List[Dict], 
                      val_windows: List[Dict],
                      test_windows: List[Dict],
                      config) -> tuple:
    """
    创建数据加载器
    
    Args:
        train_windows: 训练窗口
        val_windows: 验证窗口  
        test_windows: 测试窗口
        config: 配置对象
        
    Returns:
        train_loader, val_loader, test_loader
    """
    # 创建数据集
    train_dataset = AtomicClockDataset(train_windows, config, is_training=True)
    val_dataset = AtomicClockDataset(val_windows, config, is_training=False)
    test_dataset = AtomicClockDataset(test_windows, config, is_training=False)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory
    )
    
    print(f"数据加载器创建完成:")
    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")
    print(f"  测试集: {len(test_dataset)} 样本")
    
    return train_loader, val_loader, test_loader

