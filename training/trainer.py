"""
training/trainer.py
模型训练器
"""

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import numpy as np
from tqdm import tqdm
from typing import Dict, Optional
import json

class Trainer:
    """模型训练器"""
    
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = torch.device(config.training.device)
        self.model.to(self.device)
        
        # 优化器
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # 日志
        self.writer = SummaryWriter(config.log_dir)
        self.global_step = 0
        self.epoch = 0
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
        
        # 早停
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
    def _create_optimizer(self):
        """创建优化器"""
        if self.config.training.optimizer == 'AdamW':
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay
            )
        elif self.config.training.optimizer == 'Adam':
            return torch.optim.Adam(
                self.model.parameters(),
                lr=self.config.training.learning_rate
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.training.optimizer}")
    
    def _create_scheduler(self):
        """创建学习率调度器"""
        if self.config.training.scheduler == 'CosineAnnealingLR':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.epochs,
                eta_min=1e-6
            )
        elif self.config.training.scheduler == 'ReduceLROnPlateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        else:
            return None
    
    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        epoch_loss = 0
        loss_components = {}
        
        pbar = tqdm(train_loader, desc=f'Epoch {self.epoch+1}/{self.config.training.epochs}')
        
        for batch_idx, batch in enumerate(pbar):
            # 准备数据
            local = batch['local'].to(self.device)
            global_ctx = batch['global'].to(self.device)
            trend_features = batch['trend_features'].to(self.device)
            original = batch['original'].to(self.device)
            mask = batch['mask'].to(self.device)
            
            # 前向传播
            outputs = self.model(local, global_ctx, trend_features, mask)
            
            # 准备目标
            targets = {
                'reconstruction': original.mean(dim=1),  # 重构目标
                'prediction': original.mean(dim=1) + torch.randn_like(original.mean(dim=1)) * 0.1  # 模拟未来值
            }
            
            # 计算损失
            loss, loss_dict = self.model.loss_function(outputs, targets, mask)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            self.optimizer.step()
            
            # 记录
            epoch_loss += loss.item()
            for key, value in loss_dict.items():
                if key not in loss_components:
                    loss_components[key] = 0
                loss_components[key] += value
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.6f}'
            })
            
            # TensorBoard记录
            if self.global_step % 10 == 0:
                self.writer.add_scalar('Train/Loss', loss.item(), self.global_step)
                for key, value in loss_dict.items():
                    self.writer.add_scalar(f'Train/{key}', value, self.global_step)
            
            self.global_step += 1
        
        # 计算平均损失
        avg_loss = epoch_loss / len(train_loader)
        avg_components = {k: v / len(train_loader) for k, v in loss_components.items()}
        
        return avg_loss, avg_components
    
    def validate(self, val_loader):
        """验证模型"""
        self.model.eval()
        total_loss = 0
        loss_components = {}
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validation'):
                local = batch['local'].to(self.device)
                global_ctx = batch['global'].to(self.device)
                trend_features = batch['trend_features'].to(self.device)
                original = batch['original'].to(self.device)
                
                outputs = self.model(local, global_ctx, trend_features)
                
                targets = {
                    'reconstruction': original.mean(dim=1),
                    'prediction': original.mean(dim=1)
                }
                
                loss, loss_dict = self.model.loss_function(outputs, targets)
                
                total_loss += loss.item()
                for key, value in loss_dict.items():
                    if key not in loss_components:
                        loss_components[key] = 0
                    loss_components[key] += value
        
        avg_loss = total_loss / len(val_loader)
        avg_components = {k: v / len(val_loader) for k, v in loss_components.items()}
        
        return avg_loss, avg_components
    
    def train(self, train_loader, val_loader=None):
        """完整训练流程"""
        print("=" * 50)
        print("开始训练...")
        print(f"设备: {self.device}")
        print(f"批次大小: {self.config.training.batch_size}")
        print(f"学习率: {self.config.training.learning_rate}")
        print("=" * 50)
        
        for epoch in range(self.config.training.epochs):
            self.epoch = epoch
            
            # 训练
            train_loss, train_components = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_loss)
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            # 验证
            if val_loader is not None:
                val_loss, val_components = self.validate(val_loader)
                self.history['val_loss'].append(val_loss)
                
                print(f"\nEpoch {epoch+1}/{self.config.training.epochs}")
                print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
                print(f"Components - Train: {train_components}")
                print(f"Components - Val: {val_components}")
                
                # TensorBoard记录
                self.writer.add_scalar('Epoch/Train_Loss', train_loss, epoch)
                self.writer.add_scalar('Epoch/Val_Loss', val_loss, epoch)
                self.writer.add_scalar('Epoch/Learning_Rate', 
                                      self.optimizer.param_groups[0]['lr'], epoch)
                
                # 早停检查
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.patience_counter = 0
                    self.save_checkpoint('best')
                else:
                    self.patience_counter += 1
                    
                if self.patience_counter >= self.config.training.early_stopping_patience:
                    print(f"早停触发，验证损失在 {self.config.training.early_stopping_patience} "
                          f"个epoch内未改善")
                    break
            else:
                print(f"\nEpoch {epoch+1}/{self.config.training.epochs}")
                print(f"Train Loss: {train_loss:.4f}")
                print(f"Components: {train_components}")
            
            # 学习率调度
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss if val_loader else train_loss)
                else:
                    self.scheduler.step()
            
            # 定期保存检查点
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f'epoch_{epoch+1}')
        
        # 保存最终模型
        self.save_checkpoint('final')
        self.save_history()
        
        print("\n训练完成！")
        return self.history
    
    def save_checkpoint(self, name='checkpoint'):
        """保存模型检查点"""
        checkpoint_path = self.config.checkpoint_dir / f'{name}.pth'
        
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'history': self.history
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"检查点已保存: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """加载模型检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        
        print(f"检查点已加载: {checkpoint_path}")
        print(f"恢复到 Epoch {self.epoch}, Best Val Loss: {self.best_val_loss:.4f}")
    
    def save_history(self):
        """保存训练历史"""
        history_path = self.config.log_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"训练历史已保存: {history_path}")

