"""
visualization/visualizer.py
可视化工具
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class Visualizer:
    """结果可视化工具"""
    
    def __init__(self, style='seaborn'):
        plt.style.use(style)
        sns.set_palette("husl")
        
    def plot_training_history(self, history: Dict, save_path: Optional[str] = None):
        """绘制训练历史"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 训练损失
        axes[0, 0].plot(history['train_loss'], label='Train Loss', linewidth=2)
        if 'val_loss' in history:
            axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 学习率
        if 'learning_rate' in history:
            axes[0, 1].plot(history['learning_rate'], linewidth=2, color='green')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Learning Rate')
            axes[0, 1].set_title('Learning Rate Schedule')
            axes[0, 1].grid(True, alpha=0.3)
            axes[0, 1].set_yscale('log')
        
        # 损失差异
        if 'val_loss' in history:
            diff = np.array(history['val_loss']) - np.array(history['train_loss'][:len(history['val_loss'])])
            axes[1, 0].plot(diff, linewidth=2, color='orange')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Val Loss - Train Loss')
            axes[1, 0].set_title('Overfitting Indicator')
            axes[1, 0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            axes[1, 0].grid(True, alpha=0.3)
        
        # 损失分布
        axes[1, 1].hist(history['train_loss'], bins=30, alpha=0.5, label='Train', edgecolor='black')
        if 'val_loss' in history:
            axes[1, 1].hist(history['val_loss'], bins=30, alpha=0.5, label='Val', edgecolor='black')
        axes[1, 1].set_xlabel('Loss Value')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Loss Distribution')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('Training History Analysis', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"训练历史图已保存: {save_path}")
        
        return fig
    
    def plot_reconstruction(self, original: np.ndarray, reconstructed: np.ndarray, 
                          errors: np.ndarray, sensor_names: Optional[List[str]] = None,
                          sample_idx: int = 0, save_path: Optional[str] = None):
        """绘制重构结果对比"""
        if len(original.shape) == 3:
            original = original[sample_idx]
            reconstructed = reconstructed[sample_idx]
            errors = errors[sample_idx]
        
        n_features = original.shape[1] if len(original.shape) > 1 else 1
        
        if sensor_names is None:
            sensor_names = [f'Sensor {i+1}' for i in range(n_features)]
        
        # 创建子图
        fig = make_subplots(
            rows=n_features, cols=3,
            subplot_titles=['Signal Comparison', 'Reconstruction Error', 'Error Distribution'] * n_features,
            vertical_spacing=0.1,
            horizontal_spacing=0.12
        )
        
        for i in range(n_features):
            # 信号对比
            fig.add_trace(
                go.Scatter(y=original[:, i] if len(original.shape) > 1 else original,
                          name='Original', line=dict(color='blue', width=1.5)),
                row=i+1, col=1
            )
            fig.add_trace(
                go.Scatter(y=reconstructed[:, i] if len(reconstructed.shape) > 1 else reconstructed,
                          name='Reconstructed', line=dict(color='red', width=1.5, dash='dash')),
                row=i+1, col=1
            )
            
            # 重构误差
            error_data = errors[:, i] if len(errors.shape) > 1 else errors
            fig.add_trace(
                go.Scatter(y=error_data, name='Error', 
                          line=dict(color='orange', width=1)),
                row=i+1, col=2
            )
            
            # 误差分布
            fig.add_trace(
                go.Histogram(x=error_data, nbinsx=30, name='Distribution',
                           marker_color='green'),
                row=i+1, col=3
            )
            
            # 更新y轴标题
            fig.update_yaxes(title_text=sensor_names[i], row=i+1, col=1)
        
        # 更新布局
        fig.update_layout(
            height=300*n_features,
            showlegend=False,
            title_text="Reconstruction Analysis",
            title_font_size=20
        )
        
        if save_path:
            fig.write_html(save_path)
            print(f"重构分析图已保存: {save_path}")
        
        return fig
    
    def plot_anomaly_detection(self, anomaly_scores: List, health_scores: List,
                             timestamps: List, threshold: float = None,
                             save_path: Optional[str] = None):
        """绘制异常检测结果"""
        fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
        
        # 异常分数时序
        axes[0].plot(timestamps, anomaly_scores, label='Anomaly Score', 
                    alpha=0.7, linewidth=1.5, color='red')
        if threshold is not None:
            axes[0].axhline(threshold, color='black', linestyle='--', 
                          label=f'Threshold: {threshold:.3f}', linewidth=2)
        axes[0].fill_between(timestamps, anomaly_scores, alpha=0.3, color='red')
        axes[0].set_ylabel('Anomaly Score')
        axes[0].set_title('Anomaly Detection Results')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 健康度时序
        axes[1].plot(timestamps, health_scores, label='Health Score', 
                    color='green', alpha=0.7, linewidth=1.5)
        axes[1].axhline(50, color='orange', linestyle='--', label='Warning Level', linewidth=2)
        axes[1].axhline(30, color='red', linestyle='--', label='Critical Level', linewidth=2)
        axes[1].fill_between(timestamps, health_scores, alpha=0.3, color='green')
        axes[1].set_ylabel('Health Score (0-100)')
        axes[1].set_title('System Health Monitoring')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # 异常区域标注
        is_anomaly = np.array(anomaly_scores) > threshold if threshold else np.zeros_like(anomaly_scores)
        axes[2].fill_between(timestamps, is_anomaly, alpha=0.5, color='red', label='Anomaly Period')
        axes[2].set_xlabel('Time')
        axes[2].set_ylabel('Anomaly Flag')
        axes[2].set_title('Detected Anomaly Periods')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.suptitle('Comprehensive Anomaly Detection Analysis', fontsize=16)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"异常检测图已保存: {save_path}")
        
        return fig
    
    def plot_feature_importance(self, importance_scores: Dict, save_path: Optional[str] = None):
        """绘制特征重要性"""
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        features = list(importance_scores.keys())
        scores = list(importance_scores.values())
        
        # 排序
        sorted_idx = np.argsort(scores)[::-1]
        features = [features[i] for i in sorted_idx]
        scores = [scores[i] for i in sorted_idx]
        
        # 绘制条形图
        bars = ax.barh(features, scores)
        
        # 颜色编码
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(scores)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        ax.set_xlabel('Importance Score')
        ax.set_title('Feature Importance Analysis')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"特征重要性图已保存: {save_path}")
        
        return fig
    
    def create_dashboard(self, results: Dict, save_path: str = 'dashboard.html'):
        """创建交互式仪表板"""
        # 创建子图
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=['Anomaly Scores', 'Health Status', 
                          'Error Distribution', 'Sensor Heatmap',
                          'Trend Analysis', 'Alert Summary'],
            specs=[[{'type': 'scatter'}, {'type': 'scatter'}],
                   [{'type': 'histogram'}, {'type': 'heatmap'}],
                   [{'type': 'scatter'}, {'type': 'bar'}]]
        )
        
        # 添加各种图表...
        # （这里简化，实际可以添加更多交互式元素）
        
        fig.update_layout(
            height=1200,
            showlegend=True,
            title_text="Atomic Clock Anomaly Detection Dashboard",
            title_font_size=24
        )
        
        fig.write_html(save_path)
        print(f"仪表板已保存: {save_path}")
        
        return fig
