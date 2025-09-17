"""
scripts/evaluate.py
模型评估脚本
"""

import argparse
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import json
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix
from typing import Dict, List, Tuple

def load_models_and_data(args):
    """加载模型和数据"""
    from config.config import Config
    from models.detector import AtomicClockAnomalyDetector
    from utils.data_preprocessing import DataPreprocessor
    from utils.csv_processor import CSVProcessor
    from training.anomaly_detector import AnomalyDetector
    
    # 加载配置
    config = Config.load(args.config)
    
    # 加载模型
    model = AtomicClockAnomalyDetector(config)
    checkpoint = torch.load(args.checkpoint, map_location=config.training.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 加载预处理器
    import pickle
    with open(args.preprocessor, 'rb') as f:
        preprocessor_state = pickle.load(f)
    
    preprocessor = DataPreprocessor(config)
    preprocessor.scalers = preprocessor_state['scalers']
    preprocessor.statistics = preprocessor_state['statistics']
    
    # 加载检测器
    detector = AnomalyDetector(model, config)
    with open(args.detector, 'rb') as f:
        detector_state = pickle.load(f)
    detector.threshold = detector_state['threshold']
    detector.statistics = detector_state['statistics']
    
    # 加载测试数据
    if args.test_data:
        if args.test_data.endswith('.csv'):
            test_data = pd.read_csv(args.test_data).values
        elif args.test_data.endswith('.npy'):
            test_data = np.load(args.test_data)
        else:
            # 处理目录
            csv_processor = CSVProcessor(config)
            test_data = csv_processor.load_satellite_data(args.satellite)
    else:
        # 生成合成数据
        from scripts.generate_synthetic import generate_synthetic_data
        _, _, test_data = generate_synthetic_data(config)
    
    return model, preprocessor, detector, test_data, config

def evaluate_detection_performance(detector, test_loader, labels=None):
    """评估检测性能"""
    all_scores = []
    all_predictions = []
    all_health = []
    
    for batch in test_loader:
        results = detector.detect(batch)
        all_scores.extend(results['anomaly_scores'])
        all_predictions.extend(results['is_anomaly'])
        all_health.extend(results['health_scores'])
    
    all_scores = np.array(all_scores)
    all_predictions = np.array(all_predictions)
    all_health = np.array(all_health)
    
    metrics = {}
    
    if labels is not None:
        # 有标签时计算分类指标
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, 
            f1_score, roc_auc_score, average_precision_score
        )
        
        metrics['accuracy'] = accuracy_score(labels, all_predictions)
        metrics['precision'] = precision_score(labels, all_predictions)
        metrics['recall'] = recall_score(labels, all_predictions)
        metrics['f1'] = f1_score(labels, all_predictions)
        
        # ROC-AUC（需要连续分数）
        if len(np.unique(labels)) > 1:
            metrics['roc_auc'] = roc_auc_score(labels, all_scores)
            metrics['avg_precision'] = average_precision_score(labels, all_scores)
        
        # 混淆矩阵
        cm = confusion_matrix(labels, all_predictions)
        metrics['confusion_matrix'] = cm.tolist()
        
        # 计算预警提前时间（如果有时序标签）
        metrics['early_warning_time'] = calculate_early_warning_time(
            all_predictions, labels
        )
    
    # 无标签指标
    metrics['mean_score'] = float(np.mean(all_scores))
    metrics['std_score'] = float(np.std(all_scores))
    metrics['anomaly_ratio'] = float(np.mean(all_predictions))
    metrics['mean_health'] = float(np.mean(all_health))
    metrics['min_health'] = float(np.min(all_health))
    
    return metrics

def calculate_early_warning_time(predictions, labels):
    """计算平均预警提前时间"""
    # 找到第一个真实异常
    first_true_anomaly = np.where(labels == 1)[0]
    if len(first_true_anomaly) == 0:
        return None
    first_true_anomaly = first_true_anomaly[0]
    
    # 找到第一个预测异常
    first_pred_anomaly = np.where(predictions == 1)[0]
    if len(first_pred_anomaly) == 0:
        return None
    first_pred_anomaly = first_pred_anomaly[0]
    
    # 计算提前时间（正值表示提前预警）
    early_warning = first_true_anomaly - first_pred_anomaly
    
    return float(early_warning) if early_warning > 0 else 0.0

def evaluate_reconstruction_quality(model, test_loader, config):
    """评估重构质量"""
    device = torch.device(config.training.device)
    model.eval()
    
    all_mae = []
    all_mse = []
    all_correlation = []
    
    with torch.no_grad():
        for batch in test_loader:
            local = batch['local'].to(device)
            global_ctx = batch['global'].to(device)
            trend_features = batch['trend_features'].to(device)
            original = batch['original'].to(device)
            
            outputs = model(local, global_ctx, trend_features)
            
            # 计算重构目标
            target = original.mean(dim=1)
            recon = outputs['reconstruction']
            
            # MAE
            mae = torch.abs(recon - target).mean(dim=1)
            all_mae.extend(mae.cpu().numpy())
            
            # MSE
            mse = ((recon - target) ** 2).mean(dim=1)
            all_mse.extend(mse.cpu().numpy())
            
            # 相关系数
            for i in range(recon.shape[0]):
                corr = np.corrcoef(
                    recon[i].cpu().numpy(),
                    target[i].cpu().numpy()
                )[0, 1]
                all_correlation.append(corr)
    
    metrics = {
        'mae_mean': float(np.mean(all_mae)),
        'mae_std': float(np.std(all_mae)),
        'mse_mean': float(np.mean(all_mse)),
        'mse_std': float(np.std(all_mse)),
        'correlation_mean': float(np.nanmean(all_correlation)),
        'correlation_std': float(np.nanstd(all_correlation))
    }
    
    return metrics

def evaluate_robustness(detector, test_loader, noise_levels=[0.01, 0.05, 0.1]):
    """评估模型鲁棒性"""
    original_scores = []
    noisy_scores = {level: [] for level in noise_levels}
    
    for batch in test_loader:
        # 原始分数
        orig_results = detector.detect(batch)
        original_scores.extend(orig_results['anomaly_scores'])
        
        # 添加不同级别噪声
        for noise_level in noise_levels:
            noisy_batch = batch.copy()
            noise = torch.randn_like(batch['local']) * noise_level
            noisy_batch['local'] = batch['local'] + noise
            
            noisy_results = detector.detect(noisy_batch)
            noisy_scores[noise_level].extend(noisy_results['anomaly_scores'])
    
    # 计算鲁棒性指标
    robustness_metrics = {}
    original_scores = np.array(original_scores)
    
    for noise_level in noise_levels:
        noisy = np.array(noisy_scores[noise_level])
        
        # 分数变化率
        score_change = np.abs(noisy - original_scores) / (original_scores + 1e-8)
        
        robustness_metrics[f'noise_{noise_level}'] = {
            'mean_change': float(np.mean(score_change)),
            'max_change': float(np.max(score_change)),
            'correlation': float(np.corrcoef(original_scores, noisy)[0, 1])
        }
    
    return robustness_metrics

def generate_evaluation_report(metrics: Dict, output_path: str):
    """生成评估报告"""
    report = []
    report.append("=" * 60)
    report.append("星载原子钟异常检测系统 - 评估报告")
    report.append("=" * 60)
    
    # 检测性能
    if 'detection' in metrics:
        report.append("\n## 检测性能")
        report.append("-" * 40)
        det = metrics['detection']
        
        if 'accuracy' in det:
            report.append(f"准确率: {det['accuracy']:.4f}")
            report.append(f"精确率: {det['precision']:.4f}")
            report.append(f"召回率: {det['recall']:.4f}")
            report.append(f"F1分数: {det['f1']:.4f}")
            
            if 'roc_auc' in det:
                report.append(f"ROC-AUC: {det['roc_auc']:.4f}")
                report.append(f"平均精确率: {det['avg_precision']:.4f}")
            
            if 'early_warning_time' in det and det['early_warning_time']:
                report.append(f"平均预警提前时间: {det['early_warning_time']:.1f} 个时间步")
        
        report.append(f"\n平均异常分数: {det['mean_score']:.4f} ± {det['std_score']:.4f}")
        report.append(f"异常比例: {det['anomaly_ratio']:.2%}")
        report.append(f"平均健康度: {det['mean_health']:.1f}")
        report.append(f"最低健康度: {det['min_health']:.1f}")
    
    # 重构质量
    if 'reconstruction' in metrics:
        report.append("\n## 重构质量")
        report.append("-" * 40)
        rec = metrics['reconstruction']
        report.append(f"MAE: {rec['mae_mean']:.4f} ± {rec['mae_std']:.4f}")
        report.append(f"MSE: {rec['mse_mean']:.4f} ± {rec['mse_std']:.4f}")
        report.append(f"相关系数: {rec['correlation_mean']:.4f} ± {rec['correlation_std']:.4f}")
    
    # 鲁棒性
    if 'robustness' in metrics:
        report.append("\n## 鲁棒性分析")
        report.append("-" * 40)
        for noise_key, noise_metrics in metrics['robustness'].items():
            noise_level = noise_key.split('_')[1]
            report.append(f"\n噪声水平 {noise_level}:")
            report.append(f"  平均变化率: {noise_metrics['mean_change']:.2%}")
            report.append(f"  最大变化率: {noise_metrics['max_change']:.2%}")
            report.append(f"  相关性: {noise_metrics['correlation']:.4f}")
    
    # 写入文件
    report_text = '\n'.join(report)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    # 同时保存JSON格式
    json_path = Path(output_path).with_suffix('.json')
    with open(json_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(report_text)
    print(f"\n报告已保存到: {output_path}")
    print(f"JSON格式: {json_path}")

def main():
    parser = argparse.ArgumentParser(description='模型评估脚本')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型检查点路径')
    parser.add_argument('--preprocessor', type=str, required=True,
                       help='预处理器路径')
    parser.add_argument('--detector', type=str, required=True,
                       help='检测器路径')
    parser.add_argument('--config', type=str, required=True,
                       help='配置文件路径')
    
    parser.add_argument('--test_data', type=str, default=None,
                       help='测试数据路径')
    parser.add_argument('--test_labels', type=str, default=None,
                       help='测试标签路径')
    parser.add_argument('--satellite', type=str, default='m11',
                       help='卫星编号')
    
    parser.add_argument('--output_dir', type=str, default='outputs/evaluation',
                       help='输出目录')
    parser.add_argument('--no_robustness', action='store_true',
                       help='跳过鲁棒性测试')
    
    args = parser.parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("加载模型和数据...")
    model, preprocessor, detector, test_data, config = load_models_and_data(args)
    
    # 预处理测试数据
    from utils.dataset import create_dataloaders
    processed_data = preprocessor.preprocess_pipeline(test_data, is_training=False)
    test_windows = preprocessor.create_multiscale_windows(processed_data)
    
    # 创建数据加载器
    from utils.dataset import AtomicClockDataset
    from torch.utils.data import DataLoader
    test_dataset = AtomicClockDataset(test_windows, config, is_training=False)
    test_loader = DataLoader(test_dataset, batch_size=config.training.batch_size, shuffle=False)
    
    # 加载标签（如果有）
    labels = None
    if args.test_labels:
        if args.test_labels.endswith('.npy'):
            labels = np.load(args.test_labels)
        elif args.test_labels.endswith('.csv'):
            labels = pd.read_csv(args.test_labels).values.flatten()
    
    # 评估
    all_metrics = {}
    
    print("\n评估检测性能...")
    all_metrics['detection'] = evaluate_detection_performance(detector, test_loader, labels)
    
    print("评估重构质量...")
    all_metrics['reconstruction'] = evaluate_reconstruction_quality(model, test_loader, config)
    
    if not args.no_robustness:
        print("评估模型鲁棒性...")
        all_metrics['robustness'] = evaluate_robustness(detector, test_loader)
    
    # 生成报告
    report_path = output_dir / 'evaluation_report.txt'
    generate_evaluation_report(all_metrics, str(report_path))
    
    # 可视化
    from visualization.visualizer import Visualizer
    visualizer = Visualizer()
    
    # 绘制检测结果
    all_scores, all_health, all_timestamps = detector.detect_sequence(test_loader)
    
    fig = visualizer.plot_anomaly_detection(
        all_scores, all_health, all_timestamps,
        threshold=detector.threshold,
        save_path=str(output_dir / 'detection_results.png')
    )
    
    print("\n评估完成！")

if __name__ == "__main__":
    main()