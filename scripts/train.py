"""
scripts/train.py
独立训练脚本
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import numpy as np
from pathlib import Path
import yaml
import logging
from datetime import datetime

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def setup_experiment(args):
    """设置实验环境"""
    # 创建实验目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    experiment_name = f"{args.experiment_name}_{timestamp}"
    experiment_dir = Path(args.output_dir) / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # 设置子目录
    checkpoints_dir = experiment_dir / 'checkpoints'
    logs_dir = experiment_dir / 'logs'
    outputs_dir = experiment_dir / 'outputs'
    
    for dir_path in [checkpoints_dir, logs_dir, outputs_dir]:
        dir_path.mkdir(exist_ok=True)
    
    # 保存实验配置
    experiment_config = {
        'name': experiment_name,
        'timestamp': timestamp,
        'args': vars(args),
        'directories': {
            'root': str(experiment_dir),
            'checkpoints': str(checkpoints_dir),
            'logs': str(logs_dir),
            'outputs': str(outputs_dir)
        }
    }
    
    with open(experiment_dir / 'experiment_config.yaml', 'w') as f:
        yaml.dump(experiment_config, f)
    
    logger.info(f"实验目录创建: {experiment_dir}")
    
    return experiment_config

def load_data(args, config):
    """加载和预处理数据"""
    from utils.csv_processor import CSVProcessor
    from utils.data_preprocessing import DataPreprocessor
    
    logger.info("开始加载数据...")
    
    if args.use_synthetic:
        # 使用合成数据
        from scripts.generate_synthetic import generate_synthetic_data
        train_data, val_data, test_data = generate_synthetic_data(config)
        logger.info("合成数据生成完成")
    else:
        # 加载真实数据
        csv_processor = CSVProcessor(config)
        
        # 处理指定卫星
        satellites = args.satellites.split(',')
        logger.info(f"处理卫星: {satellites}")
        
        data_dict = csv_processor.prepare_training_data(satellites)
        
        # 合并数据
        train_data = np.concatenate([d['train'] for d in data_dict.values()])
        val_data = np.concatenate([d['val'] for d in data_dict.values()])
        test_data = np.concatenate([d['test'] for d in data_dict.values()])
    
    # 数据预处理
    logger.info("开始数据预处理...")
    preprocessor = DataPreprocessor(config)
    
    train_processed = preprocessor.preprocess_pipeline(train_data, is_training=True)
    val_processed = preprocessor.preprocess_pipeline(val_data, is_training=False)
    test_processed = preprocessor.preprocess_pipeline(test_data, is_training=False)
    
    # 创建窗口
    train_windows = preprocessor.create_multiscale_windows(train_processed)
    val_windows = preprocessor.create_multiscale_windows(val_processed)
    test_windows = preprocessor.create_multiscale_windows(test_processed)
    
    logger.info(f"数据窗口数量 - 训练: {len(train_windows)}, "
                f"验证: {len(val_windows)}, 测试: {len(test_windows)}")
    
    return train_windows, val_windows, test_windows, preprocessor

def create_model(config, args):
    """创建模型"""
    from models.detector import AtomicClockAnomalyDetector
    
    logger.info("创建模型...")
    model = AtomicClockAnomalyDetector(config)
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"模型参数 - 总计: {total_params:,}, 可训练: {trainable_params:,}")
    
    # 加载预训练权重（如果指定）
    if args.pretrained:
        logger.info(f"加载预训练权重: {args.pretrained}")
        checkpoint = torch.load(args.pretrained, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    
    return model

def train_model(model, train_loader, val_loader, config, experiment_config):
    """训练模型"""
    from training.trainer import Trainer
    
    logger.info("开始训练...")
    
    # 更新配置中的目录
    config.checkpoint_dir = Path(experiment_config['directories']['checkpoints'])
    config.log_dir = Path(experiment_config['directories']['logs'])
    
    # 创建训练器
    trainer = Trainer(model, config)
    
    # 训练
    history = trainer.train(train_loader, val_loader)
    
    logger.info("训练完成")
    
    return trainer, history

def evaluate_model(model, test_loader, config, experiment_config):
    """评估模型"""
    from training.anomaly_detector import AnomalyDetector
    from utils.metrics import MetricsCalculator
    
    logger.info("开始模型评估...")
    
    # 创建检测器
    detector = AnomalyDetector(model, config)
    
    # 在验证集上拟合阈值
    detector.fit_threshold(test_loader, method='percentile', percentile=99)
    
    # 检测
    all_scores, all_health, all_timestamps = detector.detect_sequence(test_loader)
    
    # 计算指标
    metrics_calculator = MetricsCalculator()
    metrics = metrics_calculator.calculate_anomaly_metrics(
        np.array(all_scores),
        detector.threshold
    )
    
    logger.info(f"评估结果 - 平均异常分数: {metrics['mean_score']:.4f}, "
                f"异常比例: {metrics['anomaly_ratio']:.2%}")
    
    # 保存检测器
    detector_path = Path(experiment_config['directories']['outputs']) / 'detector.pkl'
    detector.save(str(detector_path))
    
    return detector, metrics

def main():
    parser = argparse.ArgumentParser(description='训练星载原子钟异常检测模型')
    
    # 实验参数
    parser.add_argument('--experiment_name', type=str, default='atomic_clock',
                       help='实验名称')
    parser.add_argument('--output_dir', type=str, default='experiments',
                       help='输出目录')
    
    # 数据参数
    parser.add_argument('--satellites', type=str, default='m11,m16',
                       help='卫星列表')
    parser.add_argument('--use_synthetic', action='store_true',
                       help='使用合成数据')
    parser.add_argument('--data_dir', type=str, default='data/raw',
                       help='数据目录')
    
    # 模型参数
    parser.add_argument('--model_type', type=str, default='tcn_transformer',
                       choices=['tcn', 'transformer', 'tcn_transformer'],
                       help='模型类型')
    parser.add_argument('--pretrained', type=str, default=None,
                       help='预训练模型路径')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='学习率')
    parser.add_argument('--early_stopping', type=int, default=10,
                       help='早停轮数')
    
    # 其他参数
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载线程数')
    parser.add_argument('--no_cuda', action='store_true',
                       help='不使用GPU')
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and not args.no_cuda:
        torch.cuda.manual_seed(args.seed)
    
    # 设置实验
    experiment_config = setup_experiment(args)
    
    # 加载配置
    from config.config import Config
    config = Config()
    
    # 更新配置
    config.training.epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.learning_rate
    config.training.early_stopping_patience = args.early_stopping
    config.training.num_workers = args.num_workers
    config.data.data_dir = args.data_dir
    
    if args.no_cuda:
        config.training.device = 'cpu'
    
    # 加载数据
    train_windows, val_windows, test_windows, preprocessor = load_data(args, config)
    
    # 创建数据加载器
    from utils.dataset import create_dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_windows, val_windows, test_windows, config
    )
    
    # 创建模型
    model = create_model(config, args)
    
    # 训练模型
    trainer, history = train_model(model, train_loader, val_loader, config, experiment_config)
    
    # 评估模型
    detector, metrics = evaluate_model(model, test_loader, config, experiment_config)
    
    # 保存预处理器
    preprocessor_path = Path(experiment_config['directories']['outputs']) / 'preprocessor.pkl'
    preprocessor.save_preprocessor(str(preprocessor_path))
    
    # 保存配置
    config_path = Path(experiment_config['directories']['outputs']) / 'config.yaml'
    config.save(str(config_path))
    
    # 生成可视化
    from visualization.visualizer import Visualizer
    visualizer = Visualizer()
    
    # 训练历史
    fig = visualizer.plot_training_history(
        history,
        save_path=str(Path(experiment_config['directories']['outputs']) / 'training_history.png')
    )
    
    # 检测结果
    fig = visualizer.plot_anomaly_detection(
        all_scores, all_health, all_timestamps,
        threshold=detector.threshold,
        save_path=str(Path(experiment_config['directories']['outputs']) / 'detection_results.png')
    )
    
    logger.info(f"实验完成! 结果保存在: {experiment_config['directories']['root']}")

if __name__ == "__main__":
    main()


