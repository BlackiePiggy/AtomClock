
"""
main.py
主程序入口
"""

import argparse
import torch
import numpy as np
from pathlib import Path

# 导入自定义模块
from config.config import Config
from utils.data_preprocessing import DataPreprocessor
from utils.dataset import create_dataloaders
from utils.csv_processor import CSVProcessor
from models.detector import AtomicClockAnomalyDetector
from training.trainer import Trainer
from training.anomaly_detector import AnomalyDetector
from visualization.visualizer import Visualizer

def main(args):
    """主函数"""
    
    # 1. 加载配置
    if args.config:
        config = Config.load(args.config)
    else:
        config = Config()
    
    # 更新配置
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.epochs:
        config.training.epochs = args.epochs
    if args.lr:
        config.training.learning_rate = args.lr
    
    print("=" * 50)
    print("星载原子钟异常检测系统")
    print("=" * 50)
    print(f"配置: {config}")
    
    # 2. 数据处理
    print("\n" + "="*30 + " 数据处理 " + "="*30)
    
    if args.use_synthetic:
        # 生成合成数据
        print("使用合成数据进行演示...")
        from scripts.generate_synthetic import generate_synthetic_data
        train_data, val_data, test_data = generate_synthetic_data(config)
    else:
        # 加载真实CSV数据
        csv_processor = CSVProcessor(config)
        
        # 处理指定卫星数据
        satellites = args.satellites.split(',') if args.satellites else ['m11', 'm16']
        data_dict = csv_processor.prepare_training_data(satellites)
        
        # 合并所有卫星数据
        train_data = np.concatenate([d['train'] for d in data_dict.values()])
        val_data = np.concatenate([d['val'] for d in data_dict.values()])
        test_data = np.concatenate([d['test'] for d in data_dict.values()])
    
    # 数据预处理
    preprocessor = DataPreprocessor(config)
    
    train_processed = preprocessor.preprocess_pipeline(train_data, is_training=True)
    val_processed = preprocessor.preprocess_pipeline(val_data, is_training=False)
    test_processed = preprocessor.preprocess_pipeline(test_data, is_training=False)
    
    # 创建窗口
    train_windows = preprocessor.create_multiscale_windows(train_processed)
    val_windows = preprocessor.create_multiscale_windows(val_processed)
    test_windows = preprocessor.create_multiscale_windows(test_processed)
    
    print(f"数据窗口数量 - 训练: {len(train_windows)}, 验证: {len(val_windows)}, 测试: {len(test_windows)}")
    
    # 3. 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(
        train_windows, val_windows, test_windows, config
    )
    
    # 4. 创建模型
    print("\n" + "="*30 + " 模型初始化 " + "="*30)
    model = AtomicClockAnomalyDetector(config)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # 5. 训练模型
    if not args.skip_training:
        print("\n" + "="*30 + " 模型训练 " + "="*30)
        trainer = Trainer(model, config)
        
        if args.resume:
            trainer.load_checkpoint(args.resume)
        
        history = trainer.train(train_loader, val_loader)
    else:
        print("跳过训练，加载预训练模型...")
        checkpoint = torch.load(args.checkpoint, map_location=config.training.device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # 6. 异常检测
    print("\n" + "="*30 + " 异常检测 " + "="*30)
    detector = AnomalyDetector(model, config)
    
    # 在验证集上拟合阈值
    detector.fit_threshold(val_loader, method=args.threshold_method)
    
    # 在测试集上检测
    test_scores, test_health, test_timestamps = detector.detect_sequence(test_loader)
    
    print(f"检测到的异常数量: {sum(s > detector.threshold for s in test_scores)}/{len(test_scores)}")
    print(f"平均健康度: {np.mean(test_health):.2f}")
    
    # 7. 可视化
    if not args.no_visualization:
        print("\n" + "="*30 + " 生成可视化 " + "="*30)
        visualizer = Visualizer()
        
        # 训练历史
        if not args.skip_training:
            fig1 = visualizer.plot_training_history(
                trainer.history,
                save_path=config.output_dir / 'training_history.png'
            )
        
        # 异常检测结果
        fig2 = visualizer.plot_anomaly_detection(
            test_scores, test_health, test_timestamps,
            threshold=detector.threshold,
            save_path=config.output_dir / 'anomaly_detection.png'
        )
        
        # 重构结果（取一个批次）
        test_batch = next(iter(test_loader))
        with torch.no_grad():
            local = test_batch['local'].to(config.training.device)
            global_ctx = test_batch['global'].to(config.training.device)
            trend_features = test_batch['trend_features'].to(config.training.device)
            outputs = model(local, global_ctx, trend_features)
            
            original = test_batch['original'].numpy()
            reconstructed = outputs['reconstruction'].cpu().numpy()
            errors = np.abs(original.mean(axis=1) - reconstructed)
            
        fig3 = visualizer.plot_reconstruction(
            original, 
            np.expand_dims(reconstructed, 1).repeat(original.shape[1], axis=1),
            np.expand_dims(errors, 1).repeat(original.shape[1], axis=1),
            save_path=config.output_dir / 'reconstruction.html'
        )
    
    # 8. 保存结果
    print("\n" + "="*30 + " 保存结果 " + "="*30)
    
    # 保存模型
    if not args.skip_training:
        trainer.save_checkpoint('final')
    
    # 保存预处理器
    preprocessor.save_preprocessor(config.output_dir / 'preprocessor.pkl')
    
    # 保存检测器
    detector.save(config.output_dir / 'detector.pkl')
    
    # 保存配置
    config.save(config.output_dir / 'config.yaml')
    
    print("\n" + "="*50)
    print("处理完成！")
    print(f"所有结果已保存到: {config.output_dir}")
    print("="*50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='星载原子钟异常检测系统')
    
    # 数据参数
    parser.add_argument('--satellites', type=str, default='m11,m16',
                       help='要处理的卫星列表，用逗号分隔')
    parser.add_argument('--use_synthetic', action='store_true',
                       help='使用合成数据进行演示')
    
    # 训练参数
    parser.add_argument('--config', type=str, default=None,
                       help='配置文件路径')
    parser.add_argument('--epochs', type=int, default=None,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='批次大小')
    parser.add_argument('--lr', type=float, default=None,
                       help='学习率')
    
    # 模型参数
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='模型检查点路径')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    parser.add_argument('--skip_training', action='store_true',
                       help='跳过训练，直接进行推理')
    
    # 检测参数
    parser.add_argument('--threshold_method', type=str, default='percentile',
                       choices=['percentile', 'pot', 'kde'],
                       help='异常阈值计算方法')
    
    # 其他参数
    parser.add_argument('--no_visualization', action='store_true',
                       help='不生成可视化')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # 运行主程序
    main(args)