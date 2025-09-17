
"""
scripts/inference.py
推理脚本：用于实时检测
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
import argparse
import pickle

def load_model_and_preprocessor(checkpoint_path, preprocessor_path, config_path):
    """加载模型和预处理器"""
    from config.config import Config
    from models.detector import AtomicClockAnomalyDetector
    from utils.data_preprocessing import DataPreprocessor
    
    # 加载配置
    config = Config.load(config_path)
    
    # 加载模型
    model = AtomicClockAnomalyDetector(config)
    checkpoint = torch.load(checkpoint_path, map_location=config.training.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 加载预处理器
    with open(preprocessor_path, 'rb') as f:
        preprocessor_state = pickle.load(f)
    
    preprocessor = DataPreprocessor(config)
    preprocessor.scalers = preprocessor_state['scalers']
    preprocessor.statistics = preprocessor_state['statistics']
    
    return model, preprocessor, config

def real_time_detection(data_stream, model, preprocessor, detector, config):
    """
    实时检测函数
    
    Args:
        data_stream: 输入数据流（可以是文件路径或实时数据）
        model: 训练好的模型
        preprocessor: 数据预处理器
        detector: 异常检测器
        config: 配置
    """
    from utils.dataset import AtomicClockDataset
    from torch.utils.data import DataLoader
    
    # 预处理数据
    if isinstance(data_stream, str):
        # 从文件加载
        data = pd.read_csv(data_stream).values
    else:
        data = data_stream
    
    # 预处理
    processed_data = preprocessor.preprocess_pipeline(data, is_training=False)
    windows = preprocessor.create_multiscale_windows(processed_data)
    
    # 创建数据集
    dataset = AtomicClockDataset(windows, config, is_training=False)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    # 检测
    results = []
    for batch in dataloader:
        detection_result = detector.detect(batch)
        
        result = {
            'timestamp': batch['timestamp'].item(),
            'anomaly_score': detection_result['anomaly_scores'][0],
            'is_anomaly': detection_result['is_anomaly'][0],
            'health_score': detection_result['health_scores'][0],
            'confidence': detection_result['confidence'][0]
        }
        
        results.append(result)
        
        # 实时输出
        if result['is_anomaly']:
            print(f"⚠️ 异常检测! 时间: {result['timestamp']}, "
                  f"分数: {result['anomaly_score']:.4f}, "
                  f"健康度: {result['health_score']:.1f}%")
    
    return results

def batch_inference(input_dir, output_dir, model_path, preprocessor_path, config_path):
    """批量推理"""
    from training.anomaly_detector import AnomalyDetector
    
    # 加载模型和预处理器
    model, preprocessor, config = load_model_and_preprocessor(
        model_path, preprocessor_path, config_path
    )
    
    # 加载检测器
    detector = AnomalyDetector(model, config)
    with open(Path(model_path).parent / 'detector.pkl', 'rb') as f:
        detector_state = pickle.load(f)
    detector.threshold = detector_state['threshold']
    detector.statistics = detector_state['statistics']
    
    # 处理所有CSV文件
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for csv_file in input_path.glob('*.csv'):
        print(f"处理文件: {csv_file}")
        
        # 检测
        results = real_time_detection(str(csv_file), model, preprocessor, detector, config)
        
        # 保存结果
        results_df = pd.DataFrame(results)
        output_file = output_path / f"{csv_file.stem}_results.csv"
        results_df.to_csv(output_file, index=False)
        
        # 统计
        n_anomalies = sum(r['is_anomaly'] for r in results)
        avg_health = np.mean([r['health_score'] for r in results])
        
        print(f"  检测完成: {n_anomalies}/{len(results)} 个异常")
        print(f"  平均健康度: {avg_health:.1f}%")
        print(f"  结果已保存: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='原子钟异常检测推理')
    
    parser.add_argument('--mode', type=str, choices=['realtime', 'batch'], 
                       default='batch', help='推理模式')
    parser.add_argument('--input', type=str, required=True,
                       help='输入数据路径（文件或目录）')
    parser.add_argument('--output', type=str, default='outputs/inference',
                       help='输出目录')
    parser.add_argument('--model', type=str, default='checkpoints/best.pth',
                       help='模型路径')
    parser.add_argument('--preprocessor', type=str, default='outputs/preprocessor.pkl',
                       help='预处理器路径')
    parser.add_argument('--config', type=str, default='outputs/config.yaml',
                       help='配置文件路径')
    
    args = parser.parse_args()
    
    if args.mode == 'batch':
        batch_inference(args.input, args.output, args.model, 
                       args.preprocessor, args.config)
    else:
        # 实时模式
        from training.anomaly_detector import AnomalyDetector
        
        model, preprocessor, config = load_model_and_preprocessor(
            args.model, args.preprocessor, args.config
        )
        
        detector = AnomalyDetector(model, config)
        with open(Path(args.model).parent / 'detector.pkl', 'rb') as f:
            detector_state = pickle.load(f)
        detector.threshold = detector_state['threshold']
        detector.statistics = detector_state['statistics']
        
        results = real_time_detection(args.input, model, preprocessor, detector, config)
        
        # 保存结果
        output_path = Path(args.output)
        output_path.mkdir(parents=True, exist_ok=True)
        results_df = pd.DataFrame(results)
        results_df.to_csv(output_path / 'realtime_results.csv', index=False)

if __name__ == "__main__":
    main()

