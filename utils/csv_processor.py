"""
utils/csv_processor.py
CSV数据处理器
"""

import os
import re
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import yaml

class CSVProcessor:
    """CSV数据处理器"""
    
    def __init__(self, config):
        self.config = config
        self.data_dir = Path(config.data.data_dir)
        self.metadata = self._load_metadata()
        
        # 传感器映射
        self.sensor_mapping = {
            'X11': [
                '氢钟A高压源电流-直-M017PI004',
                '氢钟A二次谐波幅度-直-M017PV002', 
                '氢钟A变容二极管电压-直-M017PV003',
                '氢钟A晶振压控电压-直-M017PV005',
                '氢钟A锁定指示-直-M017PV006'
            ],
            'X12': [
                '氢钟A电离泡光强-直-M018PV010',
                '氢钟A供电电压-直-M018PV009'
            ],
            'X16': ['氢钟A-热敏-M022RT011'],
            'X17': ['氢钟A腔温-直-M023PT008']
        }
        
        # 故障信息
        self.fault_info = self._load_fault_info()
    
    def _load_metadata(self) -> Dict:
        """加载元数据"""
        metadata_path = Path(self.config.data.metadata_dir) / 'metadata.yaml'
        if metadata_path.exists():
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        return {}
    
    def _load_fault_info(self) -> Dict:
        """加载故障信息"""
        fault_info = {
            'm11': {
                'fault_periods': [
                    ('2022-07-01', '2022-08-01', 'light_intensity_anomaly'),
                    ('2022-06-15', '2022-07-15', 'second_harmonic_anomaly')
                ],
                'description': '电离泡出氢口阻塞/氢瓶密封不严'
            },
            'm16': {
                'fault_periods': [
                    ('2022-12-01', '2023-01-01', 'ionization_failure')
                ],
                'description': '电离泡污染或振荡电路功率下降'
            }
        }
        return fault_info
    
    def parse_filename(self, filename: str) -> Optional[Dict]:
        """
        解析CSV文件名
        
        Args:
            filename: 文件名，如 'm11_0X11_20230913155641.csv'
            
        Returns:
            解析后的元信息字典
        """
        pattern = r'(m\d+)_0(X\d+)_(\d{14})\.csv'
        match = re.match(pattern, filename)
        
        if match:
            satellite = match.group(1)
            sensor_pack = match.group(2)
            timestamp_str = match.group(3)
            
            # 解析时间戳
            timestamp = datetime.strptime(timestamp_str, '%Y%m%d%H%M%S')
            
            return {
                'satellite': satellite,
                'sensor_pack': sensor_pack,
                'timestamp': timestamp,
                'sensors': self.sensor_mapping.get(sensor_pack, [])
            }
        return None
    
    def load_csv_file(self, filepath: Path) -> Tuple[pd.DataFrame, Dict]:
        """
        加载单个CSV文件
        
        Args:
            filepath: 文件路径
            
        Returns:
            数据DataFrame和元信息
        """
        # 尝试不同的编码
        encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
        df = None
        
        for encoding in encodings:
            try:
                df = pd.read_csv(filepath, encoding=encoding)
                break
            except:
                continue
        
        if df is None:
            raise ValueError(f"无法读取文件: {filepath}")
        
        # 解析文件名获取元信息
        metadata = self.parse_filename(filepath.name)
        
        # 标准化列名
        df.columns = [col.strip() for col in df.columns]
        
        # 添加元信息列
        if metadata:
            df['satellite'] = metadata['satellite']
            df['sensor_pack'] = metadata['sensor_pack']
            
        # 处理时间索引
        if '时间' in df.columns:
            df['timestamp'] = pd.to_datetime(df['时间'])
            df.set_index('timestamp', inplace=True)
        elif 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)
        else:
            # 根据文件名时间戳和采样率推断时间
            if metadata:
                end_time = metadata['timestamp']
                n_samples = len(df)
                time_index = pd.date_range(
                    end=end_time, 
                    periods=n_samples,
                    freq=f'{self.config.data.sampling_rate}S'
                )
                df.index = time_index
        
        return df, metadata
    
    def load_satellite_data(self, satellite: str) -> pd.DataFrame:
        """
        加载特定卫星的所有数据
        
        Args:
            satellite: 卫星编号，如 'm11'
            
        Returns:
            合并后的DataFrame
        """
        pattern = f"{satellite}_*.csv"
        files = list(self.data_dir.glob(pattern))
        
        if not files:
            raise FileNotFoundError(f"未找到卫星 {satellite} 的数据文件")
        
        all_data = []
        for filepath in sorted(files):
            try:
                df, metadata = self.load_csv_file(filepath)
                all_data.append(df)
                print(f"已加载: {filepath.name}")
            except Exception as e:
                print(f"加载失败 {filepath.name}: {e}")
        
        # 合并数据
        if all_data:
            combined_df = pd.concat(all_data, axis=0)
            combined_df.sort_index(inplace=True)
            
            # 去重
            combined_df = combined_df[~combined_df.index.duplicated(keep='last')]
            
            return combined_df
        else:
            raise ValueError(f"无法加载卫星 {satellite} 的任何数据")
    
    def align_multivariate_data(self, satellite: str) -> np.ndarray:
        """
        对齐多维遥测数据
        
        Args:
            satellite: 卫星编号
            
        Returns:
            对齐后的多维数组 [n_samples, n_sensors]
        """
        df = self.load_satellite_data(satellite)
        
        # 选择传感器列
        sensor_columns = []
        for sensors in self.sensor_mapping.values():
            for sensor in sensors:
                if sensor in df.columns:
                    sensor_columns.append(sensor)
        
        if not sensor_columns:
            # 使用所有数值列
            sensor_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # 提取数据
        data = df[sensor_columns].values
        
        # 插值处理缺失值
        data = pd.DataFrame(data).interpolate(method='linear').fillna(method='bfill').fillna(method='ffill').values
        
        return data
    
    def label_fault_periods(self, df: pd.DataFrame, satellite: str) -> pd.DataFrame:
        """
        标注故障时期
        
        Args:
            df: 数据DataFrame
            satellite: 卫星编号
            
        Returns:
            添加了故障标签的DataFrame
        """
        df['is_fault'] = 0
        df['fault_type'] = 'normal'
        
        if satellite in self.fault_info:
            for start_date, end_date, fault_type in self.fault_info[satellite]['fault_periods']:
                mask = (df.index >= pd.to_datetime(start_date)) & \
                       (df.index <= pd.to_datetime(end_date))
                df.loc[mask, 'is_fault'] = 1
                df.loc[mask, 'fault_type'] = fault_type
                
                # 标注亚健康期（故障前30天）
                pre_fault_start = pd.to_datetime(start_date) - timedelta(days=30)
                pre_fault_mask = (df.index >= pre_fault_start) & \
                                (df.index < pd.to_datetime(start_date))
                df.loc[pre_fault_mask, 'is_fault'] = 0.5
                df.loc[pre_fault_mask, 'fault_type'] = 'sub_health'
        
        return df
    
    def prepare_training_data(self, satellites: List[str]) -> Dict:
        """
        准备训练数据
        
        Args:
            satellites: 卫星列表
            
        Returns:
            包含训练、验证和测试数据的字典
        """
        all_data = {}
        
        for satellite in satellites:
            try:
                # 加载数据
                data = self.align_multivariate_data(satellite)
                
                # 加载DataFrame用于标签
                df = self.load_satellite_data(satellite)
                df = self.label_fault_periods(df, satellite)
                
                # 划分数据
                n_samples = len(data)
                
                # 根据是否有故障来划分
                if satellite in self.fault_info:
                    # 有故障的卫星：故障期作为测试集
                    fault_mask = df['is_fault'] > 0
                    normal_mask = df['is_fault'] == 0
                    
                    normal_data = data[normal_mask]
                    fault_data = data[fault_mask]
                    
                    # 正常数据的80%训练，20%验证
                    split_idx = int(len(normal_data) * 0.8)
                    train_data = normal_data[:split_idx]
                    val_data = normal_data[split_idx:]
                    test_data = fault_data
                else:
                    # 无故障的卫星：按时间划分
                    train_end = int(n_samples * 0.7)
                    val_end = int(n_samples * 0.85)
                    
                    train_data = data[:train_end]
                    val_data = data[train_end:val_end]
                    test_data = data[val_end:]
                
                all_data[satellite] = {
                    'train': train_data,
                    'val': val_data,
                    'test': test_data,
                    'labels': df[['is_fault', 'fault_type']]
                }
                
                print(f"卫星 {satellite} 数据准备完成:")
                print(f"  训练集: {len(train_data)} 样本")
                print(f"  验证集: {len(val_data)} 样本")
                print(f"  测试集: {len(test_data)} 样本")
                
            except Exception as e:
                print(f"处理卫星 {satellite} 失败: {e}")
        
        return all_data
    
    def save_processed_data(self, data: Dict, output_dir: str):
        """保存处理后的数据"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for satellite, datasets in data.items():
            satellite_dir = output_path / satellite
            satellite_dir.mkdir(exist_ok=True)
            
            for split_name, split_data in datasets.items():
                if isinstance(split_data, np.ndarray):
                    np.save(satellite_dir / f"{split_name}.npy", split_data)
                elif isinstance(split_data, pd.DataFrame):
                    split_data.to_csv(satellite_dir / f"{split_name}.csv")
        
        print(f"数据已保存到: {output_dir}")