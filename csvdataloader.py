"""
CSV数据处理和故障分析扩展模块
专门用于处理实际的星载原子钟CSV数据
"""

import os
import re
import numpy as np
import pandas as pd
import torch
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import yaml
import warnings
warnings.filterwarnings('ignore')

# ========================= CSV数据加载器 =========================
class CSVDataLoader:
    """专门处理星载原子钟CSV数据的加载器"""
    
    def __init__(self, data_dir='data/raw'):
        self.data_dir = Path(data_dir)
        self.metadata = {
            'satellites': {},
            'sensors': {},
            'faults': []
        }
        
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
            'X16': [
                '氢钟A-热敏-M022RT011'
            ],
            'X17': [
                '氢钟A腔温-直-M023PT008'
            ]
        }
        
    def parse_filename(self, filename):
        """解析文件名获取元信息"""
        # 示例: m11_0X11_20230913155641.csv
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
    
    def load_csv_file(self, filepath):
        """加载单个CSV文件"""
        try:
            # 尝试不同的编码
            for encoding in ['utf-8', 'gbk', 'gb2312', 'latin1']:
                try:
                    df = pd.read_csv(filepath, encoding=encoding)
                    break
                except:
                    continue
            
            # 解析文件名
            metadata = self.parse_filename(filepath.name)
            
            # 标准化列名
            df.columns = [col.strip() for col in df.columns]
            
            # 添加元信息列
            if metadata:
                df['satellite'] = metadata['satellite']
                df['sensor_pack']