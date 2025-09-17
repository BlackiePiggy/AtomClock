"""
utils/data_preprocessing.py
数据预处理模块：包含去趋势、标准化、特征提取等功能
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from statsmodels.tsa.seasonal import STL
from scipy import signal
from sklearn.preprocessing import RobustScaler, StandardScaler
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """数据预处理器"""
    
    def __init__(self, config):
        self.config = config
        self.scalers = {}
        self.trend_models = {}
        self.statistics = {}
        
    def stl_decompose(self, data: np.ndarray, period: int = 288) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        STL时间序列分解
        
        Args:
            data: 输入数据 [n_samples, n_features]
            period: 季节性周期
            
        Returns:
            trend: 趋势成分
            seasonal: 季节性成分
            residual: 残差成分
        """
        n_samples, n_features = data.shape
        trend = np.zeros_like(data)
        seasonal = np.zeros_like(data)
        residual = np.zeros_like(data)
        
        for i in range(n_features):
            try:
                # STL分解
                stl = STL(data[:, i], period=period, robust=True)
                result = stl.fit()
                trend[:, i] = result.trend
                seasonal[:, i] = result.seasonal
                residual[:, i] = result.resid
            except Exception as e:
                print(f"STL分解失败于特征 {i}: {e}")
                # 备用方案：使用移动平均
                window = min(period, len(data) // 4)
                trend[:, i] = self._moving_average(data[:, i], window)
                residual[:, i] = data[:, i] - trend[:, i]
                seasonal[:, i] = 0
        
        return trend, seasonal, residual
    
    def _moving_average(self, x: np.ndarray, window: int) -> np.ndarray:
        """计算移动平均"""
        return pd.Series(x).rolling(
            window=window, center=True, min_periods=1
        ).mean().values
    
    def extract_trend_features(self, trend: np.ndarray) -> Dict[str, np.ndarray]:
        """
        提取趋势特征
        
        Args:
            trend: 趋势数据 [n_samples, n_features]
            
        Returns:
            包含多种趋势特征的字典
        """
        features = {}
        
        # 一阶导数（斜率）
        features['slope'] = np.gradient(trend, axis=0)
        
        # 二阶导数（加速度）
        features['acceleration'] = np.gradient(features['slope'], axis=0)
        
        # 曲率
        features['curvature'] = self._calculate_curvature(trend)
        
        # 滚动统计
        window = min(144, len(trend) // 10)
        features['rolling_mean'] = pd.DataFrame(trend).rolling(
            window=window, min_periods=1
        ).mean().values
        
        features['rolling_std'] = pd.DataFrame(trend).rolling(
            window=window, min_periods=1
        ).std().fillna(0).values
        
        # 变化率
        features['change_rate'] = np.zeros_like(trend)
        features['change_rate'][1:] = (trend[1:] - trend[:-1]) / (np.abs(trend[:-1]) + 1e-8)
        
        return features
    
    def _calculate_curvature(self, trend: np.ndarray) -> np.ndarray:
        """计算曲率"""
        dx = np.gradient(trend, axis=0)
        ddx = np.gradient(dx, axis=0)
        curvature = np.abs(ddx) / (1 + dx**2)**1.5
        return curvature
    
    def extract_frequency_features(self, data: np.ndarray, fs: float = 1.0) -> Dict[str, np.ndarray]:
        """
        提取频域特征
        
        Args:
            data: 输入数据
            fs: 采样频率
            
        Returns:
            频域特征字典
        """
        features = {}
        n_samples, n_features = data.shape
        
        # FFT分析
        for i in range(n_features):
            # 计算FFT
            fft_vals = np.fft.rfft(data[:, i])
            fft_freq = np.fft.rfftfreq(n_samples, d=1/fs)
            fft_mag = np.abs(fft_vals)
            
            # 主频率
            dominant_freq_idx = np.argmax(fft_mag[1:]) + 1  # 跳过DC分量
            features[f'dominant_freq_{i}'] = fft_freq[dominant_freq_idx]
            features[f'dominant_mag_{i}'] = fft_mag[dominant_freq_idx]
            
            # 频谱熵
            psd = fft_mag ** 2
            psd_norm = psd / psd.sum()
            features[f'spectral_entropy_{i}'] = -np.sum(psd_norm * np.log(psd_norm + 1e-10))
        
        return features
    
    def normalize_data(self, data: np.ndarray, method: str = 'robust', 
                      fit: bool = True, key: str = 'default') -> np.ndarray:
        """
        数据标准化
        
        Args:
            data: 输入数据
            method: 标准化方法 ('robust', 'standard', 'minmax')
            fit: 是否拟合scaler
            key: scaler的键名
            
        Returns:
            标准化后的数据
        """
        if method == 'robust':
            scaler = RobustScaler()
        elif method == 'standard':
            scaler = StandardScaler()
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        if fit:
            self.scalers[key] = scaler
            return scaler.fit_transform(data)
        else:
            if key in self.scalers:
                return self.scalers[key].transform(data)
            else:
                raise ValueError(f"Scaler with key '{key}' not found")
    
    def remove_outliers(self, data: np.ndarray, method: str = 'iqr', 
                       threshold: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        异常值处理
        
        Args:
            data: 输入数据
            method: 方法 ('iqr', 'zscore', 'isolation_forest')
            threshold: 阈值
            
        Returns:
            处理后的数据和异常值掩码
        """
        n_samples, n_features = data.shape
        outlier_mask = np.zeros(n_samples, dtype=bool)
        
        if method == 'iqr':
            for i in range(n_features):
                Q1 = np.percentile(data[:, i], 25)
                Q3 = np.percentile(data[:, i], 75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                feature_outliers = (data[:, i] < lower_bound) | (data[:, i] > upper_bound)
                outlier_mask |= feature_outliers
                
                # Winsorize
                data[:, i] = np.clip(data[:, i], lower_bound, upper_bound)
                
        elif method == 'zscore':
            z_scores = np.abs(signal.zscore(data, axis=0))
            outlier_mask = np.any(z_scores > threshold, axis=1)
            
            # 用中位数替换异常值
            for i in range(n_features):
                median_val = np.median(data[~outlier_mask, i])
                data[outlier_mask, i] = median_val
        
        return data, outlier_mask
    
    def create_sliding_windows(self, data: Dict[str, np.ndarray], 
                             window_size: int, step_size: int) -> List[Dict]:
        """
        创建滑动窗口
        
        Args:
            data: 包含多种数据的字典
            window_size: 窗口大小
            step_size: 步长
            
        Returns:
            窗口列表
        """
        windows = []
        n_samples = len(data['detrended'])
        
        for start_idx in range(0, n_samples - window_size, step_size):
            end_idx = start_idx + window_size
            
            window = {
                'start_idx': start_idx,
                'end_idx': end_idx
            }
            
            # 添加所有数据类型的窗口
            for key, value in data.items():
                if isinstance(value, np.ndarray):
                    if len(value) == n_samples:
                        window[key] = value[start_idx:end_idx]
                    elif len(value) > end_idx:
                        window[key] = value[start_idx:end_idx]
            
            windows.append(window)
        
        return windows
    
    def create_multiscale_windows(self, data: Dict[str, np.ndarray]) -> List[Dict]:
        """
        创建多尺度窗口
        
        Returns:
            包含局部和全局窗口的列表
        """
        windows = []
        n_samples = len(data['detrended'])
        
        local_window = self.config.data.window_size_local
        global_window = self.config.data.window_size_global
        step_size = self.config.data.step_size
        
        for start_idx in range(0, n_samples - local_window, step_size):
            end_idx = start_idx + local_window
            
            # 局部窗口（高频）
            window_local = data['detrended'][start_idx:end_idx]
            
            # 全局窗口（低频） - 下采样
            global_indices = np.linspace(
                start_idx, end_idx, global_window, dtype=int
            )
            window_global = data['trend'][global_indices] if 'trend' in data else None
            
            # 趋势特征
            if 'trend_features' in data:
                # 对趋势特征进行适当采样
                feat_indices = np.linspace(
                    start_idx, min(end_idx, len(data['trend_features'])-1), 
                    min(20, len(data['trend_features'][start_idx:end_idx])),
                    dtype=int
                )
                trend_features = {k: v[feat_indices] 
                                for k, v in data['trend_features'].items()
                                if isinstance(v, np.ndarray)}
            else:
                trend_features = None
            
            window = {
                'local': window_local,
                'global': window_global,
                'trend_features': trend_features,
                'timestamp': start_idx,
                'original': data['original'][start_idx:end_idx] if 'original' in data else None
            }
            
            windows.append(window)
        
        return windows
    
    def preprocess_pipeline(self, data: np.ndarray, 
                           is_training: bool = True) -> Dict[str, np.ndarray]:
        """
        完整的预处理流程
        
        Args:
            data: 原始数据
            is_training: 是否是训练模式
            
        Returns:
            预处理后的数据字典
        """
        print("开始数据预处理...")
        
        # 1. 异常值处理
        data_cleaned, outlier_mask = self.remove_outliers(data)
        print(f"检测到 {outlier_mask.sum()} 个异常值")
        
        # 2. STL分解
        trend, seasonal, residual = self.stl_decompose(data_cleaned)
        
        # 3. 去趋势数据
        detrended = seasonal + residual
        
        # 4. 标准化
        detrended_norm = self.normalize_data(detrended, method='robust', 
                                            fit=is_training, key='detrended')
        trend_norm = self.normalize_data(trend, method='robust', 
                                        fit=is_training, key='trend')
        
        # 5. 提取趋势特征
        trend_features = self.extract_trend_features(trend_norm)
        
        # 6. 提取频域特征（可选）
        # freq_features = self.extract_frequency_features(detrended_norm)
        
        # 7. 保存统计信息
        if is_training:
            self.statistics = {
                'mean_trend': np.mean(trend, axis=0),
                'std_trend': np.std(trend, axis=0),
                'mean_detrended': np.mean(detrended, axis=0),
                'std_detrended': np.std(detrended, axis=0),
                'outlier_ratio': outlier_mask.mean()
            }
        
        processed_data = {
            'original': data,
            'cleaned': data_cleaned,
            'trend': trend_norm,
            'seasonal': seasonal,
            'residual': residual,
            'detrended': detrended_norm,
            'trend_features': trend_features,
            'outlier_mask': outlier_mask
        }
        
        print("数据预处理完成")
        return processed_data
    
    def save_preprocessor(self, path: str):
        """保存预处理器状态"""
        import pickle
        state = {
            'scalers': self.scalers,
            'statistics': self.statistics,
            'config': self.config
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        print(f"预处理器已保存到: {path}")
    
    def load_preprocessor(self, path: str):
        """加载预处理器状态"""
        import pickle
        with open(path, 'rb') as f:
            state = pickle.load(f)
        self.scalers = state['scalers']
        self.statistics = state['statistics']
        self.config = state['config']
        print(f"预处理器已从 {path} 加载")