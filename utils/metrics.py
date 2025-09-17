"""
utils/metrics.py
评估指标计算模块
"""

import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from scipy.stats import pearsonr, spearmanr
from typing import Dict, List, Tuple, Optional

class MetricsCalculator:
    """指标计算器"""
    
    @staticmethod
    def calculate_classification_metrics(y_true: np.ndarray, 
                                        y_pred: np.ndarray,
                                        y_score: Optional[np.ndarray] = None) -> Dict:
        """
        计算分类指标
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            y_score: 预测分数（可选）
            
        Returns:
            指标字典
        """
        metrics = {}
        
        # 基础指标
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average='binary'
        )
        
        metrics['precision'] = float(precision)
        metrics['recall'] = float(recall)
        metrics['f1'] = float(f1)
        metrics['support'] = int(support)
        
        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # 计算TN, FP, FN, TP
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics['true_negatives'] = int(tn)
            metrics['false_positives'] = int(fp)
            metrics['false_negatives'] = int(fn)
            metrics['true_positives'] = int(tp)
            
            # 特异性
            metrics['specificity'] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            
            # 准确率
            metrics['accuracy'] = float((tp + tn) / (tp + tn + fp + fn))
        
        # ROC-AUC和PR-AUC（如果提供了分数）
        if y_score is not None:
            try:
                metrics['roc_auc'] = float(roc_auc_score(y_true, y_score))
                metrics['pr_auc'] = float(average_precision_score(y_true, y_score))
            except:
                metrics['roc_auc'] = None
                metrics['pr_auc'] = None
        
        return metrics
    
    @staticmethod
    def calculate_regression_metrics(y_true: np.ndarray, 
                                    y_pred: np.ndarray) -> Dict:
        """
        计算回归指标
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            
        Returns:
            指标字典
        """
        metrics = {}
        
        # MAE
        metrics['mae'] = float(np.mean(np.abs(y_true - y_pred)))
        
        # MSE
        metrics['mse'] = float(np.mean((y_true - y_pred) ** 2))
        
        # RMSE
        metrics['rmse'] = float(np.sqrt(metrics['mse']))
        
        # MAPE（避免除零）
        mask = y_true != 0
        if np.any(mask):
            metrics['mape'] = float(
                np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            )
        else:
            metrics['mape'] = None
        
        # R²分数
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        metrics['r2'] = float(1 - (ss_res / ss_tot)) if ss_tot != 0 else 0.0
        
        # 相关系数
        if len(y_true) > 1:
            pearson_corr, pearson_p = pearsonr(y_true, y_pred)
            spearman_corr, spearman_p = spearmanr(y_true, y_pred)
            
            metrics['pearson_correlation'] = float(pearson_corr)
            metrics['pearson_pvalue'] = float(pearson_p)
            metrics['spearman_correlation'] = float(spearman_corr)
            metrics['spearman_pvalue'] = float(spearman_p)
        
        return metrics
    
    @staticmethod
    def calculate_time_series_metrics(y_true: np.ndarray,
                                     y_pred: np.ndarray,
                                     timestamps: Optional[np.ndarray] = None) -> Dict:
        """
        计算时间序列特定指标
        
        Args:
            y_true: 真实值序列
            y_pred: 预测值序列
            timestamps: 时间戳（可选）
            
        Returns:
            指标字典
        """
        metrics = {}
        
        # 方向准确率（预测趋势方向的准确性）
        true_diff = np.diff(y_true)
        pred_diff = np.diff(y_pred)
        direction_accuracy = np.mean(
            np.sign(true_diff) == np.sign(pred_diff)
        )
        metrics['direction_accuracy'] = float(direction_accuracy)
        
        # 动态时间扭曲距离（DTW）
        try:
            from dtaidistance import dtw
            dtw_distance = dtw.distance(y_true, y_pred)
            metrics['dtw_distance'] = float(dtw_distance)
        except ImportError:
            metrics['dtw_distance'] = None
        
        # 峰值检测指标
        true_peaks = self._find_peaks(y_true)
        pred_peaks = self._find_peaks(y_pred)
        
        if len(true_peaks) > 0:
            # 峰值召回率
            detected_peaks = sum(
                1 for tp in true_peaks 
                if any(abs(tp - pp) <= 5 for pp in pred_peaks)
            )
            metrics['peak_recall'] = float(detected_peaks / len(true_peaks))
        
        if len(pred_peaks) > 0:
            # 峰值精确率
            correct_peaks = sum(
                1 for pp in pred_peaks 
                if any(abs(pp - tp) <= 5 for tp in true_peaks)
            )
            metrics['peak_precision'] = float(correct_peaks / len(pred_peaks))
        
        return metrics
    
    @staticmethod
    def _find_peaks(signal: np.ndarray, prominence: float = 0.1) -> np.ndarray:
        """查找信号峰值"""
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(signal, prominence=prominence * np.std(signal))
        return peaks
    
    @staticmethod
    def calculate_anomaly_metrics(scores: np.ndarray,
                                 threshold: float,
                                 labels: Optional[np.ndarray] = None) -> Dict:
        """
        计算异常检测特定指标
        
        Args:
            scores: 异常分数
            threshold: 阈值
            labels: 真实异常标签（可选）
            
        Returns:
            指标字典
        """
        metrics = {}
        
        # 基础统计
        metrics['mean_score'] = float(np.mean(scores))
        metrics['std_score'] = float(np.std(scores))
        metrics['median_score'] = float(np.median(scores))
        metrics['min_score'] = float(np.min(scores))
        metrics['max_score'] = float(np.max(scores))
        
        # 异常比例
        predictions = scores > threshold
        metrics['anomaly_ratio'] = float(np.mean(predictions))
        
        if labels is not None:
            # 计算分类指标
            clf_metrics = MetricsCalculator.calculate_classification_metrics(
                labels, predictions, scores
            )
            metrics.update(clf_metrics)
            
            # 计算不同阈值下的性能
            thresholds = np.percentile(scores, [90, 95, 99, 99.5, 99.9])
            for p, t in zip([90, 95, 99, 99.5, 99.9], thresholds):
                preds_at_t = scores > t
                prec = np.mean(labels[preds_at_t]) if np.any(preds_at_t) else 0
                metrics[f'precision_at_{p}th_percentile'] = float(prec)
        
        return metrics
    
    @staticmethod
    def calculate_early_warning_metrics(predictions: np.ndarray,
                                       labels: np.ndarray,
                                       timestamps: Optional[np.ndarray] = None) -> Dict:
        """
        计算早期预警指标
        
        Args:
            predictions: 预测序列
            labels: 真实标签序列
            timestamps: 时间戳（可选）
            
        Returns:
            指标字典
        """
        metrics = {}
        
        # 找到所有异常事件
        anomaly_starts = []
        in_anomaly = False
        
        for i in range(len(labels)):
            if labels[i] == 1 and not in_anomaly:
                anomaly_starts.append(i)
                in_anomaly = True
            elif labels[i] == 0 and in_anomaly:
                in_anomaly = False
        
        if len(anomaly_starts) > 0:
            # 计算每个异常事件的预警时间
            warning_times = []
            
            for start in anomaly_starts:
                # 找到该异常前的第一个预测
                for j in range(start - 1, -1, -1):
                    if predictions[j] == 1:
                        warning_time = start - j
                        warning_times.append(warning_time)
                        break
            
            if warning_times:
                metrics['mean_warning_time'] = float(np.mean(warning_times))
                metrics['median_warning_time'] = float(np.median(warning_times))
                metrics['min_warning_time'] = float(np.min(warning_times))
                metrics['max_warning_time'] = float(np.max(warning_times))
                metrics['detection_rate'] = float(len(warning_times) / len(anomaly_starts))
            else:
                metrics['detection_rate'] = 0.0
        
        # 误报率（在正常期间的报警）
        normal_mask = labels == 0
        if np.any(normal_mask):
            metrics['false_alarm_rate'] = float(np.mean(predictions[normal_mask]))
        
        return metrics