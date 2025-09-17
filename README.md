

"""
README.md
项目说明文档
"""

# 星载原子钟异常检测系统

## 项目概述

本项目实现了一个基于深度学习的星载原子钟健康监测与异常检测系统。系统采用自监督学习方法，通过大量正常数据训练模型，实现对原子钟亚健康状态的早期检测和故障预警。

## 主要特性

- **多尺度时序分析**：结合TCN和Transformer处理不同时间尺度的特征
- **自监督学习**：无需大量标注数据，利用重构误差进行异常检测
- **跨卫星适应**：通过FiLM条件化层实现不同卫星间的知识迁移
- **实时检测**：支持流式数据的在线异常检测
- **可解释性**：提供特征重要性分析和异常贡献度分解

## 项目结构

```
项目目录结构：

atomic_clock_anomaly_detection/
│
├── config/
│   ├── __init__.py
│   └── config.py              # 配置参数
│
├── data/
│   ├── raw/                   # 原始CSV数据
│   ├── processed/             # 处理后的数据
│   └── metadata/              # 元数据和故障报告
│
├── models/
│   ├── __init__.py
│   ├── tcn.py                 # TCN模块
│   ├── transformer.py         # Transformer模块
│   └── detector.py            # 主模型
│
├── utils/
│   ├── __init__.py
│   ├── data_preprocessing.py  # 数据预处理
│   ├── dataset.py             # 数据集类
│   ├── csv_processor.py       # CSV处理
│   └── metrics.py             # 评估指标
│
├── training/
│   ├── __init__.py
│   ├── trainer.py             # 训练器
│   └── anomaly_detector.py    # 异常检测器
│
├── visualization/
│   ├── __init__.py
│   └── visualizer.py          # 可视化工具
│
├── scripts/
│   ├── train.py               # 训练脚本
│   ├── inference.py           # 推理脚本
│   └── evaluate.py            # 评估脚本
│
├── notebooks/
│   └── analysis.ipynb         # 数据分析notebook
│
├── requirements.txt           # 依赖包
├── README.md                 # 项目说明
└── main.py                   # 主程序入口
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 使用合成数据测试

```bash
python main.py --use_synthetic --epochs 50
```

### 2. 使用真实CSV数据

```bash
python main.py --satellites m11,m16 --epochs 100
```

### 3. 推理检测

```bash
python scripts/inference.py --mode batch --input data/raw --output outputs/results
```

## 数据格式

输入CSV文件命名格式：`{卫星号}_0{传感器包}_{时间戳}.csv`

示例：`m11_0X11_20230913155641.csv`

## 配置说明

主要配置参数在 `config/config.py` 中定义：

- `window_size_local`: 局部窗口大小（默认2048）
- `window_size_global`: 全局窗口大小（默认288）
- `mask_ratio`: 掩码比例（默认0.3）
- `threshold_percentile`: 异常阈值百分位（默认99）

## 训练流程

1. **数据预处理**：STL分解、去趋势、标准化
2. **特征提取**：趋势特征、频域特征
3. **模型训练**：自监督重构 + 预测任务
4. **阈值拟合**：基于正常数据的统计分布
5. **异常检测**：重构误差 + 健康度评分

## 评估指标

- **重构误差**：MAE、MSE
- **检测性能**：精确率、召回率、F1分数
- **预警能力**：平均预警提前时间（EWT）
- **健康度**：0-100分的健康评分

## 可视化

系统提供多种可视化功能：

- 训练历史曲线
- 重构对比图
- 异常分数时序图
- 健康度监控图
- 交互式仪表板

## 注意事项

1. 确保CSV数据格式正确
2. 训练前检查GPU可用性
3. 根据数据量调整批次大小
4. 定期保存检查点

## 故障诊断

常见问题解决：

- **内存不足**：减小batch_size或window_size
- **训练不收敛**：调整学习率或使用预训练
- **检测效果差**：调整阈值百分位或增加训练数据

## 联系方式

如有问题，请提交Issue或联系项目维护者。

## 许可证

MIT License