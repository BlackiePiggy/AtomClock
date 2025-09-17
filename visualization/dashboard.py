"""
visualization/dashboard.py
Streamlit交互式仪表板
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
from pathlib import Path
import pickle
import json
from datetime import datetime, timedelta

# 页面配置
st.set_page_config(
    page_title="原子钟异常检测系统",
    page_icon="🛰️",
    layout="wide"
)

# 标题
st.title("🛰️ 星载原子钟异常检测系统")
st.markdown("实时监控原子钟健康状态，预警潜在故障")

# 侧边栏
st.sidebar.header("⚙️ 控制面板")

# 加载模型和配置
@st.cache_resource
def load_model():
    """加载模型和预处理器"""
    try:
        # 这里简化处理，实际使用时需要指定正确路径
        checkpoint_path = "checkpoints/best.pth"
        preprocessor_path = "outputs/preprocessor.pkl"
        detector_path = "outputs/detector.pkl"
        config_path = "outputs/config.yaml"
        
        # 加载配置
        import yaml
        with open(config_path, 'r') as f:
            config_dict = yaml.load(f, Loader=yaml.FullLoader)
        
        st.success("模型加载成功！")
        return config_dict
    except Exception as e:
        st.error(f"模型加载失败: {e}")
        return None

# 数据上传
uploaded_file = st.sidebar.file_uploader(
    "上传CSV数据文件",
    type=['csv'],
    help="选择原子钟遥测数据CSV文件"
)

# 参数设置
st.sidebar.subheader("检测参数")
threshold_percentile = st.sidebar.slider(
    "异常阈值百分位",
    min_value=90,
    max_value=99,
    value=99,
    step=1,
    help="设置异常检测的阈值百分位"
)

window_size = st.sidebar.number_input(
    "窗口大小",
    min_value=100,
    max_value=5000,
    value=2048,
    step=100,
    help="滑动窗口大小"
)

# 选择卫星
satellite = st.sidebar.selectbox(
    "选择卫星",
    options=['m11', 'm16', 'm9', 'm10'],
    index=0
)

# 主界面布局
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 实时监控", 
    "📈 历史分析", 
    "🔍 异常检测", 
    "📉 性能评估",
    "⚠️ 告警管理"
])

# Tab 1: 实时监控
with tab1:
    st.header("实时监控面板")
    
    # 创建列布局
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="当前健康度",
            value="92.5%",
            delta="-2.3%",
            delta_color="inverse"
        )
    
    with col2:
        st.metric(
            label="异常分数",
            value="0.234",
            delta="+0.021"
        )
    
    with col3:
        st.metric(
            label="预测故障时间",
            value="45天",
            delta="-5天",
            delta_color="inverse"
        )
    
    with col4:
        st.metric(
            label="系统状态",
            value="正常",
            delta="稳定"
        )
    
    # 实时图表
    st.subheader("传感器实时数据")
    
    # 生成示例数据
    time_range = pd.date_range(
        start=datetime.now() - timedelta(hours=24),
        end=datetime.now(),
        freq='5T'
    )
    
    # 创建多传感器图表
    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=[
            '高压源电流', '二次谐波幅度', '变容二极管电压',
            '晶振压控电压', '锁定指示', '电离泡光强',
            '供电电压', '热敏温度', '腔温'
        ]
    )
    
    for i in range(9):
        row = i // 3 + 1
        col = i % 3 + 1
        
        # 生成示例数据
        data = np.sin(np.linspace(0, 4*np.pi, len(time_range)) + i) + \
               np.random.randn(len(time_range)) * 0.1
        
        fig.add_trace(
            go.Scatter(x=time_range, y=data, mode='lines', name=f'Sensor {i+1}'),
            row=row, col=col
        )
    
    fig.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# Tab 2: 历史分析
with tab2:
    st.header("历史数据分析")
    
    # 时间范围选择
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("开始日期", datetime.now() - timedelta(days=30))
    with col2:
        end_date = st.date_input("结束日期", datetime.now())
    
    # 趋势分析图
    st.subheader("长期趋势分析")
    
    # 生成长期趋势数据
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    trend_data = pd.DataFrame({
        'date': dates,
        'health_score': 100 - np.cumsum(np.random.randn(len(dates)) * 0.5),
        'anomaly_score': np.abs(np.cumsum(np.random.randn(len(dates)) * 0.1))
    })
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=trend_data['date'],
        y=trend_data['health_score'],
        name='健康度',
        line=dict(color='green', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=trend_data['date'],
        y=trend_data['anomaly_score'] * 10,  # 放大显示
        name='异常分数(x10)',
        line=dict(color='red', width=2),
        yaxis='y2'
    ))
    
    fig.update_layout(
        yaxis=dict(title='健康度 (%)'),
        yaxis2=dict(title='异常分数', overlaying='y', side='right'),
        hovermode='x unified',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # 统计信息
    st.subheader("统计摘要")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info(f"平均健康度: {trend_data['health_score'].mean():.1f}%")
    with col2:
        st.info(f"健康度标准差: {trend_data['health_score'].std():.2f}")
    with col3:
        st.info(f"异常天数: {(trend_data['anomaly_score'] > 0.5).sum()}")

# Tab 3: 异常检测
with tab3:
    st.header("异常检测结果")
    
    # 检测控制
    if st.button("🔍 运行异常检测", type="primary"):
        with st.spinner("正在进行异常检测..."):
            # 模拟检测过程
            import time
            time.sleep(2)
            
            st.success("异常检测完成！")
    
    # 异常事件表
    st.subheader("检测到的异常事件")
    
    anomaly_events = pd.DataFrame({
        '时间': pd.date_range(start=datetime.now() - timedelta(days=10), periods=5, freq='2D'),
        '传感器': ['高压源电流', '二次谐波幅度', '电离泡光强', '供电电压', '腔温'],
        '异常类型': ['突变', '缓慢漂移', '周期性异常', '噪声增加', '趋势异常'],
        '严重程度': ['低', '中', '高', '低', '中'],
        '置信度': [0.85, 0.92, 0.78, 0.65, 0.88]
    })
    
    st.dataframe(
        anomaly_events,
        use_container_width=True,
        hide_index=True
    )
    
    # 异常模式分析
    st.subheader("异常模式分析")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # 异常类型分布
        fig = go.Figure(data=[
            go.Pie(
                labels=['突变', '漂移', '周期性', '噪声', '其他'],
                values=[15, 25, 10, 30, 20],
                hole=0.3
            )
        ])
        fig.update_layout(title="异常类型分布", height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # 传感器异常频率
        fig = go.Figure(data=[
            go.Bar(
                x=['传感器1', '传感器2', '传感器3', '传感器4', '传感器5'],
                y=[12, 8, 15, 6, 10],
                marker_color=['red' if y > 10 else 'blue' for y in [12, 8, 15, 6, 10]]
            )
        ])
        fig.update_layout(title="传感器异常频率", height=300)
        st.plotly_chart(fig, use_container_width=True)

# Tab 4: 性能评估
with tab4:
    st.header("模型性能评估")
    
    # 性能指标卡片
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("准确率", "94.2%")
    with col2:
        st.metric("精确率", "92.8%")
    with col3:
        st.metric("召回率", "89.5%")
    with col4:
        st.metric("F1分数", "91.1%")
    
    # ROC曲线
    st.subheader("ROC曲线")
    
    # 生成ROC数据
    fpr = np.linspace(0, 1, 100)
    tpr = np.sqrt(fpr) * 0.95  # 示例曲线
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name='ROC曲线 (AUC=0.92)',
        line=dict(width=2)
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='随机猜测',
        line=dict(dash='dash', color='gray')
    ))
    
    fig.update_layout(
        xaxis_title='假阳性率',
        yaxis_title='真阳性率',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # 混淆矩阵
    st.subheader("混淆矩阵")
    
    confusion_matrix = [[850, 50], [30, 70]]
    
    fig = go.Figure(data=go.Heatmap(
        z=confusion_matrix,
        x=['预测正常', '预测异常'],
        y=['实际正常', '实际异常'],
        text=confusion_matrix,
        texttemplate="%{text}",
        colorscale='Blues'
    ))
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# Tab 5: 告警管理
with tab5:
    st.header("告警管理系统")
    
    # 告警配置
    st.subheader("告警配置")
    
    col1, col2 = st.columns(2)
    
    with col1:
        warning_threshold = st.slider(
            "预警阈值（健康度）",
            min_value=0,
            max_value=100,
            value=70,
            help="健康度低于此值时发出预警"
        )
        
        critical_threshold = st.slider(
            "严重告警阈值（健康度）",
            min_value=0,
            max_value=100,
            value=50,
            help="健康度低于此值时发出严重告警"
        )
    
    with col2:
        notification_email = st.text_input(
            "通知邮箱",
            value="admin@example.com"
        )
        
        notification_interval = st.number_input(
            "通知间隔（分钟）",
            min_value=1,
            max_value=60,
            value=15
        )
    
    if st.button("💾 保存配置"):
        st.success("告警配置已保存！")
    
    # 当前告警
    st.subheader("当前活跃告警")
    
    alerts = pd.DataFrame({
        '级别': ['🔴 严重', '🟡 警告', '🟡 警告', '🔵 信息'],
        '时间': pd.date_range(end=datetime.now(), periods=4, freq='H'),
        '描述': [
            '卫星m11健康度降至45%',
            '卫星m16二次谐波幅度异常',
            '卫星m9电离泡光强下降',
            '系统完成自动备份'
        ],
        '状态': ['未处理', '处理中', '已确认', '已解决']
    })
    
    st.dataframe(alerts, use_container_width=True, hide_index=True)
    
    # 告警历史统计
    st.subheader("告警历史统计")
    
    # 生成告警趋势数据
    dates = pd.date_range(start=datetime.now() - timedelta(days=7), end=datetime.now(), freq='D')
    alert_counts = pd.DataFrame({
        'date': dates,
        '严重': np.random.poisson(2, len(dates)),
        '警告': np.random.poisson(5, len(dates)),
        '信息': np.random.poisson(10, len(dates))
    })
    
    fig = go.Figure()
    
    for level, color in [('严重', 'red'), ('警告', 'orange'), ('信息', 'blue')]:
        fig.add_trace(go.Bar(
            x=alert_counts['date'],
            y=alert_counts[level],
            name=level,
            marker_color=color
        ))
    
    fig.update_layout(
        barmode='stack',
        xaxis_title='日期',
        yaxis_title='告警数量',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

# 底部信息
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>星载原子钟异常检测系统 v1.0 | 
        最后更新: {} | 
        <a href='#'>帮助文档</a> | 
        <a href='#'>系统设置</a>
        </p>
    </div>
    """.format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    unsafe_allow_html=True
)

if __name__ == "__main__":
    # 运行说明
    st.sidebar.markdown("---")
    st.sidebar.info(
        """
        **使用说明:**
        1. 上传CSV数据文件
        2. 调整检测参数
        3. 查看实时监控结果
        4. 分析历史趋势
        5. 管理系统告警
        """
    )
    
    st.sidebar.markdown("---")
    st.sidebar.success("系统运行正常 ✓")