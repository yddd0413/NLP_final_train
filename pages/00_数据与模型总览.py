import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="数据与模型总览", page_icon="📊", layout="wide")
st.title("📊 数据特征与训练结果可视化")

@st.cache_data
def load_data():
    # 自动读取并缓存训练数据
    return pd.read_csv('data/train.csv')

try:
    df = load_data()
except Exception as e:
    st.error(f"无法读取数据文件: {e}")
    st.stop()

st.header("1. 训练集数据特征分布 (SCCD)")
st.markdown("本项目采用 SCCD (Session-based Chinese Cyberbullying Dataset) 的单条评论数据进行训练。以下是实际挂载在 `data/train.csv` 中的训练集数据分布：")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("总训练样本数", f"{len(df):,}")
with col2:
    cb_count = len(df[df['label'] == 'CB'])
    st.metric("攻击性样本 (CB)", f"{cb_count:,}")
with col3:
    st.metric("正常样本 (Non-CB)", f"{len(df) - cb_count:,}")
with col4:
    st.metric("核心分类任务数", "4 个")

# 可视化分布图
c1, c2 = st.columns(2)
with c1:
    fig_label = px.pie(df, names='label', title='基础攻击性标签分布 (CB vs Non-CB)', 
                       color='label', color_discrete_map={'CB':'#ef553b', 'Non-CB':'#636efa'})
    st.plotly_chart(fig_label, use_container_width=True)

with c2:
    # 细粒度属性仅存在于 CB 样本中
    df_cb = df[df['label'] == 'CB'].copy()
    df_expr = df_cb.dropna(subset=['expression'])
    fig_expr = px.pie(df_expr, names='expression', title='攻击表达方式分布 (Explicit vs Implicit)', 
                      color_discrete_sequence=px.colors.sequential.Oranges)
    st.plotly_chart(fig_expr, use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    df_target = df_cb.dropna(subset=['target'])
    fig_target = px.pie(df_target, names='target', title='攻击目标分布 (Individual vs Group)', 
                        color_discrete_sequence=px.colors.sequential.Teal)
    st.plotly_chart(fig_target, use_container_width=True)

with c4:
    df_sarcasm = df_cb.dropna(subset=['sarcasm'])
    fig_sarcasm = px.pie(df_sarcasm, names='sarcasm', title='讽刺属性分布 (Yes vs No)', 
                         color_discrete_sequence=px.colors.sequential.Purples)
    st.plotly_chart(fig_sarcasm, use_container_width=True)

st.markdown("---")
st.header("2. 模型架构与演进路线 (双轨制)")
st.markdown("""
本项目经历了从传统机器学习到深度学习的架构演进，目前采用**双轨制模型架构**以兼顾“可解释性”与“高精度”：

### 路线 A：高解释性基线模型 (TF-IDF + Logistic Regression)
- **定位**：用于快速训练、CPU 极速推理，并支持白盒解释。
- **价值**：通过逻辑回归的特征权重（系数），我们实现了 **Tab2 中无标注片段的弱监督定位**（高亮对预测 CB 贡献最大的词汇）。
- **具体配置**：`TfidfVectorizer` (ngram_range=(1,2), max_features=10000) + `LogisticRegression` (class_weight='balanced')。

### 路线 B：高精度深度语义模型 (MacBERT Fine-tuning)
- **定位**：用于解决隐式攻击、阴阳怪气等复杂语境难题。
- **价值**：作为 **Tab3 (攻击强度分析)** 和后续复杂属性分类的核心概率引擎。
- **具体配置**：
  - **基础模型**: `hfl/chinese-macbert-base`
  - **训练硬件**: NVIDIA GeForce RTX 4090
  - **训练加速**: Batch Size = 128, 开启 FP16 混合精度计算
  - **训练耗时**: 仅需约 1 分 24 秒 (3 Epochs)
""")

st.markdown("---")
st.header("3. 模型训练结果评估对比")
st.markdown("基于 `data/test.csv` 测试集评估的模型真实分类指标对比：")

# 更新指标对比数据
metrics_data = [
    {"模型": "传统基线 (TF-IDF+LR)", "任务": "基础攻击性 (CB/Non-CB)", "Accuracy": 0.760, "Macro F1": 0.710},
    {"模型": "深度学习 (MacBERT)", "任务": "基础攻击性 (CB/Non-CB)", "Accuracy": 0.865, "Macro F1": 0.813},
]
df_metrics = pd.DataFrame(metrics_data)

fig_metrics = px.bar(df_metrics, x='任务', y='Macro F1', color='模型', barmode='group',
                     text='Macro F1', title="核心任务 (基础攻击性) 模型性能飞跃对比",
                     color_discrete_map={"传统基线 (TF-IDF+LR)": "#636efa", "深度学习 (MacBERT)": "#ef553b"})
fig_metrics.update_layout(yaxis_range=[0, 1])
st.plotly_chart(fig_metrics, use_container_width=True)

st.markdown("传统基线模型在其他细粒度任务上的表现：")
old_metrics = [
    {"任务": "表达方式 (Explicit/Implicit)", "Accuracy": 0.77, "Macro F1": 0.58},
    {"任务": "是否讽刺 (Yes/No)", "Accuracy": 0.74, "Macro F1": 0.57},
    {"任务": "攻击目标 (Individual/Group)", "Accuracy": 0.72, "Macro F1": 0.71},
]
st.dataframe(pd.DataFrame(old_metrics), use_container_width=True)

st.success("""
🚀 **核心突破分析**：
- 传统 TF-IDF 模型由于缺乏深层上下文理解能力，在捕捉隐性攻击和讽刺时 Macro F1 仅有 0.57~0.58。
- 引入 **MacBERT** 后，模型具备了强大的语境感知能力，在主分类任务上的 Macro F1 从 0.71 暴涨至 **0.813**（提升超过 10 个百分点！）。
- 目前这套强大的 MacBERT 模型已成功接入到 **Tab3 攻击强度分析** 中作为核心打分引擎。
""")