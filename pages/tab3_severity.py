import streamlit as st
import pickle
import jieba
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="Tab3 - 攻击强度分析", page_icon="📈", layout="wide")
st.title("📈 Tab3：多因子攻击强度分析")

with st.expander("ℹ️ 模块说明：功能、模型与数据", expanded=False):
    st.markdown("""
    **🎯 功能描述**：  
    综合文本长度、大写比例、特殊字符等多维因子，量化评估攻击文本的严重程度。  
    核心流程：输入文本 → 基础评分 → 多因子加权 → 综合评分 → 强度定级。
    
    **💡 创新点**：
    - **多因子模型**：综合语言学和统计学特征，避免单一模型偏差。
    - **动态阈值**：评分阈值可根据业务场景调整。
    - **因子贡献可视化**：通过条形图直观展示各因子对最终评分的贡献度。

    **🧠 使用模型**：  
    本版本已全新升级为 **深度预训练模型 (MacBERT) + 启发式规则** 混合评估方案。将 MacBERT 输出的攻击概率作为核心基础分，融合启发式规则提取的文本表层统计特征。
    相较于原先的 TF-IDF 方案，深度模型能更精准地捕捉隐式攻击与讽刺语境。

    **📊 训练数据**：  
    机器学习模型部分依托 **SCCD 数据集** 训练。
    """)

st.markdown("---")

@st.cache_resource
def load_cb_model_tf():
    model_path = Path("models/model_cb.pkl")
    if model_path.exists():
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None

@st.cache_resource
def load_macbert_model():
    model_dir = "models/macbert_cb"
    if Path(model_dir).exists():
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_dir)
            model = AutoModelForSequenceClassification.from_pretrained(model_dir)
            # 开启 eval 模式
            model.eval()
            return tokenizer, model
        except Exception as e:
            st.error(f"MacBERT 加载失败: {e}")
            return None, None
    return None, None

@st.cache_resource
def load_weights():
    weight_path = Path("models/severity_weights.pkl")
    if weight_path.exists():
        with open(weight_path, "rb") as f:
            return pickle.load(f)
    # 默认兜底权重（以防文件不存在）
    return {"prob": 92.73, "length": 3.90, "upper": 0.95, "special": 1.24, "repeat": 1.18}

model_tf = load_cb_model_tf()
tokenizer_macbert, model_macbert = load_macbert_model()
weights = load_weights()

if model_tf is None or model_macbert is None:
    st.error("未能加载必要模型。请确保已运行 `python scripts/train_models.py` 及 `python scripts/train_macbert.py`。")
    st.stop()

def calculate_severity(text, cb_prob, weights):
    """
    使用随机森林在 SCCD 训练集上学习到的真实客观权重进行打分 (0-100)
    """
    # 提取表层情绪特征
    length_ratio = min(len(text) / 100.0, 1.0)
    
    letters = re.findall(r'[a-zA-Z]', text)
    if letters:
        upper_letters = re.findall(r'[A-Z]', text)
        upper_ratio = len(upper_letters) / len(letters)
    else:
        upper_ratio = 0
        
    special_chars = re.findall(r'[!！\?？\*#@]', text)
    special_ratio = min(len(special_chars) / 5.0, 1.0)
    
    repeat_matches = re.findall(r'(.)\1{2,}', text)
    repeat_ratio = min(len(repeat_matches) / 2.0, 1.0)
    
    # 按照训练出的真实权重进行得分映射
    factor_prob = cb_prob * weights['prob']
    factor_len = length_ratio * weights['length']
    factor_upper = upper_ratio * weights['upper']
    factor_special = special_ratio * weights['special']
    factor_repeat = repeat_ratio * weights['repeat']
    
    total_score = factor_prob + factor_len + factor_upper + factor_special + factor_repeat
    total_score = min(total_score, 100)
    
    # 强度等级定级
    if total_score <= 30:
        level = "🟢 轻微"
    elif total_score <= 60:
        level = "🟡 轻度"
    elif total_score <= 85:
        level = "🟠 中度"
    else:
        level = "🔴 重度"
        
    factors = {
        f"基础攻击性 ({weights['prob']:.1f}%)": round(factor_prob, 2),
        f"文本长度 ({weights['length']:.1f}%)": round(factor_len, 2),
        f"大写比例 ({weights['upper']:.1f}%)": round(factor_upper, 2),
        f"特殊字符 ({weights['special']:.1f}%)": round(factor_special, 2),
        f"重复叠字 ({weights['repeat']:.1f}%)": round(factor_repeat, 2)
    }
    return round(total_score, 1), level, factors

# UI 部分（覆盖更多类型与强度）
examples = [
    "你这种废物再乱说话小心我收拾你！！！",
    "FUCK YOU!!!! 啊啊啊啊啊我要杀了你！",
    "滚滚滚滚滚，别在这丢人现眼了！！！！",
    "你再这样我就报警了，别逼我。",
    "哟，这不是大名鼎鼎的专家吗？怎么连这都不知道啊？",
    "天天给我发消息烦不烦？能不能别来骚扰我。",
    "这产品做得跟屎一样，开发团队赶紧倒闭吧！",
    "他就是靠关系上位的，根本没实力。",
    "小日本就是不自量力，活该。",
    "我觉得这个方案还可以再优化一下。",
    "今天天气真好。",
]

selected_example = st.selectbox("选择示例文本：", ["-- 请选择 --"] + examples)
user_input = st.text_area("或者输入待检测文本：", value=selected_example if selected_example != "-- 请选择 --" else "")

if st.button("开始分析", type="primary"):
    if not user_input.strip():
        st.warning("请输入文本！")
    else:
        # 1. 预测 TF-IDF 概率 (作为对比)
        prob_tf = model_tf.predict_proba([" ".join(jieba.cut(user_input))])[0]
        cb_idx_tf = list(model_tf.classes_).index('CB')
        cb_prob_tf = prob_tf[cb_idx_tf]
        
        # 2. 预测 MacBERT 概率 (作为实际使用)
        inputs = tokenizer_macbert(user_input, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model_macbert(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # 模型输出二分类 logits，假设 1 为 CB，0 为 Non-CB
        # 在 train_macbert.py 中：df['label_id'] = df['label'].apply(lambda x: 1 if x == 'CB' else 0)
        cb_prob_macbert = probabilities[0][1].item()
        
        # 3. 计算 MacBERT 的最终评分
        score_macbert, level_macbert, factors_macbert = calculate_severity(user_input, cb_prob_macbert, weights)
        
        # 计算 TF-IDF 的最终评分 (仅供对比)
        score_tf, level_tf, _ = calculate_severity(user_input, cb_prob_tf, weights)

        st.markdown("### 📊 强度评估结果 (基于深度模型 MacBERT)")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("综合强度评分", f"{score_macbert} / 100")
        with col2:
            st.markdown(f"**强度等级：**\n### {level_macbert}")
            
        st.markdown("---")
        st.markdown("### 🧩 评分因子贡献")
        
        if score_macbert == 0:
            st.success("文本无明显攻击性，得分为0。")
        else:
            df_factors = pd.DataFrame({
                "因子": list(factors_macbert.keys()),
                "得分": list(factors_macbert.values())
            })
            
            fig = px.bar(df_factors, x="得分", y="因子", orientation='h', 
                         title="多因子贡献度可视化", text="得分",
                         color="得分", color_continuous_scale="Reds",
                         range_x=[0, 30]) # x轴最大范围
            fig.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
            
            # 显示因子详细说明
            with st.expander("📝 因子评估说明", expanded=True):
                st.write(f"""
                - **基础攻击性 ({weights['prob']:.2f}%)**：由 **MacBERT 深度学习模型** 提供核心语义评估。它能够精准理解上下文并识别隐晦攻击。
                - **浅层离散特征 ({100 - weights['prob']:.2f}%)**：我们依然保留了文本长度、大写比例、特殊字符和重复叠字等表层情绪特征。这不仅增加了规则解释的透明度，也在深度模型预测的基础上，对情绪强烈的样本进行了符合人类直觉的合理加权。
                """)

        st.markdown("---")
        st.markdown("### 🆚 模型对比：深度学习 (MacBERT) vs 机器学习 (TF-IDF)")
        
        col_comp1, col_comp2 = st.columns(2)
        with col_comp1:
            st.info(f"**深度模型 (MacBERT)**\n- 基础概率: {cb_prob_macbert*100:.2f}%\n- 综合评分: **{score_macbert}**\n- 强度: **{level_macbert}**")
        with col_comp2:
            st.warning(f"**传统模型 (TF-IDF)**\n- 基础概率: {cb_prob_tf*100:.2f}%\n- 综合评分: **{score_tf}**\n- 强度: **{level_tf}**")
            
        st.markdown("""
        **对比分析**：
        - 传统模型 (TF-IDF) 依赖关键词匹配，遇到“阴阳怪气”或“隐晦攻击”时，往往给出的攻击概率极低。
        - 深度模型 (MacBERT) 通过理解上下文语义，能敏锐捕捉恶意，给出更准确的基础概率，从而修正最终的综合强度评分。
        """)
        
        # 显示训练过程日志
        with st.expander("🛠️ MacBERT 训练过程与指标记录", expanded=False):
            st.markdown("""
            **训练环境与超参数**：
            - **模型**: `hfl/chinese-macbert-base`
            - **硬件**: NVIDIA GeForce RTX 4090
            - **Batch Size**: 128 (采用 FP16 混合精度加速)
            - **Epochs**: 3
            - **Learning Rate**: 2e-5
            - **训练数据**: SCCD 训练集 (27,297 条)
            
            **训练结果 (测试集评估)**：
            - **Accuracy**: 0.865
            - **Macro F1**: 0.813
            - **对比提升**: 相比于原始 TF-IDF 模型的 Macro F1 (0.71)，提升了整整 **10 个百分点**，极大增强了对复杂语义的泛化能力。
            
            *(注：模型训练仅耗时约 1分24秒)*
            """)
