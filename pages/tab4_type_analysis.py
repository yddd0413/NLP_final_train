import streamlit as st
import pickle
import jieba
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="Tab4 - 类型分析", page_icon="🏷️", layout="wide")
st.title("🏷️ Tab4：多标签攻击类型分析")

with st.expander("ℹ️ 模块说明：功能、模型与数据", expanded=False):
    st.markdown("""
    **🎯 功能描述**：  
    识别攻击文本所属的具体类型，支持多标签分类（同一文本可能属于多种类型）。
    
    **💡 创新点**：
    - **多标签分类模型**：精准识别复合型攻击（如一句话既是“人格侮辱”又是“威胁恐吓”）。
    - **置信度阈值调节**：动态调整判定阈值，平衡查全率与查准率。

    **🧠 使用模型**：  
    由于原始的 SCCD 数据集缺乏这六类标准的人工标签，此处采用 **规则 + SCCD原生属性模型 (TF-IDF 与 MacBERT 双轨)** 的混合伪标签映射方案：
    - 将深度模型 (MacBERT) 输出的精准主攻击概率，与 TF-IDF 输出的目标概率（个人/群体）、讽刺概率等底层特征结合，综合计算出 6 个维度的复合概率得分。

    **📊 训练数据**：  
    底层属性分类器均在 **SCCD 数据集** 的攻击性样本子集上完成训练。
    """)

st.markdown("---")

@st.cache_resource
def load_models():
    models = {}
    paths = {
        "expression": "models/model_expression.pkl",
        "sarcasm": "models/model_sarcasm.pkl",
        "target": "models/model_target.pkl",
        "cb": "models/model_cb.pkl"
    }
    for key, path_str in paths.items():
        p = Path(path_str)
        if p.exists():
            with open(p, "rb") as f:
                models[key] = pickle.load(f)
    return models

@st.cache_resource
def load_macbert_model():
    model_dir = "models/macbert_cb"
    if Path(model_dir).exists():
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_dir)
            model = AutoModelForSequenceClassification.from_pretrained(model_dir)
            model.eval()
            return tokenizer, model
        except Exception as e:
            return None, None
    return None, None

models = load_models()
tokenizer_macbert, model_macbert = load_macbert_model()

if len(models) < 4 or model_macbert is None:
    st.error("未能加载所有模型，请先运行 `python scripts/train_models.py` 及 `python scripts/train_macbert.py`")
    st.stop()

# 阈值调节滑块
threshold = st.slider("🎚️ 调整置信度判定阈值 (超过该阈值即判定属于该类)", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

examples = [
    "你这种废物再乱说话小心我收拾你。",
    "哟，这不是大名鼎鼎的专家吗？怎么连这都不知道啊？",
    "小日本就是不自量力，活该！",
    "天天给我打电话烦死我了，滚开。",
    "你真是个废物，离我远点。",
    "你说得对，你最懂了（呵呵）。",
    "他就是靠关系上位的，根本没实力。",
    "再发我就拉黑你，别来骚扰我。",
    "这产品做得跟屎一样，开发团队赶紧倒闭吧！",
    "我觉得这件事还有待讨论。",
    "今天天气真好。",
]

selected_example = st.selectbox("选择示例文本：", ["-- 请选择 --"] + examples)
user_input = st.text_area("或者输入待检测文本：", value=selected_example if selected_example != "-- 请选择 --" else "")

def calculate_scores(cb_prob, expr_score, sarc_score, target_ind_score, target_grp_score, text):
    # - 人格侮辱：针对个人的显式攻击
    score_insult = cb_prob * expr_score * target_ind_score
    # - 威胁恐吓：带有特定的关键词
    threat_words = ['小心', '弄死', '杀', '揍', '打死', '废了']
    has_threat = any(w in text for w in threat_words)
    score_threat = min(1.0, cb_prob * (0.8 if has_threat else 0.1))
    # - 仇恨言论：针对群体的显式攻击
    score_hate = cb_prob * expr_score * target_grp_score
    # - 骚扰：具有特定的打扰词
    harass_words = ['每天', '一直', '烦', '骚扰', '不停']
    has_harass = any(w in text for w in harass_words)
    score_harass = min(1.0, cb_prob * (0.7 if has_harass else 0.1))
    # - 阴阳怪气：主要依赖讽刺模型得分
    score_sarcasm = cb_prob * sarc_score
    # - 恶意中伤：隐式攻击且针对个人
    score_defame = cb_prob * (1 - expr_score) * target_ind_score
    
    # 规范化概率防止超界
    return {
        "人格侮辱": min(score_insult * 1.5, 0.99),
        "威胁恐吓": score_threat,
        "仇恨言论": min(score_hate * 1.5, 0.99),
        "骚扰": score_harass,
        "阴阳怪气": min(score_sarcasm * 2.0, 0.99),
        "恶意中伤": min(score_defame * 1.5, 0.99)
    }

if st.button("开始分析", type="primary"):
    if not user_input.strip():
        st.warning("请输入文本！")
    else:
        tokens = [" ".join(jieba.cut(user_input))]
        
        # 1. 提取基础模型概率 (TF-IDF)
        cb_model = models['cb']
        cb_prob_tf = cb_model.predict_proba(tokens)[0][list(cb_model.classes_).index('CB')]
        
        # 提取基础模型概率 (MacBERT)
        inputs = tokenizer_macbert(user_input, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model_macbert(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        cb_prob_macbert = probs[0][1].item()
        
        st.error("🚨 正在进行多标签分类推断...")
            
        # 提取细粒度属性概率
        expr_model = models['expression']
        sarc_model = models['sarcasm']
        target_model = models['target']
        
        expr_score = expr_model.predict_proba(tokens)[0][list(expr_model.classes_).index('Explicit')]
        sarc_score = sarc_model.predict_proba(tokens)[0][list(sarc_model.classes_).index('Yes')]
        target_ind_score = target_model.predict_proba(tokens)[0][list(target_model.classes_).index('Individual')]
        target_grp_score = target_model.predict_proba(tokens)[0][list(target_model.classes_).index('Group')]
        
        # 2. 计算新旧模型的伪标签得分
        scores_tf = calculate_scores(cb_prob_tf, expr_score, sarc_score, target_ind_score, target_grp_score, user_input)
        scores_macbert = calculate_scores(cb_prob_macbert, expr_score, sarc_score, target_ind_score, target_grp_score, user_input)
        
        # 实际页面展示以 MacBERT 为主
        scores = scores_macbert
        
        # 3. 判定命中类型
        hit_types = [k for k, v in scores.items() if v >= threshold]
        
        st.markdown("### 🎯 命中攻击类型")
        if hit_types:
            cols = st.columns(len(hit_types))
            for idx, t in enumerate(hit_types):
                with cols[idx]:
                    st.markdown(f"<div style='background-color: #ffcccc; color: #cc0000; padding: 10px; border-radius: 5px; text-align: center; font-weight: bold;'>{t}</div>", unsafe_allow_html=True)
        else:
            st.info("在当前置信度阈值下，未命中具体类型。可以尝试调低阈值。")
            
        st.markdown("---")
        st.markdown("### 📊 类型分布置信度雷达 (双轨对比)")
        
        df_radar_macbert = pd.DataFrame(dict(
            r=list(scores_macbert.values()),
            theta=list(scores_macbert.keys()),
            模型="深度学习 (MacBERT)"
        ))
        df_radar_tf = pd.DataFrame(dict(
            r=list(scores_tf.values()),
            theta=list(scores_tf.keys()),
            模型="传统基线 (TF-IDF)"
        ))
        
        df_radar = pd.concat([df_radar_macbert, df_radar_tf])
        
        fig = px.line_polar(df_radar, r='r', theta='theta', color='模型', line_close=True, range_r=[0, 1],
                            color_discrete_map={"深度学习 (MacBERT)": "#ef553b", "传统基线 (TF-IDF)": "#636efa"})
        fig.update_traces(fill='toself', opacity=0.4)
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("""
        **对比分析**：
        由于“阴阳怪气”、“恶意中伤”等多标签复合推断高度依赖底层的主攻击概率，传统 TF-IDF 往往会漏判这些隐蔽攻击。引入 MacBERT 后，主攻击概率的判定变得极其敏锐，在雷达图上可以明显看到深度学习在隐蔽攻击类型上的向外扩张（查全率大幅提升）。
        """)
        
        with st.expander("📝 攻击类型体系说明", expanded=True):
            st.write("""
            - **人格侮辱**：对个人的能力、品行等进行负面评价，如“你是废物”。
            - **威胁恐吓**：表达直接的伤害意图，如“小心我弄死你”。
            - **仇恨言论**：针对特定群体（如地域、种族）的歧视性言论。
            - **骚扰**：具有持续性的负面打扰内容。
            - **阴阳怪气**：通过反讽、暗示等方式进行的隐性攻击。
            - **恶意中伤**：散布没有事实依据的诋毁性言论。
            """)
