import streamlit as st
import pickle
import jieba
import pandas as pd
from pathlib import Path
import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="Tab2 - 攻击片段定位", page_icon="📍", layout="wide")
st.title("📍 Tab2：攻击片段定位 (弱监督 + 双轨融合)")

with st.expander("ℹ️ 模块说明：功能、模型与数据", expanded=False):
    st.markdown("""
    **🎯 功能描述**：  
    本模块旨在定位输入文本中体现攻击性的具体词语或短语。在没有片段级人工标注（Token-level annotations）的情况下，采用弱监督（Weak Supervision）方案实现可解释的高亮展示。
    
    **🧠 使用模型**：  
    - **基础判定器 (MacBERT)**：使用深度学习模型提供最准确的整体攻击性概率判断，精准捕捉隐式攻击。
    - **定位解释器 (TF-IDF + LR)**：利用逻辑回归模型的特征权重（系数），提取对预测“攻击性（CB）”贡献度最大的 Top 词汇，作为高亮的白盒解释。
    
    *这是典型的“黑盒模型保下限，白盒模型做解释”的双轨制工程实践。*

    **📊 训练数据**：  
    - 使用 **SCCD 数据集** 的评论级二分类标签（CB / Non-CB）进行训练，共使用 27,297 条样本。
    """)
    
st.markdown("---")

@st.cache_resource
def load_cb_model():
    model_path = Path("models/model_cb.pkl")
    if model_path.exists():
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None

def get_word_contributions(pipeline, text):
    """提取TF-IDF + LR中，对预测结果贡献最大的词汇"""
    words = list(jieba.cut(text))
    if not words:
        return []
    
    tfidf = pipeline.named_steps['tfidf']
    clf = pipeline.named_steps['clf']
    
    # 获得词汇表
    feature_names = tfidf.get_feature_names_out()
    # 获得输入文本的tfidf向量
    text_vector = tfidf.transform([" ".join(words)]).toarray()[0]
    
    contributions = []
    # 遍历文本中的词
    for word in set(words):
        if word in tfidf.vocabulary_:
            idx = tfidf.vocabulary_[word]
            # 贡献 = tfidf值 * LR系数 (正系数代表指向 CB)
            contrib = text_vector[idx] * clf.coef_[0][idx]
            contributions.append((word, contrib))
            
    # 按贡献度降序排列
    contributions.sort(key=lambda x: x[1], reverse=True)
    return contributions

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

model_tf = load_cb_model()
tokenizer_macbert, model_macbert = load_macbert_model()

if model_tf is None or model_macbert is None:
    st.error("未能加载必要模型。请先运行 `python scripts/train_models.py` 及 `python scripts/train_macbert.py`。")
    st.stop()

# 示例数据（尽量覆盖：人格侮辱/威胁恐吓/仇恨言论/骚扰/阴阳怪气/恶意中伤/中性文本）
examples = [
    "你这种人真是没救了，一点脑子都没有。",
    "这产品做得跟屎一样，开发团队赶紧倒闭吧！",
    "哟，原来你也懂这个呀？真是‘太厉害’了呢。",
    "你再乱说话试试，小心我收拾你。",
    "天天给我发消息烦不烦？能不能别来骚扰我。",
    "小日本就是不自量力，活该。",
    "他就是靠关系上位的，根本没实力。",
    "你真是个废物，离我远点。",
    "你说得对，你最懂了（呵呵）。",
    "我觉得这个方案还可以再优化一下。",
    "今天天气真好，我们去郊游吧。",
]

stop_words = {
    "这个",
    "那个",
    "我们",
    "你们",
    "他们",
    "它们",
    "就是",
    "一个",
    "一下",
    "真的",
    "可以",
    "还是",
    "然后",
    "因为",
    "所以",
    "但是",
    "而且",
    "现在",
    "感觉",
    "觉得",
}

selected_example = st.selectbox("选择示例文本：", ["-- 请选择 --"] + examples)
user_input = st.text_area("或者输入待检测文本：", value=selected_example if selected_example != "-- 请选择 --" else "")

if st.button("开始定位", type="primary"):
    if not user_input.strip():
        st.warning("请输入文本！")
    else:
        # 1. 使用 MacBERT 预测主攻击概率
        inputs = tokenizer_macbert(user_input, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model_macbert(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        cb_prob_macbert = probabilities[0][1].item()
        
        # 为了对比，提取一下 TF-IDF 的概率
        prob_tf = model_tf.predict_proba([" ".join(jieba.cut(user_input))])[0]
        cb_idx_tf = list(model_tf.classes_).index('CB')
        cb_prob_tf = prob_tf[cb_idx_tf]
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**深度模型 (MacBERT)** 判定攻击概率: `{cb_prob_macbert:.2%}`")
        with col2:
            st.warning(f"**传统模型 (TF-IDF)** 判定攻击概率: `{cb_prob_tf:.2%}`")
        
        if cb_prob_macbert < 0.5:
            st.success("✅ 深度模型判定：无明显攻击性（但仍展示白盒贡献度，便于理解模型依据）。")
        else:
            st.error("🚨 深度模型判定：具有攻击性（下方展示白盒贡献度与高亮解释）。")

        contributions = get_word_contributions(model_tf, user_input)
        if not contributions:
            st.info("未能提取到可解释的词贡献度（可能由 ngram 特征或词表裁剪导致）。")
            st.stop()

        positive = [(w, c) for w, c in contributions if c > 0]
        if positive:
            max_c = max(c for _, c in positive)
            highlight_words = [
                w
                for w, c in positive
                if (len(w.strip()) >= 2)
                and (w.strip() not in stop_words)
                and (c >= max_c * 0.25)
            ][:5]
            mark_style = "background-color: #ffcccc; color: #cc0000;"
        else:
            highlight_words = [
                w
                for w, _ in contributions
                if (len(w.strip()) >= 2) and (w.strip() not in stop_words)
            ][:5]
            mark_style = "background-color: #fff3cd; color: #8a6d3b;"

        highlighted_text = user_input
        for word in highlight_words:
            highlighted_text = re.sub(
                f"({re.escape(word)})",
                rf"<mark style='{mark_style} padding: 0.1em 0.2em; border-radius: 3px;'>\1</mark>",
                highlighted_text,
            )

        st.markdown("### 🎨 片段高亮（白盒解释器）")
        st.markdown(
            f"<div style='padding: 15px; border: 1px solid #ddd; border-radius: 5px; font-size: 18px;'>{highlighted_text}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("### 📋 词汇贡献度分析（TF-IDF × LR系数）")
        df_contrib = pd.DataFrame(contributions[:15], columns=["分词", "攻击贡献度得分"])
        st.dataframe(df_contrib.style.background_gradient(subset=['攻击贡献度得分'], cmap='Reds'))
