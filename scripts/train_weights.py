import pandas as pd
import numpy as np
import pickle
import jieba
import re
from sklearn.ensemble import RandomForestClassifier
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# 特征提取函数
def extract_features(text):
    if not isinstance(text, str):
        return [0.0, 0.0, 0.0, 0.0]
    
    # 1. 长度比率
    length_ratio = min(len(text) / 100.0, 1.0)
    
    # 2. 大写比率
    letters = re.findall(r'[a-zA-Z]', text)
    if letters:
        upper_letters = re.findall(r'[A-Z]', text)
        upper_ratio = len(upper_letters) / len(letters)
    else:
        upper_ratio = 0.0
        
    # 3. 特殊字符密度
    special_chars = re.findall(r'[!！\?？\*#@]', text)
    special_ratio = min(len(special_chars) / 5.0, 1.0)
    
    # 4. 叠字程度
    repeat_matches = re.findall(r'(.)\1{2,}', text)
    repeat_ratio = min(len(repeat_matches) / 2.0, 1.0)
    
    return [length_ratio, upper_ratio, special_ratio, repeat_ratio]

def main():
    print("Loading datasets and base model...")
    df_train = pd.read_csv('data/train.csv')
    df_train = df_train.dropna(subset=['comment_content', 'label'])
    
    with open('models/model_cb.pkl', 'rb') as f:
        base_model = pickle.load(f)
        
    # 为训练集生成特征
    print("Extracting features for training data...")
    X_features = []
    
    # 提取基础概率
    texts = df_train['comment_content'].tolist()
    tokens_list = [" ".join(jieba.lcut(t)) for t in texts]
    probs = base_model.predict_proba(tokens_list)
    cb_idx = list(base_model.classes_).index('CB')
    cb_probs = probs[:, cb_idx]
    
    # 提取表层特征
    for i, text in enumerate(texts):
        feats = extract_features(text)
        # 组合为 5 维特征: [概率, 长度, 大写, 特殊字符, 叠字]
        X_features.append([cb_probs[i]] + feats)
        
    X_train = np.array(X_features)
    y_train = (df_train['label'] == 'CB').astype(int).values
    
    print("Training Random Forest to learn feature importances...")
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    clf.fit(X_train, y_train)
    
    # 获取随机森林的特征重要性，并稍微平滑一下以防有些因子完全为 0
    importances = clf.feature_importances_
    # 加一个极小的平滑值，防止没见过的特征得分为绝对 0
    importances = importances + 0.01
    weights = importances / importances.sum() * 100
    
    print("\nLearned Weights:")
    print(f"基础攻击概率: {weights[0]:.2f}%")
    print(f"文本长度: {weights[1]:.2f}%")
    print(f"大写字母比例: {weights[2]:.2f}%")
    print(f"特殊字符密度: {weights[3]:.2f}%")
    print(f"重复字符程度: {weights[4]:.2f}%")
    
    # 保存权重模型
    weights_dict = {
        "prob": weights[0],
        "length": weights[1],
        "upper": weights[2],
        "special": weights[3],
        "repeat": weights[4]
    }
    
    with open('models/severity_weights.pkl', 'wb') as f:
        pickle.dump(weights_dict, f)
    print("\nSaved learned weights to models/severity_weights.pkl")

if __name__ == "__main__":
    main()