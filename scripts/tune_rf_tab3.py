import pandas as pd
import numpy as np
import pickle
import jieba
import re
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, f1_score
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

def extract_features(text):
    if not isinstance(text, str):
        return [0.0, 0.0, 0.0, 0.0]
    length_ratio = min(len(text) / 100.0, 1.0)
    letters = re.findall(r'[a-zA-Z]', text)
    upper_ratio = len(re.findall(r'[A-Z]', text)) / len(letters) if letters else 0.0
    special_ratio = min(len(re.findall(r'[!！\?？\*#@]', text)) / 5.0, 1.0)
    repeat_ratio = min(len(re.findall(r'(.)\1{2,}', text)) / 2.0, 1.0)
    return [length_ratio, upper_ratio, special_ratio, repeat_ratio]

def process_data(df, base_model):
    df = df.dropna(subset=['comment_content', 'label'])
    texts = df['comment_content'].tolist()
    tokens_list = [" ".join(jieba.lcut(t)) for t in texts]
    
    probs = base_model.predict_proba(tokens_list)
    cb_idx = list(base_model.classes_).index('CB')
    cb_probs = probs[:, cb_idx]
    
    X = []
    for i, text in enumerate(texts):
        feats = extract_features(text)
        X.append([cb_probs[i]] + feats)
        
    y = (df['label'] == 'CB').astype(int).values
    return np.array(X), y

def main():
    print("Loading datasets and base model...")
    df_train = pd.read_csv('data/train.csv')
    df_test = pd.read_csv('data/test.csv')
    
    with open('models/model_cb.pkl', 'rb') as f:
        base_model = pickle.load(f)
        
    print("Extracting features...")
    X_train, y_train = process_data(df_train, base_model)
    X_test, y_test = process_data(df_test, base_model)
    
    print("Starting GridSearchCV for Random Forest...")
    param_grid = {
        'n_estimators': [10, 50, 100, 200],
        'max_depth': [2, 5, 10, None]
    }
    
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='f1_macro', verbose=1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    best_model = grid_search.best_estimator_
    
    print("Evaluating on test set...")
    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test Macro F1: {f1:.4f}")
    
    # 保存调参过程数据用于前端可视化
    cv_results = grid_search.cv_results_
    tuning_data = []
    for i in range(len(cv_results['params'])):
        tuning_data.append({
            'n_estimators': cv_results['params'][i]['n_estimators'],
            'max_depth': cv_results['params'][i]['max_depth'] if cv_results['params'][i]['max_depth'] is not None else "None",
            'mean_test_score': cv_results['mean_test_score'][i]
        })
        
    results = {
        "best_params": grid_search.best_params_,
        "test_metrics": {"accuracy": acc, "macro_f1": f1},
        "tuning_history": tuning_data,
        "feature_importances": best_model.feature_importances_.tolist()
    }
    
    Path('records/experiments').mkdir(parents=True, exist_ok=True)
    with open('records/experiments/rf_tuning_results.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    print("Results saved to records/experiments/rf_tuning_results.json")

if __name__ == "__main__":
    main()