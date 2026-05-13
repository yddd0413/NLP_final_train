import pandas as pd
import numpy as np
import jieba
import pickle
import warnings
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

warnings.filterwarnings('ignore')

def tokenize(text):
    if not isinstance(text, str):
        return ""
    return " ".join(jieba.lcut(text))

def train_and_evaluate(df_train, df_test, text_col, target_col, model_path):
    print(f"\n{'='*40}")
    print(f"Training Model for: {target_col.upper()}")
    print(f"{'='*40}")
    
    # Drop NaNs
    train_data = df_train.dropna(subset=[target_col, text_col])
    test_data = df_test.dropna(subset=[target_col, text_col])
    
    if len(train_data) == 0:
        print(f"No training data for {target_col}")
        return
        
    X_train = train_data[text_col].apply(tokenize)
    y_train = train_data[target_col]
    
    X_test = test_data[text_col].apply(tokenize)
    y_test = test_data[target_col]
    
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
        ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
    ])
    
    print(f"Training on {len(X_train)} samples...")
    pipeline.fit(X_train, y_train)
    
    print(f"Evaluating on {len(X_test)} samples...")
    y_pred = pipeline.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"Saved model to {model_path}")

def main():
    print("Loading datasets...")
    df_train = pd.read_csv('data/train.csv')
    df_test = pd.read_csv('data/test.csv')
    
    # 1. Main CB / Non-CB classification (For Tab2 base and Tab3 baseline)
    train_and_evaluate(df_train, df_test, 'comment_content', 'label', Path('models/model_cb.pkl'))
    
    # Filter only CB samples for attribute classification (For Tab4)
    df_train_cb = df_train[df_train['label'] == 'CB']
    df_test_cb = df_test[df_test['label'] == 'CB']
    
    # 2. Expression (Explicit vs Implicit)
    train_and_evaluate(df_train_cb, df_test_cb, 'comment_content', 'expression', Path('models/model_expression.pkl'))
    
    # 3. Sarcasm (Yes vs No)
    train_and_evaluate(df_train_cb, df_test_cb, 'comment_content', 'sarcasm', Path('models/model_sarcasm.pkl'))
    
    # 4. Target (Individual vs Group)
    train_and_evaluate(df_train_cb, df_test_cb, 'comment_content', 'target', Path('models/model_target.pkl'))

if __name__ == "__main__":
    main()