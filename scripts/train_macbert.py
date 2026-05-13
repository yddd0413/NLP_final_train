import os
import torch
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer
)
from sklearn.metrics import accuracy_score, f1_score
from pathlib import Path

# 配置模型和路径
MODEL_NAME = "hfl/chinese-macbert-base"  # 你也可以换成 "hfl/chinese-roberta-wwm-ext"
OUTPUT_DIR = "./models/macbert_cb"
MAX_LENGTH = 128

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro')
    return {
        'accuracy': acc,
        'macro_f1': f1
    }

def prepare_data(csv_path, tokenizer, is_train=True):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['comment_content', 'label'])
    
    # 将标签映射为数字: CB -> 1, Non-CB -> 0
    df['label_id'] = df['label'].apply(lambda x: 1 if x == 'CB' else 0)
    
    # 转换为 Hugging Face Dataset 格式
    dataset = Dataset.from_pandas(df[['comment_content', 'label_id']])
    
    def tokenize_function(examples):
        return tokenizer(
            examples["comment_content"], 
            padding="max_length", 
            truncation=True, 
            max_length=MAX_LENGTH
        )
    
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    # 重命名列以符合 Trainer 的要求
    tokenized_datasets = tokenized_datasets.rename_column("label_id", "labels")
    cols_to_remove = [col for col in ["comment_content", "__index_level_0__"] if col in tokenized_datasets.column_names]
    tokenized_datasets = tokenized_datasets.remove_columns(cols_to_remove)
    tokenized_datasets.set_format("torch")
    
    return tokenized_datasets

def main():
    print(f"Loading tokenizer and model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # 我们做二分类 (CB vs Non-CB)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2, use_safetensors=False)
    
    print("Preparing datasets...")
    train_dataset = prepare_data('data/train.csv', tokenizer)
    eval_dataset = prepare_data('data/dev.csv', tokenizer) # 假设你有 dev.csv，如果没有可以用 test.csv 代替
    
    # 检查是否有可用的 GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 定义训练参数
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",      # 每个 epoch 评估一次
        save_strategy="epoch",      # 每个 epoch 保存一次模型
        learning_rate=2e-5,         # 微调 Transformer 常用的学习率
        per_device_train_batch_size=128,
        per_device_eval_batch_size=128,
        num_train_epochs=3,         # 训练 3 个 epoch
        weight_decay=0.01,
        load_best_model_at_end=True, # 训练结束后加载最佳模型
        metric_for_best_model="macro_f1",
        logging_dir='./logs',
        logging_steps=100,
        use_cpu=(device == "cpu"),   # 如果没有 GPU，强制使用 CPU
        fp16=True,                   # 开启混合精度加速训练
        report_to="none"             # 禁用 wandb 等外部日志
    )
    
    print("Initializing Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    
    print("Starting training...")
    trainer.train()
    
    print("Evaluating on best model...")
    eval_results = trainer.evaluate()
    print(f"Evaluation Results: {eval_results}")
    
    print(f"Saving best model to {OUTPUT_DIR}")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done!")

if __name__ == "__main__":
    main()
