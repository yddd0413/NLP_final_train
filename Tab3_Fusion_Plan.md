# Tab3 深度模型与手工因子融合方案 (Deep Model + Handcrafted Features Fusion)

## 1. 方案可行性评估

**结论：完全可行，且是 NLP 任务中处理复杂维度的标准做法。**

**原方案局限**：原 Tab3 方案是通过 RF (Random Forest) 对 TF-IDF+LR 的预测概率和手工特征进行后期融合 (Late Fusion)，模型之间的交互是割裂的。
**新方案优势**：
将 MacBERT (或 Chinese-RoBERTa) 作为特征提取器，与长度、大写、标点等离散特征在同一网络中进行特征级融合 (Early/Feature-level Fusion)，能够让模型端到端 (End-to-End) 地学习语义特征与离散特征的联合分布，从而更精准地预测攻击强度。

## 2. 落地实现架构设计

### 2.1 整体网络结构

- **文本编码器**: `hfl/chinese-macbert-base` 提取文本深层语义特征 (获取 `[CLS]` 向量，维度 768)。
- **手工特征提取**: 在 DataLoader/Dataset 阶段，提取 4 个连续维度特征（长度归一化、大写比例、特殊字符比例、重复叠字比例），构造成 `[batch_size, 4]` 的张量。
- **特征融合层 (Fusion Layer)**: 将 BERT 的 `[CLS]` 向量与手工特征张量进行拼接 (Concatenation)，得到 `[batch_size, 772]` 的联合向量。
- **分类头 (Classification Head)**: 将拼接后的特征输入到全连接网络 (如 Linear -> ReLU -> Dropout -> Linear)，输出 3 维 logits (对应轻度、中度、重度)。

### 2.2 PyTorch 模型代码示例

```python
import torch
import torch.nn as nn
from transformers import BertModel, BertPreTrainedModel

class MacBertWithManualFeatures(nn.Module):
    def __init__(self, model_name="hfl/chinese-macbert-base", num_classes=3, num_manual_features=4):
        super(MacBertWithManualFeatures, self).__init__()
        self.bert = BertModel.from_pretrained(model_name)
        
        # 冻结部分 BERT 层加速训练 (可选)
        # for param in self.bert.parameters():
        #     param.requires_grad = False
            
        # 联合特征维度 = BERT隐层维度 + 手工特征维度
        combined_dim = self.bert.config.hidden_size + num_manual_features
        
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask, manual_features, labels=None):
        # 1. BERT 语义提取
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output # [batch_size, 768]
        
        # 2. 特征拼接
        combined_features = torch.cat((pooled_output, manual_features), dim=1) # [batch_size, 772]
        
        # 3. 分类输出
        logits = self.classifier(combined_features)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.classifier[-1].out_features), labels.view(-1))
            
        return {"loss": loss, "logits": logits}
```

## 3. 训练与数据接入方案

### 3.1 数据预处理 (Dataset)
在 `prepare_data` 阶段，我们需要额外增加一列 `manual_features`。
```python
def extract_manual_features(text):
    length_ratio = min(len(text) / 100.0, 1.0)
    # ... 其他大写、特殊字符等逻辑与当前 Tab3 一致
    return [length_ratio, upper_ratio, special_ratio, repeat_ratio]

# 在 Dataset.map 时将特征加入
def preprocess_function(examples):
    tokens = tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
    tokens["manual_features"] = [extract_manual_features(t) for t in examples["text"]]
    return tokens
```

### 3.2 训练引擎
由于我们自定义了模型和输入格式，如果继续使用 Hugging Face 的 `Trainer`，需要自定义 `DataCollator`，或者直接重写一个原生的 PyTorch 训练循环。考虑到灵活性，可以继承并覆盖 `Trainer` 的部分方法，或者使用纯 PyTorch DataLoader 编写。

## 4. 交付与页面融合

完成上述模型的训练后：
1. 模型权重保存为 `models/tab3_fusion_model.pt`。
2. 在 `pages/tab3_severity.py` 中，使用新训练的 `MacBertWithManualFeatures` 替代现有的 RF 模型。
3. 页面依然展示手工特征的具体值，但文字描述可以更新为：“本模型采用了深度语义特征 (MacBERT) 与浅层离散特征 (长度、标点等) 的特征级融合，在端到端网络中自动学习最优表示。”

## 5. 结论建议
作为课程项目，这个融合架构具有**极强的说服力**和**工作量体现**。它既保留了传统机器学习在特征工程上的优势（可解释、直观），又利用了深度学习在语义理解上的强大能力。建议在完成 Tab4 文献收集后，立即实施此代码。
