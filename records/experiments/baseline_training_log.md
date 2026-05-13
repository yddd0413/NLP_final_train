# 训练记录

本记录汇总了基于 `SCCD` 数据集训练的基线模型评估结果。
所有结果均为本地运行脚本 `scripts/train_models.py` 的真实终端输出记录。

## 1. 基础攻击性分类器 (Tab2/Tab3 基线)
- **目标**：二分类 (CB vs Non-CB)
- **输入特征**：TF-IDF (1-2 gram, max 10k features)
- **模型**：Logistic Regression (class_weight='balanced')
- **训练样本**：27,297
- **测试样本**：5,853
- **Classification Report**:
```text
              precision    recall  f1-score   support

          CB       0.52      0.65      0.58      1473
      Non-CB       0.87      0.80      0.83      4380

    accuracy                           0.76      5853
   macro avg       0.70      0.73      0.71      5853
weighted avg       0.78      0.76      0.77      5853
```

## 2. 表达方式分类器 (Tab4 属性)
- **目标**：二分类 (Explicit vs Implicit)
- **说明**：仅使用攻击性(CB)样本进行训练和测试
- **训练样本**：6,863
- **测试样本**：1,473
- **Classification Report**:
```text
              precision    recall  f1-score   support

    Explicit       0.91      0.83      0.87      1296
    Implicit       0.24      0.40      0.30       177

    accuracy                           0.77      1473
   macro avg       0.57      0.61      0.58      1473
weighted avg       0.83      0.77      0.80      1473
```

## 3. 讽刺分类器 (Tab4 属性)
- **目标**：二分类 (Yes vs No)
- **说明**：仅使用攻击性(CB)样本进行训练和测试
- **训练样本**：6,863
- **测试样本**：1,473
- **Classification Report**:
```text
              precision    recall  f1-score   support

          No       0.90      0.79      0.84      1275
         Yes       0.23      0.40      0.29       198

    accuracy                           0.74      1473
   macro avg       0.56      0.60      0.57      1473
weighted avg       0.81      0.74      0.77      1473
```

## 4. 攻击目标分类器 (Tab4 属性)
- **目标**：二分类 (Individual vs Group)
- **说明**：仅使用攻击性(CB)样本进行训练和测试
- **训练样本**：6,863
- **测试样本**：1,473
- **Classification Report**:
```text
              precision    recall  f1-score   support

       Group       0.66      0.66      0.66       611
  Individual       0.76      0.76      0.76       862

    accuracy                           0.72      1473
   macro avg       0.71      0.71      0.71      1473
weighted avg       0.72      0.72      0.72      1473
```