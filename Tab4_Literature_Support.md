# Tab4 攻击类型分析：相关文献与理论支撑

本文件整理了 Tab4 业务逻辑（攻击类型分类）背后的文献支撑和理论依据。这部分内容可以直接用于最终的课程汇报、答辩 PPT 以及文档撰写中。

## 1. 六类标签体系的来源与合理性

**核心支撑：Jigsaw Toxic Comment Classification Challenge**

我们系统在 Tab4 中设定的“人格侮辱、威胁恐吓、仇恨言论、骚扰、阴阳怪气、恶意中伤”体系，主要借鉴了 Kaggle 上著名的 **Jigsaw Toxic Comment Classification Challenge**。

*   **相关文献/出处**: *Jigsaw Toxic Comment Classification Challenge (Kaggle, 2018)* 和 *Measuring and Mitigating Unintended Bias in Text Classification (Borkan et al., AAAI 2019)*。
*   **Jigsaw 原始体系**: toxic, severe_toxic, obscene, threat, insult, identity_hate。
*   **本土化演进**: 我们将 Jigsaw 的 `insult` 对应为“人格侮辱”，`threat` 对应为“威胁恐吓”，`identity_hate` 对应为“仇恨言论”。在此基础上，结合中文社交媒体语境，我们引入了“阴阳怪气”和“恶意中伤”，形成了当前的 6 类多标签分类体系。这种标签映射既有国际权威比赛的背书，又符合中文本土语言习惯。

## 2. 讽刺与隐式攻击的特殊地位

**核心支撑：融合讽刺特征提升网络欺凌检测能力**

Tab4 的启发式映射中，将“讽刺”作为判定“阴阳怪气”甚至部分“隐式攻击”的核心因子。

*   **相关文献**: *Using Sarcasm to Improve Cyberbullying Detection (Kumar et al., TRAC 2024)*。
*   **理论依据**: 该文献指出，单纯依靠词法特征很容易漏判“反讽”式的攻击（即没有脏字但充满恶意的言论）。在 SCCD 数据集中，讽刺 (Sarcasm) 和隐式表达 (Implicit) 是被专门标注的。因此，我们提取底层的“讽刺概率”作为 Tab4 中“阴阳怪气”分类的关键特征，是完全符合最新学术界认知的科学做法。

## 3. 缺乏完美标签时的弱监督与无监督多标签方案

**核心支撑：Zero-shot 与 Pseudo-labeling (伪标注) 策略**

在当前 SCCD 数据集中，原生标签只包含“针对个人/群体、是否显式、是否讽刺”，缺乏我们设定的 6 大类型的标准多标签（Gold Labels）。因此，Tab4 当前采用了“底层属性模型 + 启发式映射”的方法，并在未来展望中计划使用弱监督/伪标注方案。

*   **相关文献**: *Improving Zero-Shot Cross-Lingual Hate Speech Detection with Pseudo-Label Fine-Tuning of Transformer Language Models (Pelicon et al., 2021)*。
*   **理论依据**: 
    1.  **启发式映射 (Heuristic Mapping)**：在冷启动阶段，通过人工规则（Rule-based）或预先训练的属性模型（如情绪、目标分类）输出概率进行逻辑组合，生成近似置信度。这是工业界在缺乏数据时常用的兜底策略。
    2.  **Zero-shot + 伪标注 (Pseudo-labeling)**：学术界证明，利用大语言模型 (LLM) 进行 Zero-shot 预测，或利用现有启发式规则为大规模无标注语料打上“伪标签 (Pseudo-labels)”，再利用这些伪标签去微调一个小模型（如 MacBERT + Sigmoid 多标签头），可以有效解决标签缺失问题，其表现通常优于纯规则系统。
    
## 4. 为什么必须是多标签 (Multi-label) 而不是多分类 (Multi-class)？

*   **相关文献**: *A Survey on Multi-label Learning (Zhang & Zhou, IEEE TKDE 2014)*。
*   **理论依据**: 网络暴力文本天然具有重叠属性。例如，“你这个XX人种的废物，我要杀了你”这句话，同时具有“仇恨言论 (针对种族)”、“人格侮辱 (废物)”和“威胁恐吓 (杀了你)”三重属性。因此，必须使用 Multi-label 体系（即每个类别的概率相互独立，不经过 Softmax 而是使用 Sigmoid 分别激活），并设定独立的置信度阈值（如前端的滑动阈值设计），这在理论模型上是严谨的。

## 5. 汇报话术总结

在答辩时，关于 Tab4 可以如此总结：
> "在设计 Tab4 时，我们参考了 Jigsaw 挑战赛的经典多标签体系并进行了中文本土化。虽然当前 SCCD 数据集缺乏这六类的直接标注，但我们参考了伪标注与启发式特征工程的相关研究，利用底层训练好的‘是否讽刺、显隐式、针对目标’等属性概率，通过特征组合公式成功实现了弱监督的类型映射。未来，我们完全可以基于这一套启发式逻辑生成伪标签语料，进而端到端地微调一个 MacBERT 多标签分类器。"
