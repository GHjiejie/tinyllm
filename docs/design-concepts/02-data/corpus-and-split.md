# 语料读取与数据切分

## 功能定位

数据入口负责把一个或多个 UTF-8 文件转换为互斥的训练文档和验证文档，并在编码前保留文档边界。它的首要目标是防止验证信息泄漏和无意的语料改写。

## 架构图

```mermaid
flowchart LR
    config[DataConfig] --> reader[逐文件读取]
    files[UTF-8 文本文件] --> reader
    reader --> documents[非空文档列表]
    documents --> validationMode{是否提供独立验证文件}
    validationMode -->|是| explicitTrain[训练文件作为训练集]
    validationMode -->|是| explicitValidation[验证文件作为验证集]
    validationMode -->|否且多文档| documentSplit[按尾部文档划分]
    validationMode -->|否且单文档| textSplit[按字符位置划分]
    explicitTrain --> trainDocs[训练文档]
    documentSplit --> trainDocs
    textSplit --> trainDocs
    explicitValidation --> validationDocs[验证文档]
    documentSplit --> validationDocs
    textSplit --> validationDocs
```

## 核心原理

验证集用于估计模型对未参与优化的数据的泛化能力。如果先从整条 Token 流抽取重叠窗口，再随机切分窗口，训练和验证可能共享大量相邻 Token，验证 loss 就会虚假偏低。因此 TinyLLM 先在原始文档或连续文本区间上切分，再分别编码和创建窗口。

## 当前实现思路

1. 每个配置路径被视为一份文档，以指定编码读取，空文档被忽略。
2. 若提供 `validation_files`，直接使用显式训练集和验证集，不再应用比例切分。
3. 多文档且无显式验证集时，按配置比例把尾部若干文档作为验证集，至少保留一份训练文档和一份验证文档。
4. 单文档时按 Unicode 字符位置做连续切分，保证两侧非空。
5. 清洗策略目前只允许 `none`；任何未来清洗都应显式、可配置并进入数据身份。
6. 分别编码每份文档；多文档 packing 必须在每份文档后加入 EOS。

## 为什么采用有序尾部切分

有序切分使结果确定、容易复现，也能模拟“用较早内容训练、较晚内容验证”的分布变化。它并不总是统计上最优：如果语料按主题排序，验证集可能与训练集差异很大。TinyLLM 将这种差异保留下来作为可观察事实，而不是通过隐式随机化隐藏它。

## 设计不变量

- 训练和验证必须在生成滑动窗口之前分开。
- 没有独立验证文件时，切分比例必须严格在 `(0, 1)`。
- 切分结果两侧都必须非空。
- 多文档拼接时不能关闭 EOS；否则应明确拒绝。
- 语料路径、内容、编码和切分规则必须可进入后续身份计算。
- 任何清洗不得静默发生。

## 实现边界

此模块不负责训练 Tokenizer 的语料选择策略之外的模型逻辑，也不负责缓存提交。它输出原始文档列表，由编码与 Token Cache 层继续处理。未来若增加 JSONL、Parquet 或流式数据源，应先统一为带稳定文档边界和来源元数据的迭代接口。

## 源码与验证

- 实现：`src/tinyllm/data.py` 中的 `read_documents`、`split_documents`、`load_train_validation_documents`、`encode_documents`
- 重点测试：原始文档层切分、多文档 EOS 约束、端到端训练/验证分离

