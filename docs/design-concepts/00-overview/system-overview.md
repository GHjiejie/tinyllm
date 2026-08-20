# 系统总览

## 功能定位

TinyLLM 是一个教学优先的 Decoder-only 语言模型工程。它把 UTF-8 语料转成 Token ID，训练 Bigram 或 TinyGPT，并通过同一份 Checkpoint 完成验证和文本生成。设计重点不是规模，而是让每个关键步骤都可观察、可替换、可测试。

当前系统是本地 CLI 与 Python 包，不是在线推理服务。分布式训练、混合精度、动态批处理、RAG、微调和生产级服务都不在 v0.2 已实现范围内。

## 总体架构图

```mermaid
flowchart LR
    user[用户和 CLI] --> config[实验 YAML]
    user --> corpus[UTF-8 语料]
    config --> tokenizerTrain[Tokenizer 训练]
    corpus --> tokenizerTrain
    tokenizerTrain --> tokenizerArtifact[Tokenizer JSON]
    config --> dataPipeline[数据管线]
    corpus --> dataPipeline
    tokenizerArtifact --> dataPipeline
    dataPipeline --> tokenCache[Token Cache]
    tokenCache --> trainer[训练器]
    config --> trainer
    trainer --> checkpoint[Checkpoint v2]
    trainer --> metrics[JSONL 指标]
    checkpoint --> evaluator[评估器]
    tokenCache --> evaluator
    evaluator --> validationResult[验证结果]
    checkpoint --> generator[生成器]
    generator --> generatedText[生成文本]
```

## 核心原理

语言模型学习条件概率：

$$
P(x_1, x_2, \ldots, x_n)=\prod_{t=1}^{n}P(x_t\mid x_{<t})
$$

训练时，长度为 `T + 1` 的 Token 序列构成一对右移样本：

```text
x = token[i     : i + T]
y = token[i + 1 : i + T + 1]
```

模型在每个位置输出整个词表的 logits，交叉熵推动正确的下一个 Token 获得更高概率。推理时再把模型刚生成的 Token 追加到上下文中，循环预测下一个 Token。

## 分层职责

| 层 | 输入 | 输出 | 核心责任 |
| --- | --- | --- | --- |
| 配置层 | YAML | 强类型配置对象 | 拒绝未知字段，集中管理实验参数 |
| Tokenizer | 文本 | Token ID / 可持久化状态 | 建立稳定、可逆的离散表示 |
| 数据层 | 语料、Tokenizer | 训练/验证 Batch | 防泄漏切分、EOS 边界、缓存和窗口采样 |
| 模型层 | `input_ids [B,T]` | `logits [B,T,V]` | 实现 next-token 条件分布 |
| 训练层 | Batch、模型 | 参数、Checkpoint、指标 | 优化、验证、恢复与记录 |
| 推理层 | Checkpoint、Prompt | Token 序列和文本 | 采样、EOS 停止、KV Cache 加速 |
| 质量层 | 需求与不变量 | 自动化证据 | 验证可逆性、因果性、等价性和恢复一致性 |

## 关键设计不变量

1. Token ID 的含义由完整 Tokenizer 状态决定，不能只比较词表大小。
2. 训练集和验证集必须先在原始文本层切开，再创建窗口，避免信息泄漏。
3. 多文档拼接必须插入 EOS，不能让模型把两个文档边界误学成自然连续关系。
4. 模型统一输出 `[B, T, V]`，使 Bigram 与 TinyGPT 可以共用训练和生成链路。
5. 严格恢复必须同时匹配模型、Tokenizer、数据、优化配置、运行环境和随机状态。
6. KV Cache 只能改变计算复用方式，不能改变相同随机种子下的生成语义。

## 当前代码映射

| 组件 | 主要源码 |
| --- | --- |
| 配置与运行时 | `src/tinyllm/config.py`、`runtime.py` |
| Tokenizer | `src/tinyllm/tokenizer/` |
| 数据与缓存 | `src/tinyllm/data.py`、`data_cache.py`、`prepare_data.py` |
| 模型 | `src/tinyllm/model/` |
| 训练与恢复 | `src/tinyllm/train.py`、`checkpoint.py` |
| 评估与生成 | `src/tinyllm/evaluate.py`、`generate.py` |

## 端到端实现顺序

1. 从训练语料训练并保存 Tokenizer。
2. 根据语料内容、切分规则和 Tokenizer 状态计算数据指纹。
3. 构建或加载只读 mmap Token Cache。
4. 用同一 `TokenBatcher` 接口向 Bigram 或 TinyGPT 提供训练样本。
5. 训练中周期性记录指标、执行确定性验证并原子保存 Checkpoint。
6. 评估或生成时从 Checkpoint 内嵌状态重建配置、Tokenizer 和模型。

## 边界与演进原则

新功能应挂在稳定边界上，而不是穿透多层修改。例如新的 Tokenizer 只需满足统一契约；新的模型只要接受 `[B,T]` 并输出 `[B,T,V]`；新的推理优化必须先与参考路径做 logits 或 Token 级等价验证。这样可以先证明正确，再讨论性能。

