# TinyLLM 功能设计概念库

本目录把 TinyLLM 的设计拆成可独立阅读的功能文档。每篇文档都回答四个问题：这个功能解决什么问题、背后的原理是什么、在当前仓库中如何实现、下一步可以怎样演进。当前实现基线为 v0.3；路线图能力均标记为提案，不描述成已经实现。

## 阅读路径

```mermaid
flowchart LR
    goal[理解完整语言模型链路] --> overview[系统总览]
    overview --> tokenization[Tokenization]
    tokenization --> data[数据工程]
    data --> model[模型结构]
    model --> training[训练与恢复]
    training --> inference[评估与推理]
    inference --> quality[验证策略]
    quality --> roadmap[演进路线]
```

建议第一次按编号顺序阅读；定位问题时可以直接从下表进入对应功能。

## 文档地图

| 层级 | 功能 | 设计文档 | 实现状态 |
| --- | --- | --- | --- |
| 00 | 系统边界与端到端链路 | [系统总览](00-overview/system-overview.md) | 已实现 |
| 01 | Tokenizer 统一契约 | [Tokenizer 契约](01-tokenization/tokenizer-contract.md) | 已实现 |
| 01 | Unicode 字符级编码 | [字符级 Tokenizer](01-tokenization/character-tokenizer.md) | 已实现 |
| 01 | UTF-8 Byte-level BPE | [Byte-BPE Tokenizer](01-tokenization/byte-bpe-tokenizer.md) | 已实现 |
| 02 | 语料读取、边界与划分 | [语料与数据切分](02-data/corpus-and-split.md) | 已实现 |
| 02 | 内容寻址的二进制缓存 | [Token Cache](02-data/token-cache.md) | 已实现 |
| 02 | Next-token 窗口与 Batch | [Batch 与采样](02-data/batch-and-sampling.md) | 已实现 |
| 03 | 最小语言模型基线 | [Bigram 基线](03-model/bigram-baseline.md) | 已实现 |
| 03 | Decoder-only 主干 | [TinyGPT 主干](03-model/tinygpt-backbone.md) | 已实现 |
| 03 | 因果多头自注意力 | [Causal Attention](03-model/causal-attention.md) | 已实现 |
| 04 | 优化、学习率与指标 | [训练循环](04-training/optimization-loop.md) | 已实现 |
| 04 | 状态持久化与恢复 | [Checkpoint 与精确恢复](04-training/checkpoint-and-resume.md) | 已实现 |
| 04 | 验证集与可观测性 | [评估与观测](04-training/evaluation-and-observability.md) | 已实现 |
| 05 | 自回归解码与采样 | [生成与采样](05-inference/autoregressive-sampling.md) | 已实现 |
| 05 | 增量解码加速 | [KV Cache](05-inference/kv-cache.md) | 已实现 |
| 06 | 实验配置、设备与随机性 | [配置与运行时](06-platform/configuration-and-runtime.md) | 已实现 |
| 07 | 正确性与回归验证 | [验证策略](07-quality/verification-strategy.md) | 已实现 |
| 08 | 后续能力选择与顺序 | [演进路线](08-roadmap/evolution.md) | 概念设计 |

## 分层目录

```text
design-concepts/
├── 00-overview/       系统边界、组件关系、端到端数据流
├── 01-tokenization/   文本与 Token ID 之间的可逆映射
├── 02-data/           数据身份、切分、缓存、训练窗口
├── 03-model/          Bigram、TinyGPT、Attention
├── 04-training/       优化、评估、Checkpoint、精确恢复
├── 05-inference/      自回归生成、采样、KV Cache
├── 06-platform/       配置、设备、随机性、运行时工具
├── 07-quality/        单元、性质、集成与端到端验证
└── 08-roadmap/        尚未实现的演进方向与前置条件
```

## 文档约定

- “当前实现”只引用 `src/tinyllm/` 中已经存在的能力。
- “设计不变量”表示修改实现时仍应保持的正确性约束。
- “实现思路”描述模块边界、主要数据结构和关键步骤，不替代源码 API 文档。
- “演进方向”属于设计建议，不代表当前承诺或完成状态。
- Mermaid 图的箭头表示主要数据流或控制流，省略异常栈和非关键辅助调用。

## 与仓库其他文档的关系

- [REQUIREMENTS.md](../../REQUIREMENTS.md)：稳定版的功能需求和验收标准。
- [系统架构](../SYSTEM_ARCHITECTURE.md)：v0.3 的集中式详细架构说明。
- [PRD v0.2](../PRD-v0.2.md)：缓存、精确恢复和 KV Cache 的产品范围。
- [PRD v0.3](../PRD-v0.3.md)：现代 Decoder 组件和滚动 KV Cache 的产品范围。
- [产品版本路线](../PRODUCT_ROADMAP.md)：v0.4-v0.8 提案、依赖关系和发布 Gate。
- [验证记录](../VERIFICATION.md)：实现到自动化测试与实测结果的证据映射。
