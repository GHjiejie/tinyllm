# Tokenizer 统一契约

## 功能定位

Tokenizer 是文本世界与模型整数世界之间的边界。统一契约让字符级 Tokenizer 和 Byte-BPE 可以互换，而数据、模型、训练和推理层不需要知道具体分词算法。

## 架构图

```mermaid
flowchart LR
    text[Python 字符串] --> encode[encode]
    encode --> tokenIds[Token ID 序列]
    tokenIds --> model[数据层或模型]
    tokenIds --> decode[decode]
    decode --> restoredText[恢复文本]
    trainingCorpus[训练语料] --> train[train]
    train --> tokenizerState[Tokenizer 状态]
    tokenizerState --> save[save 为 JSON]
    tokenizerJson[Tokenizer JSON] --> load[load]
    save --> tokenizerJson
    load --> tokenizerState
```

## 抽象接口

`Tokenizer` 抽象类定义：

- `train(corpus)`：从一个字符串或多文档迭代器学习状态。
- `encode(text, add_bos, add_eos)`：输出整数 ID 列表。
- `decode(ids, skip_special_tokens, errors)`：恢复文本。
- `vocab_size`：包含特殊 Token 的实际词表规模。
- `special_token_ids`：`bos`、`eos`、`pad`、`unk` 等语义名到 ID 的映射。
- `to_dict()`、`save()` 与加载分发：持久化重建所需的完整状态。

## 核心原理

模型并不理解字符或字节，只学习离散 ID 之间的统计关系。因此 Tokenizer 不只是前处理工具，它定义了：

- 词表的原子单位；
- 文本长度和训练计算量；
- 未登录内容的行为；
- 文档起止的语义；
- Checkpoint 中每一行 embedding 对应的真实含义。

只要 Tokenizer 的 ID 排列变化，即使 `vocab_size` 相同，模型参数的语义也会完全错位。因此 TinyLLM 把 Tokenizer 完整状态嵌入 Checkpoint，并用规范化 JSON 的 SHA-256 作为身份指纹。

## 设计不变量

1. 同一训练语料与同一配置必须得到确定性的 Tokenizer 状态。
2. 对声明可覆盖的文本，应满足 `decode(encode(text)) == text`。
3. 特殊 Token 的字符串和 ID 必须唯一、顺序稳定。
4. 保存的数据必须足够独立重建，不依赖训练语料再次存在。
5. 解码必须验证 ID 范围，不接受静默越界。
6. 训练、评估和生成必须使用与 Checkpoint 匹配的 Tokenizer 身份。

## 当前实现思路

1. `base.py` 提供抽象类、JSON 保存、类型分发和多文档规范化。
2. `tokenizer_from_dict` 根据 `type` 创建具体实现，当前支持 `char` 与 `byte_bpe`。
3. `ordered_special_tokens` 先按标准语义排序，再对扩展名称排序，从而稳定特殊 ID。
4. Tokenizer JSON 包含 `format_version`，为未来格式迁移保留显式边界。
5. 训练配置中的目标词表大小只是输入；模型最终使用 Tokenizer 报告的实际 `vocab_size`。

## 接入新 Tokenizer 的步骤

1. 实现 `Tokenizer` 全部抽象方法，并定义明确的格式版本。
2. 保证训练、编码、序列化的确定性。
3. 在 `tokenizer_from_dict` 和训练 CLI 中注册新类型。
4. 增加往返、特殊 Token、文档边界、保存加载和身份变化测试。
5. 用端到端测试证明新 Tokenizer 不要求重写数据、训练或生成链路。

## 源码与验证

- 实现：`src/tinyllm/tokenizer/base.py`、`src/tinyllm/checkpoint.py`
- 重点测试：`tests/test_tokenizer.py`、`tests/test_checkpoint.py`、`tests/test_end_to_end.py`

