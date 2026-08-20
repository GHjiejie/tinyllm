# KV Cache 增量解码

## 功能定位

KV Cache 保存 TinyGPT 每一层历史 Token 的 Key 和 Value。生成新 Token 时只计算新位置的 Q/K/V，再把新 K/V 追加到缓存，从而避免每一轮重复处理整个前缀。

## 架构图

```mermaid
flowchart LR
    prompt[Prompt Token] --> prefill[一次完整 Prefill]
    prefill --> promptLogits[最后位置 logits]
    prefill --> layerCaches[每层 K V Cache]
    promptLogits --> sample[采样新 Token]
    sample --> capacity{缓存长度小于 context length}
    capacity -->|是| oneToken[只输入新 Token]
    layerCaches --> incremental[每层拼接新 K V]
    oneToken --> incremental
    incremental --> nextLogits[新位置 logits]
    incremental --> updatedCaches[更新后的每层 Cache]
    updatedCaches --> layerCaches
    nextLogits --> sample
    capacity -->|否| slidingWindow[取最近完整上下文]
    slidingWindow --> rebuild[重新 Prefill 并重建 Cache]
    rebuild --> nextLogits
    rebuild --> layerCaches
```

## 为什么只缓存 K 和 V

历史 Token 的 K/V 只由历史隐藏状态决定，在后续解码中不再变化；新 Token 的 Q 代表“当前查询”，每一轮都不同，所以不能缓存复用。单层缓存形状是：

```text
K, V: [B, H, T_cached, D]
```

整个模型的 `PastKeyValues` 是与 Transformer Block 数量相同的 tuple。

## 计算收益

无缓存生成第 `t` 个新 Token 时，需要再次输入最多 `t + prompt_length` 个 Token。未超过上下文上限时，累计模型输入 Token 数近似平方增长。缓存路径除一次 prefill 外，每轮只输入 1 个新 Token，累计输入 Token 数近似线性增长。

Attention 仍需让新查询与全部历史 K 做点积，因此单步不是常数复杂度；节省的是历史 Token 的 embedding、Block、QKV 和 MLP 重算。

## Prefill 与增量 Decode

```mermaid
sequenceDiagram
    participant Generator as 生成器
    participant GPT as TinyGPT
    participant Attention as 每层 Attention
    Generator->>GPT: Prompt 全序列 use_cache true
    GPT->>Attention: 无历史缓存的 Prefill
    Attention-->>GPT: 输出与完整 K V
    GPT-->>Generator: logits 与 PastKeyValues
    Generator->>Generator: 采样一个 Token
    Generator->>GPT: 单 Token 加 PastKeyValues
    GPT->>Attention: past K V 加当前 K V
    Attention-->>GPT: 新位置输出与更新 K V
    GPT-->>Generator: 新 logits 与更新缓存
```

## 位置编码与 Mask 偏移

增量 Token 的绝对位置必须从 `past_length` 开始。Attention Mask 的查询行也必须按相同偏移切片。若二者任何一个从 0 重启，缓存路径都会与完整前缀路径产生不同 logits。

## 上下文满时为何重建

TinyGPT 使用学习到的绝对位置 Embedding。若简单删除最旧缓存，保留下来的 K/V 仍编码旧绝对位置，不能直接当作滑动窗口中从 0 重新排列的 Token。当前正确性优先的策略是：缓存达到 `context_length` 后，取最近完整窗口并重新 prefill，重建所有层缓存。

## 能力协商与统计

模型通过 `supports_kv_cache` 声明能力：TinyGPT 为 true，Bigram 为 false。生成结果区分：

- `kv_cache_requested`：调用方是否请求；
- `used_kv_cache`：本次是否实际使用；
- `kv_cache_fallback_reason`：为何回退参考路径；
- `model_forward_calls`、`model_input_tokens`、`cache_rebuilds`：实际工作量证据。

## 设计不变量

- Prefill logits 必须等于普通完整前向 logits。
- 单 Token decode 的最后 logits 必须等于同前缀参考路径。
- 所有层缓存必须有相同历史长度，并匹配 Batch、dtype 和 device。
- 缓存路径与参考路径在固定 seed 下必须生成相同 Token。
- 上下文满时必须完整重建，不能悄悄使用错误的位置语义。
- 不支持缓存的模型应显式回退而不是失败或伪报加速。

## 源码与验证

- 实现：`src/tinyllm/model/attention.py`、`model/gpt.py`、`generate.py`
- 重点测试：prefill/decode parity、非法缓存拒绝、工作量降低、滑动窗口重建、Bigram 回退、随机采样等价、零 Token 使用语义

