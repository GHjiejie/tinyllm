# TinyGPT Decoder-only 主干

## 功能定位

TinyGPT 是一个 GPT-2 风格的 Pre-Norm Decoder-only Transformer。它把 Token 和绝对位置映射到隐藏向量，通过多层因果 Attention 与 MLP 建模上下文，最后输出每个位置对整个词表的 logits。

## 架构图

```mermaid
flowchart LR
    inputIds[输入 ID B T] --> tokenEmbedding[Token Embedding]
    positions[绝对位置 offset 到 offset 加 T] --> positionEmbedding[Position Embedding]
    tokenEmbedding --> add[逐元素相加]
    positionEmbedding --> add
    add --> embeddingDropout[Embedding Dropout]
    embeddingDropout --> blockStack[N 个 Transformer Block]
    blockStack --> finalNorm[Final LayerNorm]
    finalNorm --> lmHead[LM Head]
    lmHead --> logits[logits B T V]
    blockStack --> layerCaches[可选每层 K V Cache]
```

单个 Block：

```mermaid
flowchart LR
    input[隐藏状态 x] --> attentionNorm[LayerNorm]
    attentionNorm --> attention[Causal Multi-head Attention]
    input --> attentionAdd[残差相加]
    attention --> attentionAdd
    attentionAdd --> mlpNorm[LayerNorm]
    mlpNorm --> up[Linear d 到 d_ff]
    up --> gelu[GELU]
    gelu --> down[Linear d_ff 到 d]
    down --> dropout[Dropout]
    attentionAdd --> mlpAdd[残差相加]
    dropout --> mlpAdd
    mlpAdd --> output[Block 输出]
```

## 核心原理

输入表示为：

$$
h_0 = E_{token}(x) + E_{pos}(0,1,\ldots,T-1)
$$

每个 Pre-Norm Block 执行：

$$
h' = h + \operatorname{Attention}(\operatorname{LN}(h))
$$

$$
h_{next} = h' + \operatorname{MLP}(\operatorname{LN}(h'))
$$

Pre-Norm 把归一化放在每个残差分支之前，通常比 Post-Norm 更易稳定训练。最终 LayerNorm 后用 LM Head 投影到词表维度。

## 当前实现思路

1. 配置验证 `d_model % n_heads == 0`，并限制正数层数、宽度、上下文长度和合法 dropout。
2. Token Embedding 形状为 `[V,d]`，位置 Embedding 形状为 `[context_length,d]`。
3. `ModuleList` 堆叠 `n_layers` 个相同结构但参数独立的 Block。
4. MLP 使用 `Linear(d,d_ff) -> GELU -> Linear(d_ff,d) -> Dropout`。
5. LM Head 无 bias；默认与 Token Embedding 共享权重，减少参数并让输入输出表示处于同一空间。
6. Linear 和 Embedding 权重使用标准差 0.02 的正态初始化，Linear bias 初始化为 0。
7. 普通前向返回 logits；`use_cache=True` 时同时返回与层数等长的 `PastKeyValues`。

## 权重共享

共享时：

```text
lm_head.weight is token_embedding.weight
```

它不是复制，而是同一个参数对象。因此参数统计必须去重，保存加载后也要由模型结构先重新建立共享关系，再加载 state dict。

## 设计不变量

- 输入必须是 `[B,T]`，输出必须是 `[B,T,V]`。
- 普通前向与无历史的缓存 prefill logits 必须一致。
- 总长度 `past_length + T` 不能超过上下文长度。
- 每层缓存数量、Batch 维和历史长度必须一致。
- 位置索引在增量解码时从 `past_length` 开始，不能每次重置为 0。
- 因果性由 Attention 保证：未来输入变化不能影响过去 logits。

## 参数和计算

主干参数主要来自 Token/位置 Embedding、每层 QKV/输出投影、两层 MLP 和 LayerNorm。全序列 Attention 的时间和注意力矩阵空间复杂度约为 `O(B * H * T^2 * head_dim)`；这也是上下文扩大时最先遇到的瓶颈。

## 源码与验证

- 实现：`src/tinyllm/model/gpt.py`、`block.py`、`mlp.py`
- 重点测试：形状、因果不变性、初始 loss、单 Batch 过拟合、精确参数量、KV prefill/decode 等价

