# Bigram 语言模型基线

## 功能定位

Bigram 是 TinyLLM 的最小可训练语言模型。它只根据当前位置 Token 预测下一个 Token，用一个 `V × V` 的 Embedding 表完成全部计算。它的价值不是生成质量，而是用最低模型复杂度验证 Tokenizer、Batch、loss、优化器、Checkpoint、评估和生成链路。

## 架构图

```mermaid
flowchart LR
    inputIds[输入 ID B T] --> lookup[Embedding 查表 V 到 V]
    lookup --> logits[logits B T V]
    logits --> loss[与右移 targets 做交叉熵]
    logits --> sampler[选择下一个 Token]
    optimizer[AdamW] --> lookup
```

## 核心原理

Bigram 假设：

$$
P(x_{t+1}\mid x_{\le t}) \approx P(x_{t+1}\mid x_t)
$$

参数矩阵 $W \in \mathbb{R}^{V \times V}$ 的第 $i$ 行就是“当前 Token 为 $i$ 时，下一个 Token 的未归一化分数”。PyTorch `nn.Embedding(V, V)` 正好实现按 Token ID 选择对应行。

## 当前实现思路

1. 构造时验证 `vocab_size > 0`。
2. 创建 `token_embedding = nn.Embedding(vocab_size, vocab_size)`。
3. 权重使用均值 0、标准差 0.02 的正态分布初始化。
4. `forward` 只接受 `[B,T]`，直接返回 `[B,T,V]`。
5. 声明 `supports_kv_cache = False`，生成器自动使用全前缀参考路径。

## 为什么保留与 TinyGPT 相同输出契约

如果基线模型也输出 `[B,T,V]`，训练器无需特殊 loss，评估器无需特殊指标，生成器也只需要读取最后位置 logits。模型构造工厂是唯一需要根据 `model.type` 分支的地方。这种替换能力可区分“数据/训练链路错误”和“Transformer 实现错误”。

## 设计不变量

- 输出形状必须与 TinyGPT 完全一致。
- 每个位置的 logits 只依赖该位置的 Token ID。
- 不支持 KV Cache 时必须显式声明能力，而不是让推理路径猜测模型类型。
- 基线不能绕过正常 Checkpoint、评估或生成流程。

## 参数量与限制

Bigram 参数量为 $V^2$。词表较大时它不一定比一个很小的、共享 embedding 的 Transformer 更省参数；同时它完全无法利用长程上下文。它适合作为管线正确性基线，不是规模扩展方向。

## 源码与验证

- 实现：`src/tinyllm/model/bigram.py`、`src/tinyllm/model/__init__.py`
- 重点测试：Bigram/TinyGPT 输出形状一致、初始 loss、端到端训练恢复评估生成、KV Cache 能力回退

