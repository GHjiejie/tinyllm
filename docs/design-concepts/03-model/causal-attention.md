# Causal Multi-head Self-Attention

## 功能定位

因果多头自注意力让每个位置聚合自己和过去位置的信息，同时严格阻止访问未来位置。TinyLLM 显式实现 Q、K、V 投影、拆头、缩放点积、因果遮罩、Softmax、Value 聚合和输出投影，不用融合 Attention 隐藏核心过程。

## 计算架构图

```mermaid
flowchart LR
    input[输入 B T C] --> qkv[一次 Linear 投影到 3C]
    qkv --> splitQ[Q B H T D]
    qkv --> splitK[K B H T D]
    qkv --> splitV[V B H T D]
    pastK[历史 K] --> concatK[沿时间维拼接]
    splitK --> concatK
    pastV[历史 V] --> concatV[沿时间维拼接]
    splitV --> concatV
    splitQ --> scores[Q 乘 K 转置]
    concatK --> scores
    scores --> scale[除以 sqrt D]
    causalMask[因果 Mask 偏移切片] --> masked[遮蔽未来位置]
    scale --> masked
    masked --> softmax[float32 Softmax 后转回原 dtype]
    softmax --> weighted[权重乘 V]
    concatV --> weighted
    weighted --> mergeHeads[合并多头 B T C]
    mergeHeads --> outputProjection[输出投影和 Dropout]
```

## 核心原理

单头缩放点积 Attention：

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_h}}+M\right)V
$$

其中 $M_{ij}=0$ 当 $j\le i$，否则为一个极小值。除以 $\sqrt{d_h}$ 防止维度增大时点积方差过大，避免 Softmax 过早饱和。

多头把通道维 `C` 拆成 `H` 个 `D = C/H` 的子空间，各头独立建立位置关系，再拼接回 `C` 维。

## 张量形状

| 阶段 | 形状 |
| --- | --- |
| 输入 | `[B,T,C]` |
| 合并 QKV | `[B,T,3C]` |
| 拆头后的 Q/K/V | `[B,H,T,D]` |
| 缓存后的 K/V | `[B,H,T_total,D]` |
| Attention scores | `[B,H,T_new,T_total]` |
| 合并头输出 | `[B,T_new,C]` |

## 缓存偏移下的因果 Mask

当已有 `past_length` 个缓存位置、新输入长度为 `T_new` 时，查询实际对应位置区间 `[past_length, past_length + T_new)`。因此从预注册的下三角 Mask 中取：

```text
rows = past_length : total_length
cols = 0           : total_length
```

这样增量查询可看到全部历史和当前时刻，但仍看不到同一批新输入中的未来位置。

## 当前实现思路

1. 一个 Linear 同时计算 QKV，再 `chunk(3)`，减少重复模块并保持显式可读。
2. 使用 `view` 和 `transpose` 拆头；聚合后 `transpose`、`contiguous`、`view` 合并。
3. 因果 Mask 在构造时注册为 buffer，随设备移动但不参与优化。
4. 被遮蔽位置填为当前 dtype 可表示的最小值。
5. Softmax 暂时提升到 float32，再转回查询 dtype，提高低精度下的数值稳定性。
6. K/V Cache 必须匹配 Batch、头数、head_dim、dtype 和 device。

## 设计不变量

- `d_model` 必须可被 `n_heads` 整除。
- Mask 必须在 Softmax 之前应用。
- 普通模式下位置 `t` 的输出不能依赖任何 `>t` 的输入。
- 有缓存和无缓存对同一有效上下文的最后位置 logits 必须数值一致。
- 缓存只能拼接 K/V，不能复用随当前查询变化的 Q。
- 缓存加当前序列不能超过预注册 Mask 的上下文长度。

## 源码与验证

- 实现：`src/tinyllm/model/attention.py`
- 重点测试：未来 Token 不影响过去 logits、KV prefill/decode 等价、错误形状/dtype/device/长度缓存被拒绝

