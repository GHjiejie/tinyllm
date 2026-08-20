# 自回归生成与采样

## 功能定位

生成器从 Checkpoint 重建模型和 Tokenizer，把 Prompt 编码后循环预测下一个 Token，并支持 greedy、temperature、top-k、top-p、固定随机种子、EOS 停止和上下文窗口截断。

## 架构图

```mermaid
flowchart LR
    checkpoint[Checkpoint] --> rebuild[重建模型和 Tokenizer]
    prompt[Prompt 文本] --> encode[Tokenizer encode]
    encode --> context[截取最近 context length]
    rebuild --> forward[模型前向]
    context --> forward
    forward --> lastLogits[最后位置 logits]
    lastLogits --> temperature[Temperature 缩放]
    temperature --> topK[可选 Top-k 过滤]
    topK --> topP[可选 Top-p 过滤]
    topP --> choose{Greedy 或随机采样}
    choose --> nextToken[下一个 Token]
    nextToken --> stop{EOS 或达到长度上限}
    stop -->|否| context
    stop -->|是| decode[Tokenizer decode]
    decode --> result[文本和生成统计]
```

## 自回归原理

每轮只使用最后位置的 logits：

$$
x_{t+1}\sim P(\cdot\mid x_{\max(0,t-C+1):t})
$$

其中 $C$ 是上下文长度。新 Token 追加到序列后成为下一轮输入。模型本身只提供条件分布，生成策略决定如何从该分布中选择 Token。

## 采样策略

### Greedy

选择最大 logit：

$$
x_{t+1}=\arg\max_i z_i
$$

完全确定，但容易陷入重复或局部高概率模式。

### Temperature

先计算 $z'_i=z_i/\tau$。`τ < 1` 让分布更尖锐，`τ > 1` 让分布更平坦。当前要求 `temperature > 0`。

### Top-k

只保留 logit 最大的 `k` 个候选，其余设为负无穷。它限制候选数量，但不感知概率质量。

### Top-p

按概率从高到低排序，保留累计概率首次达到 `p` 的最小候选集合。实现保证最高概率 Token 永远被保留，再把过滤结果散射回原词表顺序。

当前过滤顺序是 temperature → top-k → top-p，最后才做 Softmax 和 `multinomial`。

## 当前实现思路

1. Prompt 可选增加 BOS；空 Prompt 没有 Token 时必须退化到 BOS，否则报错。
2. 调用统一 `set_seed`，CPU/CUDA 额外建立设备匹配的私有采样 Generator。
3. 暂存模型原始 train/eval 状态，生成期间使用 eval 和 inference mode，结束后恢复。
4. 对不支持 KV Cache 的模型自动走全前缀路径；TinyGPT 默认走缓存路径。
5. 每轮生成后若命中 EOS 立即停止，否则继续直到 `max_new_tokens`。
6. 返回完整文本、新生成文本、完整/新增 Token IDs，以及 Cache 是否请求/使用、前向次数、输入 Token 工作量和重建次数。

## 设计不变量

- 过滤输入必须是 `[B,V]`，参数范围非法应立即拒绝。
- Top-p 必须至少保留一个 Token。
- 固定模型、Prompt、采样配置、设备和 seed 时，采样结果应复现。
- `max_new_tokens=0` 时不能声称实际使用了 KV Cache。
- 解码新增文本必须只使用 Prompt 之后的 Token ID，不能用字符串切片猜边界。
- 生成完成或异常退出后必须恢复模型原训练状态。

## 源码与验证

- 实现：`src/tinyllm/generate.py` 中的 `filter_logits`、`sample_next_token`、`generate_tokens`、`generate_from_checkpoint`
- 重点测试：greedy、top-k、top-p、种子复现、非法参数、端到端生成、缓存与参考路径结果一致

