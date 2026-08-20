# 训练与优化循环

## 功能定位

训练循环把配置、Tokenizer、数据 Batcher 和模型组装成可重复实验，执行 next-token 交叉熵、反向传播、AdamW、梯度裁剪、学习率调度、验证、日志和 Checkpoint 保存。

## 架构图

```mermaid
flowchart LR
    config[YAML 配置] --> assemble[组装实验]
    tokenizer[Tokenizer JSON] --> assemble
    data[Token Cache 或内存 Token] --> batcher[训练 Batcher]
    assemble --> model[Bigram 或 TinyGPT]
    assemble --> optimizer[AdamW 参数组]
    batcher --> forward[前向 logits]
    model --> forward
    targets[右移 targets] --> loss[交叉熵]
    forward --> loss
    loss --> backward[反向传播]
    backward --> clip[梯度范数裁剪]
    clip --> optimizerStep[optimizer step]
    optimizer --> optimizerStep
    optimizerStep --> log[训练指标]
    optimizerStep --> evaluate[周期性验证]
    evaluate --> bestCheckpoint[更优时保存 best]
    optimizerStep --> latestCheckpoint[周期性和结束时保存 latest]
```

## Loss 原理

模型输出 `logits [B,T,V]`，目标为 `targets [B,T]`。实现把 Batch 与时间维展平：

$$
\mathcal{L} = -\frac{1}{BT}\sum_{b,t}\log P(y_{b,t}\mid x_{b,\le t})
$$

交叉熵内部完成 `log_softmax` 和负对数似然，既稳定又无需先显式计算概率。

## AdamW 参数分组

当前策略按参数维数区分权重衰减：

- `ndim >= 2` 的矩阵权重进入 decay 组；
- bias、LayerNorm 缩放等一维参数进入 no-decay 组。

AdamW 把权重衰减与梯度更新解耦，避免把它简单混入 loss 梯度。

## 学习率策略

支持常数学习率，或可选 warmup 加余弦衰减：

$$
lr(p)=lr_{min}+\frac{1+\cos(\pi p)}{2}(lr_{max}-lr_{min})
$$

其中 $p$ 是 warmup 结束后到 `max_steps` 的归一化进度。Warmup 阶段按 step 线性增长。

## 当前单步实现顺序

1. 计算本 step 学习率并写入所有 optimizer 参数组。
2. 从私有随机 Batcher 采样 `[B,T]` 的 inputs 和 targets。
3. `zero_grad(set_to_none=True)` 清空旧梯度。
4. 模型前向并计算 next-token 交叉熵。
5. `loss.backward()` 计算梯度。
6. 计算并裁剪全局梯度范数；未配置裁剪时上限为无穷。
7. `optimizer.step()` 更新参数。
8. 累计 `tokens_seen`，按间隔记录训练、验证和 Checkpoint。

## 训练状态机

```mermaid
stateDiagram-v2
    [*] --> Initialize
    Initialize --> ValidateResume: 提供 Checkpoint
    Initialize --> Running: 新实验
    ValidateResume --> Running: 身份与状态允许恢复
    ValidateResume --> Rejected: 严格条件不满足
    Running --> Logging: 命中日志间隔
    Logging --> Running
    Running --> Validating: 命中评估间隔
    Validating --> SaveBest: 验证 loss 改善
    Validating --> Running: 未改善
    SaveBest --> Running
    Running --> SaveLatest: 命中保存间隔或达到目标 step
    SaveLatest --> Running: 尚未结束
    SaveLatest --> Completed: 达到目标 step
    Rejected --> [*]
    Completed --> [*]
```

## 设计不变量

- Loss 输入形状不匹配必须立即报错。
- 每次参数更新只消费一个明确的 Batch，`tokens_seen` 增量等于 targets 元素数。
- 梯度裁剪发生在 backward 之后、optimizer step 之前。
- 验证必须临时切到 eval 模式，完成后恢复原训练状态。
- `best.pt` 表示最低已观测验证 loss，`latest.pt` 表示最近可恢复状态，两者语义不能混淆。
- 提前中断测试不能修改签名里的 `max_steps`，否则无法证明同轨迹恢复。

## 源码与验证

- 实现：`src/tinyllm/train.py`
- 重点测试：初始 loss、单 Batch 过拟合、端到端训练/恢复、精确恢复、配置漂移拒绝

