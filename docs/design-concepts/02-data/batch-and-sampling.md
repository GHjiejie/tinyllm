# Next-token Batch 与采样

## 功能定位

`TokenBatcher` 把一维 Token 流转换为固定长度的右移监督样本，为训练提供可复现的随机 Batch，为验证提供确定性的顺序 Batch。

## 架构图

```mermaid
flowchart LR
    tokenStream[一维 Token 流] --> startPolicy{Batch 模式}
    privateRng[私有 CPU Generator] --> randomStarts[随机起点]
    startPolicy -->|训练| randomStarts
    startPolicy -->|验证| sequentialStarts[按 context length 顺序起点]
    randomStarts --> windows[索引长度 T 加 1 的窗口]
    sequentialStarts --> windows
    windows --> inputSlice[x 为前 T 个 Token]
    windows --> targetSlice[y 为后 T 个 Token]
    inputSlice --> deviceTransfer[传到目标设备]
    targetSlice --> deviceTransfer
    deviceTransfer --> modelBatch[形状 B T]
```

## 核心原理

对任一起点 $i$ 和上下文长度 $T$：

$$
x = s_{i:i+T}, \qquad y = s_{i+1:i+T+1}
$$

因此 `x[:, t]` 的训练目标就是 `y[:, t]`，每个窗口一次提供 `T` 个 next-token 监督位置。合法最大起点为 `len(tokens) - T - 1`，保证最后一个输入仍有后继 Token。

## 当前实现思路

1. 构造时验证 Token 流为一维且至少包含 `context_length + 1` 个 Token。
2. 每个 Batcher 拥有独立的 CPU `torch.Generator`，训练和全局随机状态解耦。
3. 训练调用 `sample`，从闭区间 `[0, max_start]` 均匀采样起点。
4. 验证调用 `sequential_batches`，以 `context_length` 为步长生成不打乱的起点，并支持限制 Batch 数。
5. 内存 Tensor 路径逐窗口切片；mmap 路径一次构造 NumPy 索引矩阵，只把命中的小窗口转换为 `int64` Tensor。
6. 最后才把 `x` 和 `y` 移到 CPU、CUDA 或 MPS，避免整份语料常驻加速设备。

## 随机状态与精确恢复

训练 Batch 的起点序列会改变参数更新轨迹。仅恢复 PyTorch 全局 RNG 不够，因为 Batcher 使用私有 Generator。`rng_state()` 和 `set_rng_state()` 因此是 Checkpoint 精确恢复的一部分。

```mermaid
sequenceDiagram
    participant Trainer as 训练器
    participant Batcher as TokenBatcher
    participant Checkpoint as Checkpoint
    Trainer->>Batcher: sample batch
    Batcher-->>Trainer: x 和 y
    Trainer->>Batcher: 读取私有 RNG state
    Trainer->>Checkpoint: 保存 state
    Checkpoint-->>Trainer: 恢复时返回 state
    Trainer->>Batcher: 设置私有 RNG state
    Trainer->>Batcher: 继续 sample
```

## 设计不变量

- `x` 与 `y` 的形状必须相同且为 `[B,T]`。
- `y` 必须严格等于同一原始窗口向右移动一位，不能单独采样。
- 训练随机性在相同 seed 和相同调用序列下必须复现。
- 验证 Batch 的顺序不得依赖全局 RNG。
- mmap 与内存路径必须产生同样的 Token 值与 dtype。
- 恢复训练前必须恢复私有采样器状态。

## 扩展思路

未来可加入文档感知 packing、变长 Batch 或 curriculum sampling，但需要显式定义跨文档 mask、padding loss mask 和可恢复的 sampler 状态。当前固定窗口设计用较少机制换取更强的可验证性。

## 源码与验证

- 实现：`src/tinyllm/data.py` 中的 `TokenBatcher` 与 `build_batchers`
- 重点测试：右移关系、种子复现、RNG 状态恢复、验证确定性、mmap Batch

