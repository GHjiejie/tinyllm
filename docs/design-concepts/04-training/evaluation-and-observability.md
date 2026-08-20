# 评估与可观测性

## 功能定位

评估功能以确定性顺序遍历验证窗口，计算按 Token 加权的平均交叉熵和困惑度。可观测性功能把实验身份、训练动态、验证结果和资源指标写成逐行 JSON，便于人读、脚本处理和跨实验比较。

## 架构图

```mermaid
flowchart LR
    checkpoint[Checkpoint] --> rebuild[重建配置 Tokenizer 和模型]
    validationData[验证 Token Cache] --> sequentialBatcher[确定性顺序 Batch]
    rebuild --> evalMode[切换 eval 模式]
    sequentialBatcher --> evalMode
    evalMode --> batchLoss[逐 Batch 交叉熵]
    batchLoss --> weightedMean[按 target Token 数加权]
    weightedMean --> metrics[loss 和 perplexity]
    metrics --> cliJson[评估 CLI JSON]
    trainEvents[训练运行事件] --> jsonl[JSONL Logger]
    validationEvents[验证事件] --> jsonl
    runtimeEvents[吞吐与设备内存] --> jsonl
```

## 验证原理

验证 loss 必须使用不参与梯度更新的数据，并在 `model.eval()` 与 `torch.inference_mode()` 下计算。若最后一个 Batch 大小不同，简单平均各 Batch loss 会给小 Batch 过高权重，所以实现累加：

$$
L_{val}=\frac{\sum_i L_i N_i}{\sum_i N_i}
$$

其中 $N_i$ 是第 $i$ 个 Batch 的目标 Token 数。

困惑度定义为：

$$
\operatorname{PPL}=e^{L_{val}}
$$

`safe_perplexity` 在指数可能溢出时返回无穷，而不是抛出浮点异常。

## 当前评估实现思路

1. 从 Checkpoint 内嵌配置和 Tokenizer 状态重建实验，不依赖外部 Tokenizer 文件语义。
2. 验证 Tokenizer 指纹并以实际词表大小建立模型。
3. 重建与训练时同身份的数据 Batcher。
4. 使用 `sequential_batches` 和 `eval_batches` 上限得到确定性样本集合。
5. 完成后恢复模型调用前的 train/eval 状态。
6. 返回 Checkpoint、step、tokens_seen、设备、loss、perplexity、参数报告和数据缓存统计。

## JSONL 事件模型

| 事件 | 关键内容 |
| --- | --- |
| `run_start` | 实验名、设备、dtype、恢复声明、参数量、数据与缓存统计 |
| `train` | step、tokens_seen、loss、perplexity、学习率、梯度范数、吞吐、设备内存 |
| `validation` | step、loss、perplexity、best loss、是否改善 |
| `run_end` | 最终 step、tokens_seen、best loss、latest Checkpoint 路径 |

Logger 同时输出 stdout 并追加到文件，每条记录立即 flush，降低异常退出时丢失最近观测的风险。

## 吞吐测量

CUDA 和 MPS 的算子通常异步执行。记录 wall-clock 吞吐前必须同步设备，否则测到的只是命令提交速度。当前以日志区间累计 Token 数除以同步后的经过时间得到 `tokens_per_second`。

## 设计不变量

- 验证 Batch 顺序和内容必须在相同数据身份下固定。
- 评估不能更新梯度、Optimizer 或训练 Batcher RNG。
- loss 聚合必须按目标 Token 数加权。
- JSONL 每行必须是独立完整 JSON 对象，便于流式恢复和解析。
- `best.pt` 的判断只使用验证 loss，不使用训练 loss。
- 设备内存不可用时应返回 `null`，不能伪造为 0。

## 源码与验证

- 实现：`src/tinyllm/evaluate.py`、`src/tinyllm/train.py`、`src/tinyllm/runtime.py`
- 重点测试：验证 Batch 确定性、端到端 evaluate、Checkpoint 元数据、实测 JSONL 与 CLI smoke 记录

