# Checkpoint 与精确恢复

## 功能定位

Checkpoint v2 不只是模型权重文件，而是一份训练状态快照和身份声明。它既支持评估与生成，也能在满足严格条件时让“中断后继续训练”与“连续训练”在 CPU 上位级一致。

## Checkpoint 架构图

```mermaid
flowchart LR
    model[模型参数] --> payload[Checkpoint v2 payload]
    optimizer[Optimizer 状态] --> payload
    progress[step 和 tokens seen] --> payload
    config[有效配置和恢复签名] --> payload
    tokenizer[Tokenizer 状态和指纹] --> payload
    dataIdentity[数据指纹] --> payload
    runtimeIdentity[设备 dtype Torch 确定性设置] --> payload
    rng[Python Torch CUDA MPS 和 Batcher RNG] --> payload
    metadata[best loss Git revision] --> payload
    payload --> temporary[同路径临时文件]
    temporary --> atomicReplace[原子替换目标 pt]
```

## 精确恢复为什么困难

相同权重并不足以保证下一步相同。后续轨迹还依赖：

- AdamW 的动量和二阶矩；
- 下一批训练窗口由哪个 RNG 状态产生；
- dropout 等模型随机数；
- 数据内容和 Tokenizer ID 语义；
- 学习率、weight decay、梯度裁剪和剩余 step；
- 设备、PyTorch 版本和确定性相关运行参数。

TinyLLM 把这些因素分别固化为状态或可验证身份。

## 恢复验证顺序

```mermaid
flowchart LR
    load[以 CPU 加载 Checkpoint] --> schema[验证格式和必需字段]
    schema --> tokenizerCheck[验证 Tokenizer 指纹]
    tokenizerCheck --> modelCheck[验证模型有效配置]
    modelCheck --> targetCheck[验证 checkpoint step 不超过目标]
    targetCheck --> dataCheck[验证数据指纹]
    dataCheck --> signatureCheck[验证优化轨迹签名]
    signatureCheck --> environmentCheck[验证运行环境身份]
    environmentCheck --> batcherCheck[验证私有 Batcher RNG]
    batcherCheck --> loadStates[加载模型和 Optimizer 状态]
    loadStates --> restoreRng[恢复全局与私有 RNG]
    restoreRng --> continueTraining[从下一 step 继续]
```

先验证身份，再加载训练状态，可避免在不兼容状态上做一半恢复后才失败。

## v2 关键字段

| 类别 | 代表字段 |
| --- | --- |
| 格式 | `format_version`、`schema_revision` |
| 模型与优化器 | `model_state`、`optimizer_state` |
| 进度 | `step`、`tokens_seen`、`best_validation_loss` |
| 实验 | 解析后的 `config`、`resume_signature` |
| 语义身份 | 内嵌 `tokenizer`、`tokenizer_fingerprint`、`data_fingerprint` |
| 运行身份 | `resume_environment`、`torch_version`、`git_revision` |
| 随机状态 | Python、CPU Torch、CUDA、MPS、训练 Batcher RNG |

## 三种恢复语义

| 模式 | 允许条件 | 声明 |
| --- | --- | --- |
| 严格精确恢复 | v2 的数据、签名、环境和 Batcher RNG 全部匹配 | `exact_resume=true` |
| 非精确继续 | 数据仍匹配，但轨迹签名/环境/RNG 证据有差异，且显式传入允许标志 | `exact_resume=false` 并记录原因 |
| Legacy 继续 | v0.1 无数据指纹，且显式允许 legacy | `data_identity_verified=false` |

非精确标志不会绕过模型、Tokenizer 或数据指纹不匹配；它只允许不再声称位级等价的继续训练。

## 原子保存

Checkpoint 先保存到 `destination.tmp`，成功后用 `os.replace` 原子替换目标路径。这样进程在写入中途退出时，旧 Checkpoint 仍可用，不会留下一个看似存在但只写了一部分的新文件。

## 设计不变量

- Tokenizer 匹配必须基于完整状态指纹，不能基于路径或词表大小。
- 精确恢复签名只包含会决定后续优化轨迹的设置，观测间隔可与轨迹身份分离。
- v2 严格恢复必须有可用的私有 Batcher RNG 状态。
- 恢复全局 RNG 必须发生在加载验证通过之后、继续采样之前。
- Legacy 路径必须显式授权并保留较弱证据的可见记录。
- `torch.load(weights_only=False)` 只应处理可信的本地 Checkpoint，当前不是不可信文件沙箱。

## 源码与验证

- 实现：`src/tinyllm/checkpoint.py`、`src/tinyllm/train.py`
- 重点测试：状态往返、logits 相同、Tokenizer 拒绝、数据/配置/环境漂移拒绝、损坏 RNG 拒绝、连续与中断训练递归 `torch.equal`

