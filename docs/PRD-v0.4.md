# TinyLLM v0.4 产品需求文档

> 在保留 FP32 教学训练路径和现有可复现语义的前提下，引入梯度累积、自动混合精度、可选编译与分阶段性能分析，建立可信的单机训练效率基线。

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 产品版本 | TinyLLM v0.4 |
| 建议 Python 包版本 | 0.4.0 |
| 文档版本 | v1.0-draft |
| 文档状态 | 待评审，尚未实现 |
| 基线版本 | v0.3 / Python 包 0.3.0 |
| 主线 | 单机训练效率 |
| 更新日期 | 2026-08-24 |

产品版本、Checkpoint 格式版本、Token Cache 格式版本继续独立演进。是否升级持久化格式由字段兼容性决定，不因产品版本变化自动升级。

## 2. 背景与问题

v0.3 已具备 classic/modern TinyGPT、严格恢复、KV Cache 和实验比较，但训练仍是单个物理 batch 的 FP32 eager 路径。正式配置受设备内存限制，modern 教学实现的实测吞吐也低于 classic：同一 CPU smoke 中训练吞吐约为 59,747 与 121,685 Token/s。

本版本先回答三个可验证问题：

1. 如何在不扩大峰值内存的情况下提高有效 batch？
2. 混合精度和编译是否在指定设备上带来真实收益？
3. 性能优化是否保持 loss、Checkpoint 和参考路径的正确性边界？

## 3. 版本目标

### 3.1 核心目标

1. 支持按 optimizer update 定义的梯度累积。
2. 支持可配置的 FP32、BF16 和 FP16 autocast；仅在需要时启用梯度缩放。
3. 支持可选 `torch.compile`，且保留 eager 参考路径。
4. 将数据等待、前向、反向、optimizer、评估和保存耗时分段记录。
5. 明确不同精度和后端下“精确恢复”与“可继续训练”的承诺。
6. 提供 eager/compile、FP32/混合精度、不同累积步数的可比报告。

### 3.2 成功标准

- `gradient_accumulation_steps=1`、`precision=fp32`、`compile.enabled=false` 时保持 v0.3 行为。
- 累积后的梯度与等价大 batch 参考结果在规定容差内一致。
- 非有限 loss 或梯度不会被静默提交为一次 optimizer update。
- Checkpoint 只在完整 update 边界保存，并能恢复 scheduler、optimizer、scaler 和 RNG 状态。
- 不支持的设备/精度组合在训练前给出明确错误或按显式 `fallback` 策略处理。
- benchmark 报告同时包含正确性、吞吐、峰值内存、环境和统计方法。

## 4. 非目标

- 不实现分布式训练、FSDP、ZeRO 或多机通信。
- 不重写 CUDA Kernel，不接入 FlashAttention。
- 不改变数据源格式和 Token Cache 分片布局；这些属于 v0.5。
- 不承诺混合精度与 FP32 位级相同。
- 不把 `torch.compile` 可用性视为所有平台的发布门禁。
- 不提供自动超参数搜索或远程实验平台。

## 5. 设计原则

1. **参考路径常驻**：FP32 eager 始终可用，优化路径不得覆盖教学实现。
2. **update 语义统一**：配置中的 `max_steps`、日志 step、scheduler step 和 checkpoint step 均指 optimizer update，不指 micro-batch。
3. **有效 Token 可计算**：所有吞吐和 batch 指标基于实际参与 loss 的 Token。
4. **能力先探测**：设备、dtype、autocast、GradScaler 和 compile 能力在模型训练前解析并记录。
5. **不伪造可复现性**：仅满足已验证条件时声明 exact resume。

## 6. 用户流程

### 6.1 FP32 兼容训练

```bash
uv run python -m tinyllm.train --config configs/tiny-gpt-modern.yaml
```

缺少 v0.4 字段时规范化为 FP32、无累积、eager。

### 6.2 混合精度与梯度累积

```yaml
training:
  batch_size: 8
  gradient_accumulation_steps: 4
  precision: bf16
  precision_fallback: error
  compile:
    enabled: false
```

有效序列 batch 为 `batch_size × gradient_accumulation_steps`，有效 Token/update 还应乘以 `context_length`，未来有 loss mask 后按真实有效 Token 计算。

### 6.3 性能分析与比较

```bash
uv run python -m tinyllm.benchmark \
  --config configs/tiny-gpt-modern.yaml \
  --profile configs/profiles/mps-bf16.yaml \
  --output artifacts/benchmarks/v0.4-mps-bf16.json \
  --markdown artifacts/benchmarks/v0.4-mps-bf16.md
```

## 7. 配置需求

### V04-CFG-001 训练效率字段

`TrainingConfig` 新增：

```yaml
training:
  gradient_accumulation_steps: 1
  precision: fp32          # fp32 | bf16 | fp16 | auto
  precision_fallback: error # error | fp32
  compile:
    enabled: false
    backend: default
    mode: default
    fullgraph: false
    dynamic: false
  profiler:
    enabled: false
    warmup_updates: 5
    active_updates: 20
    record_shapes: false
```

未知字段和非法枚举必须在模型构建前失败。`gradient_accumulation_steps >= 1`，profiler 的 warmup/active 值必须为非负/正整数。

### V04-CFG-002 有效配置

运行时必须生成并持久化 resolved execution profile，至少包括：请求和实际使用的 device、dtype、autocast、scaler、compile backend/mode、PyTorch 版本、有效 batch 和 Token/update。`auto` 的解析结果不可只保留为 `auto`。

### V04-CFG-003 轨迹身份

累积步数、precision、scaler 策略、有效 batch、compile 开关和 PyTorch/设备身份进入 resume signature。仅 profiler 开关不改变优化轨迹，可排除在轨迹签名之外但必须记录。

## 8. 梯度累积需求

### V04-ACC-001 Micro-batch 与 update

- 每个 micro-batch 执行 forward/backward。
- loss 在 backward 前除以累积步数；若有效 Token 数不等，按每个 micro-batch 的有效 Token 加权。
- 仅在累积窗口末尾执行 unscale、clip、optimizer step、scheduler step 和 zero grad。
- 日志中的 `step` 是已完成的 optimizer update，另记录单调递增的 `micro_step`。

### V04-ACC-002 不完整窗口

训练正常结束、用户中断或评估触发不得提交不完整累积窗口。v0.4 只允许在 update 边界保存可恢复 Checkpoint；收到终止信号时应完成当前 update 或丢弃未提交梯度，并在事件中记录行为。

### V04-ACC-003 梯度裁剪

裁剪必须发生在完整累积梯度形成且 AMP 梯度已 unscale 之后。记录裁剪前全局 norm、是否有限以及实际 clip threshold。

### V04-ACC-004 等价性

在 dropout=0、相同样本顺序和 FP32 CPU 条件下，`B × K` 的物理大 batch 与 `B` batch 累积 `K` 次的参数更新、optimizer 状态和 loss 必须在定义的浮点容差内一致。

## 9. 混合精度需求

### V04-AMP-001 Autocast 边界

模型前向和 loss 计算进入 autocast；数据索引、Token ID、优化器状态持久化、指标聚合和需要 FP32 的已有 Norm/RoPE 统计保持其既有精度语义。

### V04-AMP-002 GradScaler

- FP16 在后端支持时默认启用 scaler。
- BF16 默认不启用 scaler，除非能力表明确要求。
- scaler state 必须随训练 Checkpoint 保存和恢复。
- 发生 overflow 时跳过 optimizer/scheduler update，step 不递增，并记录 scale 和 skipped update。

### V04-AMP-003 数值安全

每个 update 检查 loss、梯度 norm 和关键指标是否有限。连续异常达到可配置但有上限的阈值后训练失败，不允许无限跳过。错误信息包含最近 step、dtype、device 和 scaler 状态，不输出训练数据正文。

### V04-AMP-004 设备矩阵

CPU、CUDA、MPS 分别维护已测试的 precision 能力。未验证的组合不得自动宣称支持；`precision_fallback=fp32` 时可回退，但必须产生 warning 事件并把 resolved precision 写入 Checkpoint。

## 10. 编译需求

### V04-CMP-001 可选编译边界

仅编译模型 forward/loss 所需的稳定计算图，不编译数据读取、日志、Checkpoint 和采样器。编译前后的参数命名与 `state_dict` 读写必须保持稳定。

### V04-CMP-002 失败策略

显式启用 compile 时，默认失败即终止；如未来增加 fallback，必须由配置显式开启并记录图中断/回退原因。不得在用户不知情时退回 eager 并报告 compile 性能。

### V04-CMP-003 Correctness gate

同一权重和输入下，eager/compiled logits、loss 和梯度在 dtype 对应容差内一致。benchmark 的编译耗时与稳态耗时分开报告。

## 11. Checkpoint 与恢复需求

### V04-RES-001 保存状态

Checkpoint 至少新增或确认保存：resolved execution profile、optimizer update、micro-step 计数、有效 Token 数、scaler state、异常跳过计数和性能统计摘要。保存点必须位于完整 update 之后。

### V04-RES-002 恢复等级

恢复结果显式分为：

- `exact`：仅对已验证的 CPU FP32 eager、确定性算子和相同环境承诺位级等价。
- `trajectory_compatible`：配置和状态完整，但设备/dtype 算子不保证位级一致。
- `non_exact`：用户通过既有授权接受轨迹变化。

不得把“成功加载”与“精确恢复”混为一谈。

### V04-RES-003 旧 Checkpoint

v0.1–v0.3 Checkpoint 继续可用于评估和生成。恢复训练时缺失 v0.4 字段按 FP32/eager/累积 1 解释；若用户请求不同 execution profile，则遵循既有 non-exact resume 授权。

## 12. 性能与可观测性

### V04-OBS-001 事件字段

训练 JSONL 新增：micro-batch/s、updates/s、有效 Token/s、data/forward/backward/optimizer 时间、峰值设备内存、dtype、scale、compile 状态和 skipped update。不可用指标写 `null` 并带 capability 字段，不伪造零值。

### V04-OBS-002 计时规范

异步设备计时必须在测量边界同步。benchmark 包含 warmup，稳态统计至少输出样本数、中位数、P10/P90；不得把编译和缓存预热计入稳态吞吐。

### V04-BEN-001 Benchmark 身份

比较报告记录模型、数据、Tokenizer、Token 预算、seed、设备、PyTorch、execution profile、warmup 和测量次数。影响工作量的身份不同则标记不可直接比较。

### V04-BEN-002 最低交付实验

至少提交一个可重复的 FP32 eager 基线和一个目标设备优化候选。报告如实保留无收益结果，并分别比较吞吐、峰值内存、loss 趋势和恢复等级。

## 13. CLI 需求

- 现有 train/evaluate/generate 命令保持兼容。
- 新增 `tinyllm-benchmark` / `python -m tinyllm.benchmark`。
- `--dry-run` 输出 resolved execution profile、参数量和预计 Token/update 后退出。
- benchmark 支持 JSON 主输出和 Markdown 摘要，schema 必须版本化。

## 14. 测试与验收

| ID | 验收项 |
| --- | --- |
| V04-TST-001 | 默认配置与 v0.3 一次 update 结果一致 |
| V04-TST-002 | FP32 累积与等价大 batch 梯度/参数一致 |
| V04-TST-003 | scheduler 每次 optimizer update 仅推进一次 |
| V04-TST-004 | 梯度裁剪发生在 unscale 和完整累积之后 |
| V04-TST-005 | 不完整累积窗口不被提交或保存 |
| V04-TST-006 | FP16 overflow 跳过 update 且 step 不递增 |
| V04-TST-007 | BF16/FP16 非有限值触发可观察失败策略 |
| V04-TST-008 | 不支持的设备/dtype 组合按策略失败或回退 |
| V04-TST-009 | scaler state Checkpoint round trip |
| V04-TST-010 | 累积训练中断/恢复保持规定恢复等级 |
| V04-TST-011 | compiled/eager forward 与 backward 对照 |
| V04-TST-012 | compile 不改变公开 state_dict 键 |
| V04-TST-013 | 旧 Checkpoint 可评估和生成 |
| V04-TST-014 | CPU FP32 exact resume 既有证明不回归 |
| V04-TST-015 | 分段计时字段完整且非负 |
| V04-TST-016 | 异步设备 benchmark 使用同步边界 |
| V04-TST-017 | benchmark schema、可比性和 Markdown 输出正确 |
| V04-TST-018 | CLI dry-run 不训练、不写 Checkpoint |
| V04-TST-019 | classic/modern 均可使用累积和 precision 配置 |
| V04-TST-020 | 完整既有测试、lint、coverage 和构建门禁通过 |

混合精度设备测试按 CI 能力分层；无相应硬件时必须有能力探测单测和一份目标硬件实测证据。

## 15. 建议代码结构

```text
src/tinyllm/
├── precision.py          # dtype、autocast、scaler 能力解析
├── profiler.py           # 分段计时和设备内存采样
├── benchmark.py          # benchmark CLI 与报告
├── train.py              # micro-batch/update 编排
└── checkpoint.py         # execution profile 与 scaler state

configs/profiles/
├── cpu-fp32.yaml
├── mps-bf16.yaml
└── cuda-fp16-compile.yaml
```

## 16. 里程碑

### V04-M1：语义与基线

- 冻结 update/micro-step/effective Token 定义。
- 记录 v0.3 FP32 eager 性能和正确性基线。

### V04-M2：梯度累积

- 实现累积、裁剪、日志和边界保存。
- 完成等价大 batch 与恢复测试。

### V04-M3：混合精度

- 实现能力矩阵、autocast、scaler 和数值安全。
- 完成支持设备的实测。

### V04-M4：编译与 profiler

- 接入可选 compile、分段计时和 benchmark 报告。
- 完成 eager/compile correctness gate。

### V04-M5：发布

- 提交至少两条可比性能记录。
- 更新架构、验证记录、README 和发行包。

## 17. 风险与应对

| 风险 | 应对 |
| --- | --- |
| 累积 loss 缩放错误 | 与等价大 batch 的梯度和参数逐项比较 |
| AMP overflow 被误算为 step | optimizer/scheduler/step 统一由成功 update 驱动 |
| MPS/CUDA 能力差异 | 运行时能力矩阵与 resolved profile，不以平台名推测 |
| compile 首次开销掩盖结果 | 编译耗时和稳态吞吐拆分 |
| 优化破坏教学可读性 | execution policy 独立模块，模型数学实现不被覆盖 |
| 恢复声明过强 | 恢复等级显式化，只有已证明组合标记 exact |

## 18. 完成定义

```text
默认 FP32 eager 路径与 v0.3 兼容
梯度累积语义、有效 Token 及保存边界明确且有自动化证明
AMP 能力、回退、scaler 与非有限值策略可观察
compile 为可选后端且通过 eager 对照
Checkpoint 能恢复新增状态并如实报告恢复等级
benchmark 报告包含身份、统计方法、吞吐、内存与正确性
所有 V04-TST 验收项有自动化或硬件实测证据
```
