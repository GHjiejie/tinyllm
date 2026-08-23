# TinyLLM v0.6 产品需求文档

> 在永久保留显式教学版 Attention 的同时，引入 PyTorch SDPA 高性能后端、严格能力路由和形状化 benchmark，以可重复证据衡量训练与生成收益。

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 产品版本 | TinyLLM v0.6 |
| 建议 Python 包版本 | 0.6.0 |
| 文档版本 | v1.0-draft |
| 文档状态 | 待评审，尚未实现 |
| 基线版本 | v0.5，依赖 v0.4 benchmark 口径 |
| 主线 | 高性能 Attention 后端 |
| 更新日期 | 2026-08-24 |

## 2. 背景与问题

TinyLLM 的显式 Attention 展示 Q/K/V 投影、缩放点积、因果 mask、softmax 和 value 聚合，是不可替代的教学参考。但 v0.3 modern smoke 中 modern 训练和生成吞吐低于 classic，说明更少参数和更小 KV Cache 不会自动转化为更快执行。

v0.6 的任务不是隐藏数学过程，而是在稳定接口后增加优化后端，并回答：哪些模型形状、dtype、device、mask 和 cache 场景能获得真实收益；何时必须回退到参考实现；回退是否可观察。

## 3. 版本目标

### 3.1 核心目标

1. 提供 `educational` 与 `sdpa` 两个 Attention backend。
2. 支持 classic MHA、GQA/MQA、RoPE、padding/loss mask 和 KV Cache 的合法组合。
3. 在 forward、backward 和生成层证明两条路径的等价边界。
4. 建立按 shape/dtype/device 分类的 microbenchmark 与端到端 benchmark。
5. 支持显式 backend 选择和保守的 `auto` 路由，所有回退可观察。
6. 与 v0.4 AMP/compile 和 v0.5 packed/padded batch 组合验证。

### 3.2 成功标准

- 默认 backend 仍为 `educational`，现有配置和 checkpoint 行为不变。
- SDPA 不可用或组合不受支持时，显式 `sdpa` 请求失败；`auto` 才能按已记录规则回退。
- 两后端在相同权重、输入、mask 和无 dropout 条件下 logits/loss/梯度满足 dtype 对应容差。
- 固定 seed 的 greedy 和采样生成 Token 序列在承诺条件下一致。
- benchmark 分开报告投影、Attention 核心和端到端时间，并验证实际选择的 kernel/backend。
- 优化报告包含无收益和回退案例，不只展示最佳结果。

## 4. 非目标

- 不删除、简化或用 SDPA 替换教学版 Attention 源码。
- 不自研 CUDA/MPS Kernel，不直接承诺 FlashAttention 特定实现。
- 不实现 PagedAttention、连续批处理或跨请求 KV Cache；这些属于 v0.8。
- 不实现量化、投机解码、张量并行和分布式训练。
- 不承诺所有平台、shape 或短序列上 SDPA 更快。
- 不以近似 Attention 改变模型数学定义。

## 5. 设计原则

1. **数学语义先于 kernel**：backend 不得改变缩放、因果性、mask、dropout 或 GQA head 映射。
2. **显式选择可验证**：请求、resolved backend、kernel 能力和回退原因进入运行事件。
3. **公开状态稳定**：backend 不增加训练参数，不改变 state_dict 名称和 Checkpoint 权重结构。
4. **真实工作量比较**：相同 Token、shape、dtype 和 mask 才可比较吞吐。
5. **端到端收益优先**：microbenchmark 只解释瓶颈，发布结论基于训练/生成完整链路。

## 6. 用户流程

### 6.1 显式教学路径

```yaml
model:
  attention_backend: educational
```

### 6.2 SDPA 路径

```yaml
model:
  attention_backend: sdpa
  attention_backend_fallback: error
```

### 6.3 自动路由和 benchmark

```bash
uv run python -m tinyllm.attention_benchmark \
  --config configs/tiny-gpt-modern.yaml \
  --devices cpu,mps \
  --backends educational,sdpa,auto \
  --output artifacts/benchmarks/v0.6-attention.json \
  --markdown artifacts/benchmarks/v0.6-attention.md
```

## 7. 配置与能力路由

### V06-CFG-001 Backend 字段

`ModelConfig` 新增：

```yaml
model:
  attention_backend: educational # educational | sdpa | auto
  attention_backend_fallback: error # error | educational，仅 auto 可使用回退
```

旧配置规范化为 `educational`。backend 是执行身份，不改变模型权重身份；比较报告必须同时记录二者。

### V06-CFG-002 能力描述

运行时能力至少按 device type/index、PyTorch version、dtype、training/inference、causal mask、padding mask、dropout、GQA 和 compile 状态描述。不得只用 `torch.cuda.is_available()` 推测 SDPA 组合有效。

### V06-CFG-003 路由规则

- `educational`：无条件选择参考实现。
- `sdpa`：组合不支持即在首次 forward 前或能力探测阶段失败。
- `auto`：只依据版本化规则选择；回退事件包含稳定 reason code。

同一 run 中 backend 如因动态 shape 改变，必须逐类统计，不得只报告启动时选择。

## 8. 统一 Attention 契约

### V06-ATTN-001 输入输出

两 backend 接受相同的 Q/K/V 逻辑 shape、causal/window 信息、可选 attention mask、dropout、past K/V 和位置状态，返回相同 shape 的输出和同构 Cache。

### V06-ATTN-002 缩放与 mask

- 缩放固定为 `1/sqrt(head_dim)`，除非模型配置未来显式版本化。
- 因果 mask、滑动窗口和 padding mask 组合后，非法位置必须在 softmax 前不可见。
- 每个 query 至少有一个合法 key；全 mask query 必须在 batch 构建或 forward 前拒绝，避免 NaN。
- bool/additive mask 转换规则集中实现并有独立参考测试。

### V06-ATTN-003 Dropout

训练 dropout 的统计语义保持一致，但不同 kernel 的随机数消费可能不同。严格逐元素/梯度对照在 dropout=0 下执行；dropout>0 使用分布、有限性和可训练性验收，不宣称固定 seed Token/梯度逐项一致。

### V06-ATTN-004 GQA/MQA

SDPA 的 GQA 能力必须运行时验证。若原生 GQA 不支持，`sdpa` 不得在未记录的情况下物化复制 K/V；如允许显式 compatibility adapter，必须报告临时内存并作为独立 resolved variant，不能冒充原生 GQA 收益。

## 9. SDPA 实现需求

### V06-SDPA-001 API 边界

SDPA adapter 只负责张量布局、mask 转换、kernel 调用和能力错误映射；Q/K/V projection、RoPE、输出 projection 和 KV Cache 所有权继续留在现有 Attention/模型层。

### V06-SDPA-002 数值行为

输出恢复模型 dtype；中间精度由 PyTorch kernel 决定并记录。禁止为追求逐元素相同而改变生产 kernel 语义，测试应使用基于 dtype 和序列长度定义的容差。

### V06-SDPA-003 Kernel 选择

若平台提供多种 SDPA kernel，系统记录可获得的 backend/kernel 名称和实际执行证据。用户可请求通用 `sdpa`，v0.6 不强制公开不稳定的 PyTorch 内部 kernel API 为长期配置契约。

### V06-SDPA-004 编译组合

与 v0.4 compile 组合时，eager-SDPA 与 compiled-SDPA 分别通过 correctness gate。图中断、recompile 次数和动态 shape 影响进入 benchmark。

## 10. KV Cache 与生成

### V06-KV-001 Cache 格式稳定

educational/SDPA 共享 v0.3 逻辑 Cache shape 和 position state；切换 backend 不要求权重或 Cache 文件迁移。Cache 的 dtype/device/head 数校验保持一致。

### V06-KV-002 Prefill 与 decode

分别验证：无 Cache 全序列、prefill、多 Token cached chunk、单 Token decode、learned-position rebuild 和 RoPE rolling eviction。不能由 prefill 的正确性推断单 Token decode 正确。

### V06-KV-003 生成等价

在 dropout 关闭、相同权重、prompt、采样参数和 seed 下：

- greedy Token IDs 必须完全一致；
- 随机采样在 logits 误差不改变概率分支的测试配置下完全一致；
- 对临界 logits，报告分布误差而不作不现实的 Token 一致承诺。

### V06-KV-004 工作量

统计 model input Token、Q/K/V 投影 Token、Attention query-key 元素估计、Cache bytes、rebuild/eviction 和临时峰值内存，以证明优化没有通过改变可见上下文减少工作。

## 11. Benchmark 需求

### V06-BEN-001 Shape 矩阵

最低覆盖：

- batch：1、训练 smoke batch；
- sequence：1、短序列、context length、超窗生成；
- heads：MHA、GQA、MQA；
- dtype：设备支持的 FP32/BF16/FP16；
- mode：forward、forward+backward、prefill、decode；
- mask：causal、padding+causal。

不支持组合明确标记 `unsupported`，不能从统计表中消失。

### V06-BEN-002 测量方法

使用 v0.4 warmup、设备同步、中位数/P10/P90 和峰值内存规范。microbenchmark 预先分配输入，数据准备时间单列。验证结果和性能结果在同一 case identity 下关联。

### V06-BEN-003 指标

至少输出 latency、Token/s、估计 Attention 元素/s、峰值内存、Cache bytes、编译/预热时间、resolved backend、fallback reason、最大绝对/相对输出误差和梯度误差。

### V06-BEN-004 发布门禁

发布不要求 SDPA 在所有 case 胜出；要求至少一个目标设备的代表性端到端 case 有统计显著或稳定的收益，或形成“当前版本无收益”的可审查结论并保持功能为实验性。不得用单次最快值作为结论。

## 12. Checkpoint、实验与兼容

### V06-COMP-001 权重兼容

v0.1–v0.5 权重继续可加载。`attention_backend` 不进入参数 shape identity，但进入 execution profile 和 benchmark identity。切换 backend 继续训练是否属于 exact resume，由 execution policy 决定并明确报告。

### V06-COMP-002 比较器

`tinyllm.compare` 增加 backend、kernel、dtype、compile、mask 模式和回退摘要。比较 loss 时模型/数据/Token budget 必须一致；比较性能还要求 shape 和 execution profile 可比。

### V06-COMP-003 导出

Checkpoint 不保存编译对象或平台 kernel；仅保存普通模型/optimizer state 和 resolved metadata，保证制品可移植到 educational 路径。

## 13. 可观测性与错误

- 首次解析和每次 backend 变化发出结构化事件。
- 稳定 reason code 至少区分：device、dtype、mask、GQA、dropout、compile、runtime error。
- `auto` 回退计数进入训练和生成摘要。
- 错误不得打印完整 input IDs 对应的解码文本。
- `--json` 生成结果增加 requested/resolved backend 与 fallback 字段。

## 14. 测试与验收

| ID | 验收项 |
| --- | --- |
| V06-TST-001 | 默认配置仍选择 educational 且 v0.5 logits 不回归 |
| V06-TST-002 | backend 不改变 state_dict keys/parameter count |
| V06-TST-003 | MHA forward/loss 与独立 educational 参考一致 |
| V06-TST-004 | GQA/MQA forward 与显式复制参考一致 |
| V06-TST-005 | 两 backend backward 梯度在容差内一致 |
| V06-TST-006 | causal、padding 和组合 mask 语义一致 |
| V06-TST-007 | 全 mask query 在执行前被拒绝 |
| V06-TST-008 | dropout=0 确定性对照和 dropout>0 统计验收 |
| V06-TST-009 | 显式 SDPA 不支持时失败且含 reason code |
| V06-TST-010 | auto 回退只发生在允许路径且可观察 |
| V06-TST-011 | native/compatibility GQA variant 不混淆 |
| V06-TST-012 | prefill、chunk decode、single decode 两路径对照 |
| V06-TST-013 | learned rebuild 与 RoPE rolling 长序列 parity |
| V06-TST-014 | greedy Token IDs 完全一致 |
| V06-TST-015 | 固定 seed 非临界采样 Token IDs 一致 |
| V06-TST-016 | Cache shape、bytes、dtype/device 验证不回归 |
| V06-TST-017 | AMP 与 SDPA 合法 dtype 组合测试 |
| V06-TST-018 | compile+SDPA correctness 和 recompile 记录 |
| V06-TST-019 | shape benchmark schema、统计和 unsupported case 完整 |
| V06-TST-020 | 端到端 train/evaluate/generate backend CLI chain |
| V06-TST-021 | 旧 Checkpoint 通过 educational 和合法 SDPA 推理 |
| V06-TST-022 | 既有完整质量门禁和目标硬件实测通过 |

## 15. 建议代码结构

```text
src/tinyllm/model/attention/
├── contract.py          # 统一输入、mask 和 Cache 契约
├── educational.py       # 永久教学参考实现
├── sdpa.py              # PyTorch SDPA adapter
├── routing.py           # 能力和 resolved backend
└── module.py            # projection、RoPE、output 编排

src/tinyllm/
└── attention_benchmark.py
```

若将现有 `attention.py` 改为 package，必须保留公开导入兼容层和真实旧 Checkpoint 测试。

## 16. 里程碑

### V06-M1：契约和参考基线

- 冻结统一 Attention/mask/Cache 契约。
- 记录 educational shape benchmark。

### V06-M2：SDPA Adapter

- 实现 MHA、mask 和 forward/backward 对照。
- 扩展 GQA/MQA 与能力路由。

### V06-M3：Cache 与组合验证

- 验证 prefill/decode/rolling parity。
- 接入 AMP、compile、packed/padded batch。

### V06-M4：Benchmark 与路由

- 完成 shape matrix、auto 规则和结构化回退。
- 运行 CPU 和至少一个加速设备实测。

### V06-M5：发布

- 发布完整报告、架构更新和验证映射。
- 保留无收益 case 和平台限制说明。

## 17. 风险与应对

| 风险 | 应对 |
| --- | --- |
| bool/additive mask 语义不同 | 单一规范化函数与逐元素参考矩阵测试 |
| SDPA kernel 随 PyTorch 版本变化 | 记录 runtime version/capability，不固定内部 API 为长期契约 |
| GQA 通过复制 K/V 获得正确结果但失去内存收益 | 区分 native/compatibility variant 并测临时峰值内存 |
| 短序列 benchmark 噪声误导 | shape matrix、warmup、中位数和端到端结果 |
| compiled graph 包装破坏 state_dict | 保存未包装模型，真实旧权重 round trip |
| 数值微差导致采样分叉 | 区分 logits 容差、非临界 Token parity 和分布验收 |

## 18. 完成定义

```text
educational Attention 永久保留并继续作为默认和正确性参考
SDPA adapter 支持已声明的 MHA/GQA/MQA、mask、dtype 与 Cache 组合
能力路由、实际 backend、kernel 和所有回退可观察
两路径 forward/backward/生成通过分层等价验收
权重结构和旧 Checkpoint 不受 backend 影响
shape 与端到端 benchmark 采用统一身份和统计规范
至少一个目标设备形成可重复的收益或无收益结论
所有 V06-TST 验收项有自动化或硬件实测证据
```
