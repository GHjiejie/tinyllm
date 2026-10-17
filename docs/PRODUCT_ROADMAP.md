# TinyLLM 产品版本路线

> 本文是版本范围和依赖关系的总索引。已实现能力以验证记录为准；v0.7 已提前实现最小单轮全参数 SFT，其余 v0.4–v0.8 范围仍为待评审提案。

## 1. 路线状态

| 版本 | 主线 | 状态 | 需求文档 | 核心交付 |
| --- | --- | --- | --- | --- |
| v0.1 | 教学闭环 | 已实现 | [REQUIREMENTS.md](../REQUIREMENTS.md) | Tokenizer、Bigram/TinyGPT、训练、评估、Checkpoint、生成 |
| v0.2 | 可复现与增量推理 | 已实现 | [PRD-v0.2.md](PRD-v0.2.md) | Token Cache、严格恢复、KV Cache |
| v0.3 | 现代 Decoder 组件 | 已实现 | [PRD-v0.3.md](PRD-v0.3.md) | RMSNorm、RoPE、SwiGLU、GQA、滚动 Cache、实验比较 |
| v0.4 | 单机训练效率 | 待评审 | [PRD-v0.4.md](PRD-v0.4.md) | 梯度累积、AMP、compile、profiler、benchmark |
| v0.5 | 可扩展数据 | 待评审 | [PRD-v0.5.md](PRD-v0.5.md) | 文档源、流式分片缓存、packing/mask、可恢复 sampler |
| v0.6 | 高性能 Attention | 待评审 | [PRD-v0.6.md](PRD-v0.6.md) | educational/SDPA 双后端、能力路由、shape benchmark |
| v0.7 | 监督微调 | 部分实现：单轮全参数 SFT | [PRD-v0.7.md](PRD-v0.7.md) | 已实现单轮 schema、固定模板、assistant/EOS loss、完整生成对比；LoRA 等其余范围待实现 |
| v0.8 | 推理服务 | 待评审 | [PRD-v0.8.md](PRD-v0.8.md) | HTTP/SSE、请求隔离、动态 batch、资源与延迟指标 |

## 2. 依赖关系

```mermaid
flowchart LR
    V01[v0.1\n教学闭环] --> V02[v0.2\n缓存/恢复/KV]
    V02 --> V03[v0.3\n现代架构]
    V03 --> V04[v0.4\n单机训练效率]
    V04 --> V05[v0.5\n可扩展数据]
    V05 --> V06[v0.6\n高性能 Attention]
    V06 --> V07[v0.7\nSFT/LoRA]
    V07 --> V08[v0.8\n推理服务]

    V04 -. benchmark口径 .-> V06
    V05 -. loss mask .-> V07
    V06 -. 批量Attention/KV .-> V08
    V07 -. template/adapter .-> V08
```

版本建议按顺序发布，但需求评审和独立原型可以提前进行。不得为了提前实现后续版本而绕开前置版本的数据、身份或正确性契约。

当前单轮 SFT 是独立的最小流程：不依赖未来的 packing、SDPA 或 LoRA，保留完整会话边界、显式监督 mask、冻结 Tokenizer 和 base/data/template 指纹。见[实际短问答实验](experiments/short-qa-sft.md)。

## 3. 每版唯一主要复杂度

| 版本 | 主要复杂度 | 明确延后 |
| --- | --- | --- |
| v0.4 | 一次 optimizer update 跨多个 micro-batch/dtype/backend | 数据格式、SDPA、服务 |
| v0.5 | 一个逻辑数据集跨多个源、文档和 shard | 分布式数据、SFT 语义 |
| v0.6 | 同一 Attention 数学语义跨多个执行后端 | 自研 kernel、PagedAttention |
| v0.7 | base、template、监督范围和 Adapter 组合身份 | 偏好优化、在线服务 |
| v0.8 | 多请求共享模型但隔离运行状态 | 多租户、分布式推理、RAG |

拆分原则是让每一版都能保留清晰参考路径，并把性能、质量或系统收益归因到一个主要变化来源。

## 4. 跨版本稳定契约

以下约束在 v0.4–v0.8 中持续有效：

1. 显式教学实现不会被高性能实现删除。
2. 未知配置字段和不合法组合在昂贵工作开始前失败。
3. 模型、Tokenizer、数据、优化轨迹和运行环境分别拥有可解释身份。
4. Checkpoint/Adapter/API schema 分别版本化，不与产品版本混用。
5. train/validation 在窗口化前隔离，文档边界不会被静默跨越。
6. 所有“等价”“精确恢复”“性能提升”声明都有对应测试条件和实测证据。
7. 旧制品要么兼容加载，要么通过明确迁移/拒绝路径处理。
8. 日志默认不输出语料正文、请求正文、凭据或敏感路径。

## 5. 发布 Gate

每个版本进入发布候选前至少通过：

```text
需求 ID → 实现位置 → 自动化测试/实测证据 的追踪矩阵完整
旧版本的单元、集成、CLI 和真实 Checkpoint 兼容测试通过
ruff format、ruff check、pytest、coverage、package build 通过
新增 JSON/manifest/artifact/API schema 有版本字段和负例测试
至少一个真实端到端 smoke 证明公开用户流程可用
性能结论包含身份、warmup、样本数、统计量和无收益案例
README、系统架构、验证记录、示例配置和发行说明同步更新
```

## 6. 版本评审 Gate

### v0.4 → v0.5

- optimizer update/micro-step/effective Token 语义稳定。
- FP32 eager 兼容基线不回归。
- AMP/compile 的恢复等级和 benchmark 口径已验证。

### v0.5 → v0.6

- 新 batch contract 可统一表达 causal、padding 和 loss mask。
- Cache v2、sampler cursor 和数据身份稳定。
- 大于内存预算的流式构建 smoke 通过。

### v0.6 → v0.7

- educational/SDPA 后端的 mask 和梯度等价边界明确。
- Adapter 不需要依赖某个不稳定 kernel 才能训练或推理。
- benchmark 能区分数学工作量和后端收益。

### v0.7 → v0.8

- chat template、base/adapter 组合身份和 messages 推理入口稳定。
- merged/unmerged Adapter parity 通过。
- 共享 generation engine 能同时服务 CLI 和 HTTP。

## 7. 质量与性能解释

- **模型质量**首先受数据数量、许可、分布和评估设计影响；v0.4/v0.6 的性能优化不自动提升质量。
- **训练吞吐**以有效 loss Token/s 为主，不能用包含 padding 或被 mask Token 的数字夸大收益。
- **生成吞吐**与 TTFT/TPOT 分开；v0.8 不能用批量总吞吐掩盖单请求尾延迟。
- **smoke 实验**证明机制连通，不支持对通用模型能力作统计结论。
- **多 seed 结果**才适合比较小幅 validation loss 差异；单 seed 必须附统计限制警告。

## 8. 暂不进入 v0.8 的候选

以下能力需在 v0.8 稳定后重新立项：

- 量化与 QLoRA。
- DPO/偏好优化和安全对齐评估。
- RAG、工具调用和持久化聊天状态。
- PagedAttention、连续批处理的高性能实现和投机解码。
- 分布式训练/推理、对象存储和模型集群调度。
- 自研 CUDA/MPS kernel、MoE 和长上下文 RoPE scaling。

这些方向不能直接沿用现有“精确恢复”“Cache 隔离”或“性能可比”承诺，必须分别定义新不变量和验收证据。
