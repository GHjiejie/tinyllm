# 功能演进路线

## 文档定位

本页从当前已实现的 v0.3 基线解释未来能力的依赖顺序和选择原则。v0.4–v0.8 都是待评审提案，不代表当前源码已经支持；详细范围、验收和风险统一收录在[产品版本路线](../../PRODUCT_ROADMAP.md)及各版本 PRD。

## 当前基线

v0.3 已完成完整教学训练链路、内容寻址 Token Cache、严格恢复、KV Cache，以及 RMSNorm、RoPE、SwiGLU、GQA 和滚动 KV Cache。当前明确缺少的主要能力是：

- 大有效 batch 和混合精度训练；
- 大于内存的数据构建、分片和文档 packing；
- 教学 Attention 之外的高性能执行后端；
- assistant-only 监督和 Adapter；
- 多请求 HTTP 推理与服务指标。

## 演进架构图

```mermaid
flowchart LR
    V03[当前 v0.3<br/>可复现现代 TinyGPT] --> V04[v0.4<br/>训练效率]
    V04 --> V05[v0.5<br/>可扩展数据]
    V05 --> V06[v0.6<br/>高性能 Attention]
    V06 --> V07[v0.7<br/>SFT / LoRA]
    V07 --> V08[v0.8<br/>HTTP 推理服务]

    V04 -. 性能口径 .-> V06
    V05 -. loss mask .-> V07
    V06 -. 批量 Attention / Cache .-> V08
    V07 -. 模板 / Adapter .-> V08

    V08 --> Future[后续候选<br/>量化 / 偏好优化 / RAG / 分布式]
```

## 选择原则

1. 每个版本只引入一个主要复杂度来源，并保留参考路径。
2. 先定义正确性、身份和资源指标，再实现优化。
3. 新 manifest、artifact、报告和 API 必须有独立 schema version。
4. 教学实现长期存在；高性能实现是可切换后端，不覆盖原理代码。
5. 不把模型规模、自由生成观感或 benchmark 单点最快值当作成功标准。
6. 旧 Checkpoint、Tokenizer 和 Cache 要有兼容、迁移或明确拒绝路径。

## 建议版本

### v0.4：单机训练效率

详细需求：[PRD-v0.4](../../PRD-v0.4.md)。

主线是梯度累积、AMP、可选 `torch.compile` 和分阶段 profiler。FP32 eager 继续作为参考；optimizer update、micro-step、有效 Token 和恢复等级必须先统一，才能可信比较不同 dtype/backend。

进入下一版前应证明：

- 累积梯度与等价大 batch 在定义条件下一致；
- AMP overflow、梯度裁剪和 scheduler step 顺序正确；
- CPU FP32 exact resume 不回归；
- benchmark 区分预热、编译和稳态吞吐。

### v0.5：可扩展数据管线

详细需求：[PRD-v0.5](../../PRD-v0.5.md)。

主线是 Text/JSONL/可选 Parquet 文档源、流式 Tokenization、Cache v2 shard、packing/padding/loss mask 和可恢复 sampler。训练/验证隔离仍在窗口化前完成。

进入下一版前应证明：

- 构建峰值内存由缓冲区和 shard 上限约束；
- manifest-last 原子提交和局部校验不会发布半成品；
- packing 不产生跨文档错误 target；
- sampler 恢复后下一批样本身份一致。

### v0.6：高性能 Attention

详细需求：[PRD-v0.6](../../PRD-v0.6.md)。

主线是在永久保留 educational Attention 的同时增加 PyTorch SDPA adapter、能力路由和 shape benchmark。它覆盖 MHA/GQA/MQA、mask、AMP/compile 及 KV Cache 组合，但不自研 kernel。

进入下一版前应证明：

- educational/SDPA forward、backward 和生成在声明条件下等价；
- backend 回退原因和实际 kernel 可观察；
- 权重结构不因 backend 改变；
- 至少形成一个目标设备的真实收益或无收益结论。

### v0.7：监督微调与 LoRA

详细需求：[PRD-v0.7](../../PRD-v0.7.md)。

主线是版本化 message schema、chat template、assistant-only loss 和 LoRA Adapter。base、Tokenizer、模板、数据和 Adapter 必须构成可验证的组合身份。

进入下一版前应证明：

- system/user/padding Token 不贡献 assistant loss；
- LoRA 只更新声明参数，base 权重保持不变；
- merged/unmerged 推理一致；
- 训练与生成使用同一模板身份。

### v0.8：HTTP 流式推理服务

详细需求：[PRD-v0.8](../../PRD-v0.8.md)。

主线是共享 generation engine、HTTP JSON/SSE、请求级 RNG/KV Cache、动态 batch、取消、背压和资源上限。默认只监听 loopback，并只加载管理员配置的可信本地制品。

发布前应证明：

- CLI、服务单请求和动态 batch 的每请求 Token IDs 一致；
- 请求加入、取消和超时不会影响其他请求状态；
- TTFT、TPOT、P99、总吞吐和 Cache 内存同时可观察；
- 队列、Token、Cache、并发和 SSE buffer 全部有界。

## 暂后能力

量化/QLoRA、DPO、RAG、PagedAttention、投机解码、分布式训练/推理、自研 CUDA/MPS kernel、MoE 和长上下文 scaling 都不进入 v0.8。它们会改变数值、身份、资源或服务不变量，需要在前述基线稳定后分别立项。

## 演进决策模板

每个新增能力至少回答：

- 用户或学习目标是什么？
- 它改变哪条稳定接口和持久化身份？
- 可长期保留的参考实现是什么？
- 正确性不变量、资源上限和失败模式是什么？
- 需要加入哪些配置、Checkpoint/manifest/artifact/API 字段？
- 如何证明性能收益来自真实工作量减少？
- 旧制品如何加载、迁移或显式拒绝？
- 哪些结论是自动化证明，哪些依赖目标硬件或数据实测？
