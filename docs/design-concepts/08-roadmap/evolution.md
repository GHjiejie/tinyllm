# 功能演进路线

## 文档定位

本页是概念路线图，所有内容默认“尚未实现”，除非明确写为当前基线。它不扩张 v0.2 范围，而是说明未来功能的依赖顺序、需要保持的边界和先验验证。

## 演进架构图

```mermaid
flowchart LR
    baseline[当前 v0.2 可复现基线] --> performance[单机性能基线]
    baseline --> dataScale[可流式扩展的数据管线]
    baseline --> modelVariants[模型结构实验]
    performance --> mixedPrecision[混合精度与梯度累积]
    performance --> compile[编译或融合算子对照]
    dataScale --> distributed[分布式数据与训练]
    modelVariants --> longContext[长上下文位置方案]
    mixedPrecision --> serving[批处理推理服务]
    compile --> serving
    longContext --> serving
    baseline --> finetuning[监督微调]
    finetuning --> preference[偏好优化]
    serving --> application[聊天或 API 应用]
    finetuning --> application
    baseline --> retrieval[RAG 检索增强]
    retrieval --> application
```

## 选择原则

1. 每次只引入一个主要复杂度来源，并保留参考路径。
2. 先定义正确性与资源指标，再实现优化。
3. 新格式必须版本化，旧 Checkpoint/Tokenizer 的兼容语义要显式。
4. 教学实现继续存在；高性能实现作为可切换后端，而不是覆盖原理代码。
5. 不把模型规模、生成观感或 benchmark 单点结果当作完整成功标准。

## 建议阶段

### M1：训练效率基础

候选能力：梯度累积、自动混合精度、梯度缩放、可选 `torch.compile`、更准确的 step profiler。

前置验证：

- FP32 参考路径继续存在；
- 小模型上比较 loss 趋势、梯度有限性和保存恢复；
- 精确恢复声明需要按 dtype、后端和非确定性特征重新定义，不能沿用 CPU 位级等价承诺。

### M2：数据规模扩展

候选能力：JSONL/Parquet 文档源、流式 Tokenization、分片缓存、文档感知 packing、padding/loss mask。

前置验证：

- 数据身份能描述分片顺序和数据源版本；
- 训练/验证和文档边界不泄漏；
- 分布式 sampler 的 epoch/offset/RNG 可以恢复；
- Cache manifest 支持分片级校验与部分重建。

### M3：模型结构实验

候选能力：RoPE、RMSNorm、SwiGLU、Grouped-query Attention、融合 Attention 对照。

前置验证：

- 每种结构独立进入 `ModelConfig` 和 Checkpoint 身份；
- 因果性、普通/缓存前向等价和参数量测试继续通过；
- 改用 RoPE 后可重新设计滑动窗口 Cache，不能混用绝对位置假设。

### M4：微调与对齐

候选能力：监督微调数据格式、loss mask、LoRA、偏好优化。

前置验证：

- 先区分预训练 Token 与只参与上下文、不参与 loss 的 Token；
- 数据许可、隐私和训练产物中的记忆风险有独立记录；
- Base 模型、Adapter、Tokenizer 和微调数据拥有组合身份。

### M5：推理服务

候选能力：HTTP API、动态批处理、请求级随机种子、流式输出、连续批处理、量化。

概念架构：

```mermaid
flowchart LR
    clients[客户端] --> api[API 层]
    api --> scheduler[请求调度与动态 Batch]
    scheduler --> engine[推理引擎]
    engine --> modelStore[模型和 Tokenizer 注册表]
    engine --> kvManager[请求级 KV Cache 管理]
    engine --> stream[Token 流输出]
    stream --> clients
    engine --> telemetry[延迟 吞吐 显存与错误指标]
```

前置验证：

- 每个请求的 Prompt、采样器和 KV Cache 完全隔离；
- batching 不改变单请求 Token 序列；
- 明确 TTFT、TPOT、吞吐、显存、取消和背压指标；
- Checkpoint 加载边界需要针对不可信输入重新设计安全策略。

### M6：RAG 与应用层

候选能力：文档索引、召回、上下文拼接、来源引用、聊天状态。

应保持 RAG 与基础模型解耦：检索负责选择外部证据，Prompt 编排负责控制上下文预算，TinyLLM 生成器仍只消费 Token。评估必须分别测召回质量、上下文使用、生成忠实度和端到端延迟。

## 暂不建议优先的功能

在单机正确性、基线性能和数据规模问题没有量化前，不建议直接进入 MoE、多机训练、投机解码或自研 CUDA Kernel。这些功能会同时扩大模型、系统与验证复杂度，容易失去 TinyLLM 的教学可读性。

## 演进决策模板

每个新能力至少回答：

- 用户或学习目标是什么？
- 它改变了哪条稳定接口？
- 参考实现是什么？
- 正确性不变量和失败模式是什么？
- 需要加入哪些配置、身份和 Checkpoint 字段？
- 如何证明性能收益来自真实工作量减少？
- 旧制品如何加载、迁移或显式拒绝？

