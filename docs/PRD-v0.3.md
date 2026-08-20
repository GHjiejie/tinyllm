# TinyLLM v0.3 产品需求文档

> 在保持经典 TinyGPT 教学路径和 v0.2 可复现能力的前提下，使现代 Decoder 架构组件可插拔、可验证、可公平比较，并让 RoPE 推理支持无需整窗重建的滚动 KV Cache。

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 产品版本 | TinyLLM v0.3 |
| Python 包版本 | 0.3.0 |
| 文档版本 | v1.0 |
| 文档状态 | 已实现并通过验收 |
| 基线版本 | v0.2 |
| 更新日期 | 2026-08-20 |

版本命名继续遵循仓库约定：下一产品版本为 `v0.3`，不是 `v3.0`；Checkpoint 格式版本和 Token Cache 格式版本独立编号，不得与产品版本混用。

## 2. 现状与优化空间

v0.2 已完成内容寻址 Token Cache、严格恢复、CPU 精确恢复证明和 TinyGPT KV Cache，但仍存在以下优化空间：

| 领域 | 当前状态 | 优化价值 | v0.3 决策 |
| --- | --- | --- | --- |
| Normalization | LayerNorm | RMSNorm 结构更简单，可研究参数和吞吐变化 | 纳入 |
| Position | Learned absolute position | 上下文长度固定，滑窗后 Cache 必须整窗重建 | 纳入 RoPE 与滚动 Cache |
| MLP | GELU FFN | SwiGLU 是现代 Decoder 常用结构 | 纳入 |
| Attention | 每个 query head 都有独立 K/V | KV Cache 随 head 数线性增长 | 纳入 GQA |
| 架构实验 | 依赖手工改配置和读日志 | 难以形成可审查的公平对照 | 纳入实验清单与比较报告 |
| 首次数据构建 | 文档和 Token ID 暂存内存 | 大语料构建内存仍可下降 | 延后至 v0.4 候选 |
| 训练性能 | FP32、无梯度累积、无 compile | 可提升大配置训练效率 | 延后至 v0.4 候选 |
| 推理服务 | 单请求、本地 CLI | 可扩展为批量服务 | 非近期教学核心 |

v0.3 选择“现代模型组件与推理语义”作为唯一主线，不同时引入训练系统和在线服务复杂度。

## 3. 版本目标

### 3.1 核心目标

1. 将 Norm、Position Encoding、MLP 和 K/V head 数变成独立、可组合的模型配置。
2. 实现 RMSNorm，并用参考公式验证前向和梯度。
3. 实现 RoPE，验证旋转公式、位置偏移和 Attention 等价性。
4. 实现 SwiGLU，并明确隐藏维度及参数量语义。
5. 实现 GQA，同时保持 MHA 为默认配置。
6. 为 RoPE 模型实现有界、滚动的 KV Cache，超过上下文长度后不再完整 prefill。
7. 保留 v0.2 classic TinyGPT 的模型结构、普通 forward、训练、生成和 Checkpoint 推理兼容性。
8. 提供可复现实验报告，比较参数量、验证 loss、训练吞吐、生成吞吐和 KV Cache 内存。

### 3.2 成功标准

- 缺少 v0.3 新配置字段时，模型行为和 v0.2 classic TinyGPT 一致。
- 四个现代组件可以独立启用，不强制绑定为一个不可拆分的 profile。
- 每个组件都有参考实现或数学不变量测试，不以 loss 下降代替正确性测试。
- classic 和 modern 两类模型均可训练、评估、保存、严格恢复和生成。
- MHA、MQA 和中间 GQA 配置均可运行，并精确报告 K/V head 数与 Cache 字节数。
- RoPE cached/uncached greedy 及固定 seed 采样序列一致。
- RoPE 生成超过 `context_length` 后 `cache_rebuilds == 0`，且每一步只处理一个新 Token。
- classic learned-position 模型继续使用 v0.2 的安全整窗重建语义。
- v0.2 全部测试继续通过，并新增 v0.3 自动化测试。
- 至少生成一份 classic 与 modern 的同数据、同 Token 预算比较报告。

## 4. 非目标

v0.3 不包含：

- FlashAttention 或 `scaled_dot_product_attention` 替换教学版 Attention。
- 混合精度、梯度累积、量化、`torch.compile` 或分布式训练。
- YaRN、NTK-aware scaling、LongRoPE 等 RoPE 扩展方案。
- 无限上下文承诺；Attention 可见窗口仍受 `context_length` 限制。
- 跨请求 KV Cache、PagedAttention、连续批处理或推理服务。
- Token Cache 完全流式构建或分片语料格式。
- 自动超参数搜索、实验平台或远程指标服务。
- 将 modern 配置宣称为质量必然更优；v0.3 的目标是可研究和可比较。
- 将所有已有 Checkpoint 自动迁移为不同参数结构的 modern 权重。

## 5. 设计原则

### 5.1 Classic 默认不变

所有新增配置必须有 v0.2 兼容默认值。未显式启用现代组件时，参数名、权重 shape、forward 结果和 Checkpoint 加载行为保持不变。

### 5.2 组件正交

RMSNorm、RoPE、SwiGLU 和 GQA 可以独立开启。例如允许 LayerNorm + RoPE + GELU + MHA，不要求用户只能选择 `classic` 或 `modern` 两个整体模板。

### 5.3 参考路径先行

每个组件先提供清晰的 PyTorch 教学实现和最小参考测试，再考虑减少临时张量或预计算缓存。

### 5.4 公平比较

实验必须同时记录模型参数、训练 Token 数、数据指纹、Tokenizer 指纹、seed、设备和运行环境。比较 loss 时不得只比较 wall-clock 相同但 Token 预算不同的实验。

### 5.5 位置语义显式

RoPE 的绝对位置偏移、滑动窗口起点和下一个 decode 位置必须显式传递或持久化，不得仅从当前 Cache 长度推断；Cache 淘汰后长度不再等于全局位置。

## 6. 架构演进

```mermaid
flowchart LR
    V01[v0.1<br/>完整教学链路] --> V02[v0.2<br/>数据身份 / 精确恢复 / KV Cache]
    V02 --> V03[v0.3<br/>RMSNorm / RoPE / SwiGLU / GQA]
    V03 --> Future[v0.4 候选<br/>流式数据 / AMP / 累积 / compile]

    Classic[Classic TinyGPT] --> LayerNorm
    Classic --> LearnedPos[Learned Position]
    Classic --> GELU
    Classic --> MHA

    Modern[可组合 Modern TinyGPT] --> RMSNorm
    Modern --> RoPE
    Modern --> SwiGLU
    Modern --> GQA
    RoPE --> Rolling[Rolling KV Cache]
```

## 7. 用户流程

### 7.1 运行 classic 配置

原有配置无需修改：

```bash
python -m tinyllm.train --config configs/tiny-gpt.yaml
```

缺少新字段时采用：

```yaml
model:
  norm_type: layernorm
  position_encoding: learned
  mlp_type: gelu
  n_kv_heads: null  # 有效值等于 n_heads
```

### 7.2 运行 modern 配置

```yaml
model:
  type: gpt
  context_length: 256
  n_layers: 4
  d_model: 256
  n_heads: 8
  n_kv_heads: 2
  d_ff: 704
  norm_type: rmsnorm
  norm_epsilon: 1.0e-5
  position_encoding: rope
  rope_base: 10000.0
  mlp_type: swiglu
  dropout: 0.0
  bias: false
  tie_embeddings: true
```

训练、评估和生成命令保持不变，Checkpoint 内的有效模型配置决定构建 classic 或 modern 结构。

### 7.3 生成架构比较报告

v0.3 应提供等价能力：

```bash
python -m tinyllm.compare \
  --run classic=checkpoints/classic/latest.pt \
  --run modern=checkpoints/modern/latest.pt \
  --output artifacts/comparisons/classic-vs-modern.json
```

比较器只读取已有 Checkpoint、日志和配置，不自动发起昂贵训练。

## 8. 配置需求

### V03-CFG-001 模型配置扩展

`ModelConfig` 新增：

```yaml
norm_type: layernorm | rmsnorm
norm_epsilon: 1.0e-5
position_encoding: learned | rope
rope_base: 10000.0
mlp_type: gelu | swiglu
n_kv_heads: null | positive integer
```

规范化后的有效配置必须把 `n_kv_heads: null` 展开为 `n_heads`，再保存到 Checkpoint 和恢复签名。

### V03-CFG-002 配置校验

- `norm_type` 只接受 `layernorm`、`rmsnorm`。
- `position_encoding` 只接受 `learned`、`rope`。
- `mlp_type` 只接受 `gelu`、`swiglu`。
- `norm_epsilon > 0`。
- `rope_base > 1`。
- `1 <= n_kv_heads <= n_heads`。
- `n_heads % n_kv_heads == 0`。
- `d_model % n_heads == 0`。
- `d_ff > 0`，其含义始终是 MLP 中间通道数，不因 MLP 类型改变。

未知值或不合法组合必须在模型构建前失败。

### V03-CFG-003 预设配置

新增：

- `configs/tiny-gpt-modern-smoke.yaml`：CPU 可快速验证全部现代组件。
- `configs/tiny-gpt-modern.yaml`：与 classic 目标规模接近的正式实验配置。

预设是方便入口，不替代独立配置开关。

## 9. RMSNorm 需求

### V03-NORM-001 数学定义

RMSNorm 对最后一维执行：

```text
rms(x) = sqrt(mean(x²) + eps)
y = x / rms(x) * weight
```

- `weight` shape 为 `[d_model]`。
- 默认不包含 bias。
- 归一化统计必须在 float32 计算，再转换回输入 dtype。
- 输出 shape 和 dtype 与输入一致。

### V03-NORM-002 Block 集成

Attention 和 MLP 两个 Pre-Norm 位置都通过配置工厂构建 LayerNorm 或 RMSNorm。Final Norm 使用同一 `norm_type`。

### V03-NORM-003 验收

- 前向结果与独立参考公式在规定容差内一致。
- 输入和 weight 梯度与参考公式一致。
- 对输入整体正比例缩放时，归一化方向保持一致。
- 参数统计准确反映 RMSNorm 没有 bias。

## 10. RoPE 需求

### V03-ROPE-001 旋转定义

RoPE 应用于每个 Attention head 的 Q 和 K，不应用于 V：

```text
theta_i = base ^ (-2i / head_dim)
angle(position, i) = position * theta_i
```

相邻偶数/奇数通道作为二维向量旋转。`head_dim` 必须为偶数；使用 RoPE 时配置校验必须拒绝奇数 `head_dim`。

### V03-ROPE-002 数值行为

- sin/cos 和旋转计算至少使用 float32。
- 输出恢复为 Q/K 原 dtype。
- 支持 position 0 及超过 `context_length` 的单调全局位置。
- v0.3 不实现 rope scaling；`rope_base` 是唯一频率超参数。

### V03-ROPE-003 Position API

TinyGPT 新增可选的显式位置输入：

```python
model(
    input_ids,
    *,
    position_offset: int = 0,
    past_key_values=None,
    use_cache=False,
)
```

- 普通完整窗口前向的位置为 `[position_offset, ..., position_offset + T - 1]`。
- 增量 decode 的 `position_offset` 表示当前输入第一个 Token 的全局位置。
- RoPE Cache 淘汰后不得使用 `past_length` 替代全局位置。
- `position_encoding=rope` 时不得创建或使用 learned position embedding；参数统计必须反映该参数已移除。
- learned position 模式只接受不会越过 `[0, context_length)` 的位置，并保持 v0.2 语义。

### V03-ROPE-004 频率缓存

可以缓存已计算的 sin/cos，但缓存必须按 device、dtype、head_dim、base 和所需位置范围正确失效或扩展。频率缓存不是模型参数，不进入 `state_dict`。

### V03-ROPE-005 验收

- position 0 的旋转不改变输入。
- 旋转保持每个二维通道对的 L2 范数。
- 分段 prefill/decode logits 与使用相同全局 position 的完整前向一致。
- 保存和加载不依赖本地频率缓存状态。

## 11. SwiGLU 需求

### V03-MLP-001 数学定义

SwiGLU 使用三个线性投影：

```text
gate = W_gate x
value = W_value x
y = W_down (SiLU(gate) ⊙ value)
```

- `gate`、`value` 输出维度均为 `d_ff`。
- `W_down` 从 `d_ff` 投影回 `d_model`。
- Dropout 只应用于 down projection 输出，与 classic MLP 残差位置一致。
- Bias 由通用 `model.bias` 控制。

### V03-MLP-002 参数量语义

`d_ff` 始终表示实际中间宽度。SwiGLU 比同 `d_ff` GELU MLP 多一个 `d_model × d_ff` 上投影。正式 classic/modern 对比应显式选择近似参数匹配的 `d_ff`，不得暗中改变配置。

### V03-MLP-003 验收

- 前向与参考公式一致。
- gate 和 value 分支均有非零梯度。
- 配置化 bias 和 dropout 行为有测试。
- tied embedding 参数去重后，模型总参数统计精确。

## 12. GQA 需求

### V03-GQA-001 Head 语义

- Query 使用 `n_heads`。
- Key 和 Value 使用 `n_kv_heads`。
- 每个 K/V head 服务 `n_heads / n_kv_heads` 个连续 query heads。
- `n_kv_heads == n_heads` 等价于 MHA。
- `n_kv_heads == 1` 为 MQA，是 GQA 的合法边界配置。

### V03-GQA-002 Projection

Q projection 输出 `n_heads × head_dim`；K 和 V projection 分别输出 `n_kv_heads × head_dim`。v0.2 的合并 `qkv_projection` 可以在 MHA 兼容路径保留，但 modern 实现必须使 state_dict 命名和 shape 稳定、可解释。

### V03-GQA-003 Attention 计算

计算 Attention 前，K/V 可以通过 view/expand 或等价方式映射到 query heads。实现不得在持久化 Cache 中复制 K/V 到 `n_heads`，否则失去 GQA 的内存收益。

### V03-GQA-004 Cache shape

GQA Cache shape 改为：

```text
key/value = [B, n_kv_heads, cached_length, head_dim]
```

Cache 验证必须以 `n_kv_heads` 而不是 `n_heads` 为准。

### V03-GQA-005 验收

- MHA 配置与 classic Attention 参考结果一致。
- 人工复制相同 K/V projection 权重时，GQA 输出与显式复制 K/V head 的参考实现一致。
- MQA、GQA、MHA 三种边界都有 shape、forward、backward 和 Cache decode 测试。
- 相同 batch、长度、head_dim 下，GQA 的 K/V Cache 字节数严格为 MHA 的 `n_kv_heads / n_heads`。

## 13. 滚动 KV Cache 需求

### V03-KV-001 两种 Cache 策略

生成器根据位置编码选择：

| Position encoding | Cache 策略 |
| --- | --- |
| learned | v0.2 full-window rebuild |
| rope | rolling eviction，无整窗 rebuild |

不得把 rolling eviction 用于 learned absolute embedding，因为旧 Token 的位置语义会错误。

### V03-KV-002 RoPE 滚动规则

当 RoPE Cache 加上当前 decode Token 将超过 `context_length` 时：

1. 从每层 K/V Cache 左侧淘汰最旧位置。
2. 为当前 Token 使用单调递增的全局 `position_offset`。
3. 只投影和处理当前新 Token。
4. 更新后的 Cache 长度保持不大于 `context_length`。

Cache 中的 K 已经按其原始全局位置旋转，淘汰时不得重新旋转剩余 K。

### V03-KV-003 参考路径

无缓存 RoPE 参考路径先把超长 Prompt 截为与 cached prefill 相同的有效 Prompt，再对“有效 Prompt + 已生成 Token”的完整前缀执行局部因果 Attention：每个 Query 仍只可见最近 `context_length` 个位置，但保留早期 Token 逐层形成的隐藏状态语义。这样才能与不重算历史隐藏状态的 rolling Cache 严格等价；每一步只对最后一个窗口重新执行完整 forward 会在第二层及以后丢失被淘汰位置经由历史隐藏状态产生的间接影响，不能作为严格等价参考。cached 与 uncached 路径必须使用相同全局位置和局部窗口语义。

### V03-KV-004 可观测性

`GenerationResult` 新增：

- `cache_evictions`：淘汰的 Token 位置总数。
- `peak_kv_cache_bytes`：所有层 K/V 的峰值字节数。
- `position_encoding`。

现有 `cache_rebuilds` 保留。RoPE rolling 路径超过上下文后必须满足：

```text
cache_rebuilds == 0
cache_evictions > 0
```

### V03-KV-005 工作量验收

对于长度为 P 的有效 Prompt、生成 G 个未提前 EOS 的 Token：

- RoPE cached 路径模型输入 Token 数必须为 `min(P, context_length) + G - 1`。
- 生成超过上下文长度后，每次 decode 输入长度仍为 1。
- Cache 峰值长度不得超过 `context_length`。
- cached/uncached greedy 和固定 seed 采样 Token 序列相同。

## 14. 模型与 Checkpoint 兼容性

### V03-COMP-001 Classic 权重兼容

- v0.2 配置缺少所有 v0.3 字段时采用 classic 默认值。
- classic 模型参数名和 shape 不变。
- v0.3 代码可严格加载 v0.2 TinyGPT、Bigram 权重用于评估和生成。
- 普通 `model(input_ids)` 返回值不变。

### V03-COMP-002 Modern 严格恢复

有效 modern 模型配置进入 Checkpoint 和恢复签名。任一 Norm、Position、MLP、K/V head 或 RoPE 参数变化时，严格恢复必须在加载权重前拒绝。

### V03-COMP-003 Checkpoint 格式

如果只新增模型配置而不新增训练状态，Checkpoint 主格式可继续使用 v2；若引入必须持久化的新运行状态，则升级 schema revision。不得仅因为产品版本为 v0.3 就机械升级 Checkpoint 格式。

### V03-COMP-004 权重迁移

v0.3 不承诺把 LayerNorm/GELU/MHA 权重自动转换为 RMSNorm/SwiGLU/GQA。用户要训练 modern 结构时默认从新初始化开始。任何实验性迁移工具必须独立标记为非等价初始化。

## 15. 实验与比较需求

### V03-EXP-001 实验身份

每个可比较运行必须记录：

- 完整有效配置及其 SHA-256。
- 数据和 Tokenizer 指纹。
- Checkpoint step、tokens_seen 和 seed。
- Git revision、Python/PyTorch 版本、resolved device 和 dtype。
- 参数总数、可训练参数及主要模块参数分布。

### V03-EXP-002 指标

比较报告至少包含：

- train loss、validation loss、perplexity。
- 训练 tokens/s 和峰值设备内存。
- 固定 Prompt/生成长度下的生成 tokens/s。
- `model_input_tokens`、forward calls、Cache rebuild/eviction。
- peak KV Cache bytes。
- 训练总 Token 数和 wall-clock 时间。

### V03-EXP-003 可比性判定

比较器必须给出 `comparable: true|false` 和原因。以下任一不一致默认不可直接比较 loss：

- 数据指纹。
- Tokenizer 指纹。
- 训练 Token 预算。
- seed；单 seed 对比可以展示，但必须标记统计证据有限。

模型参数量可以不同，但必须显示绝对值和差异比例。

### V03-EXP-004 输出格式

比较结果保存为版本化 JSON，并可选生成 Markdown 摘要。JSON 至少包含：

```text
format_version
generated_at
runs[]
comparability
metric_deltas
warnings[]
```

### V03-EXP-005 最低交付实验

仓库必须提供：

1. classic smoke 与全 modern smoke 的相同小语料、相同 Token 预算结果。
2. MHA 与至少一种 GQA 的 Cache 内存对比。
3. learned rebuild 与 RoPE rolling 的长序列模型输入 Token 数对比。

小语料实验只用于验证机制，不得据此宣称 modern 架构具有普遍质量优势。

## 16. CLI 与可观测性

### V03-CLI-001 现有命令兼容

Tokenizer、prepare-data、train、evaluate 和 generate 命令保持兼容。生成 CLI 应在 JSON 统计模式下输出新的 Cache 和 position 指标。

### V03-CLI-002 比较命令

新增 `tinyllm-compare` 或等价模块入口：

```bash
tinyllm-compare \
  --run classic=checkpoints/classic/latest.pt \
  --run modern=checkpoints/modern/latest.pt \
  --output artifacts/comparisons/result.json \
  --markdown artifacts/comparisons/result.md
```

重复名称、缺失 Checkpoint、格式不兼容或指标不足时必须给出明确错误。

### V03-CLI-003 参数与 Cache 报告

训练 `run_start` 和生成统计必须新增：

- norm、position、MLP 类型。
- `n_heads`、`n_kv_heads`、query-to-KV group size。
- position 参数量。
- 每层理论及实际 KV Cache bytes。

## 17. 测试与验收

| 编号 | 测试 | 验收标准 |
| --- | --- | --- |
| V03-TST-001 | Classic 默认兼容 | 缺少新字段时有效配置和 v0.2 行为一致 |
| V03-TST-002 | Config 组合 | 合法正交组合可构建，非法枚举和 head 关系被拒绝 |
| V03-TST-003 | RMSNorm forward | 与参考公式一致 |
| V03-TST-004 | RMSNorm backward | 输入和 weight 梯度与参考一致 |
| V03-TST-005 | RoPE position 0 | 不改变 Q/K |
| V03-TST-006 | RoPE 范数 | 旋转前后通道对 L2 范数一致 |
| V03-TST-007 | RoPE offset | 分段 decode 与相同全局位置完整 forward 一致 |
| V03-TST-008 | SwiGLU forward/backward | 参考公式和两个分支梯度正确 |
| V03-TST-009 | GQA MHA 边界 | `n_kv_heads=n_heads` 与 MHA 参考一致 |
| V03-TST-010 | GQA MQA 边界 | 单 K/V head forward、backward、Cache 正确 |
| V03-TST-011 | GQA 中间分组 | 显式 K/V head 复制参考一致 |
| V03-TST-012 | GQA Cache bytes | 实际字节比例等于 `n_kv_heads/n_heads` |
| V03-TST-013 | Modern 普通 forward | shape、causal invariance 和 loss 接口不变 |
| V03-TST-014 | Modern overfit | 可将固定 batch loss 显著降低 |
| V03-TST-015 | Modern Checkpoint | 保存、加载和严格恢复后 logits 一致 |
| V03-TST-016 | Classic v0.2 Checkpoint | v0.3 可严格加载并生成相同 greedy Token |
| V03-TST-017 | Learned Cache 回归 | 超窗仍安全 rebuild 且与参考路径一致 |
| V03-TST-018 | RoPE rolling Cache | 超窗无 rebuild、有 eviction、每步输入一个 Token |
| V03-TST-019 | RoPE greedy parity | cached/uncached 长序列 Token 完全一致 |
| V03-TST-020 | RoPE sampling parity | 固定 seed top-k/top-p 长序列一致 |
| V03-TST-021 | Cache 上限 | 每层缓存长度永不超过 context length |
| V03-TST-022 | Cache 非法状态 | K/V heads、位置、dtype、device 不一致时拒绝 |
| V03-TST-023 | 参数统计 | 所有组件组合的精确参数数正确 |
| V03-TST-024 | 比较器可比性 | 数据、Tokenizer、Token 预算差异会给出原因 |
| V03-TST-025 | 比较报告 schema | JSON 字段、版本和数值完整 |
| V03-TST-026 | 端到端 modern CLI | train、evaluate、generate、compare 全链路通过 |

## 18. 性能与质量门禁

### 18.1 性能记录

v0.3 不设置“modern 必须比 classic 更快”的绝对门槛，因为小模型和不同设备可能受 Python/Kernel overhead 主导。但必须满足结构性门禁：

- GQA Cache 实际字节数按 K/V head 比例下降。
- RoPE rolling 超窗后不出现整窗 forward。
- modern 实验记录训练和生成吞吐，不隐藏负向结果。

### 18.2 自动化门禁

- v0.2 全部自动化测试通过。
- v0.3 新模块语句覆盖率不低于 90%。
- 总体语句覆盖率不低于 87%。
- `ruff check`、`ruff format --check`、包构建和 `git diff --check` 通过。
- classic 和 modern smoke CLI 在 CPU 上通过。

## 19. 建议代码结构

```text
src/tinyllm/
├── model/
│   ├── norm.py               # RMSNorm 与 norm 工厂
│   ├── position.py           # RoPE 频率和旋转
│   ├── attention.py          # MHA/GQA 与 rolling Cache
│   ├── mlp.py                # GELU MLP / SwiGLU
│   ├── block.py              # 配置化 Norm/MLP
│   └── gpt.py                # position_offset 与 PastKeyValues
├── generate.py               # learned rebuild / RoPE rolling
├── experiment.py             # 实验身份与指标提取
└── compare.py                # 比较 CLI 与 JSON/Markdown 输出

tests/
├── test_norm.py
├── test_rope.py
├── test_gqa.py
├── test_modern_model.py
├── test_rolling_kv_cache.py
└── test_compare.py

configs/
├── tiny-gpt-modern-smoke.yaml
└── tiny-gpt-modern.yaml
```

## 20. 里程碑

### V03-M1：配置、RMSNorm 与 SwiGLU

- 扩展并规范化 ModelConfig。
- 完成 RMSNorm、SwiGLU 和参考测试。
- 保证 classic 参数结构与测试不回归。

### V03-M2：RoPE

- 完成旋转、position offset 和频率缓存。
- 完成普通 forward、分段 forward 和 Checkpoint 测试。

### V03-M3：GQA

- 完成 Q/K/V projection 重构和 head grouping。
- 完成 MHA/MQA/GQA 正确性、参数量和 Cache bytes 测试。

### V03-M4：滚动 KV Cache

- 完成 RoPE Cache 淘汰与单 Token decode。
- 保留 learned-position rebuild 参考路径。
- 完成长序列 greedy/采样一致性和工作量验收。

### V03-M5：实验比较与发布

- 完成比较器、JSON schema 和 Markdown 摘要。
- 运行 classic/modern smoke 与内存/工作量对比。
- 更新系统架构、README 和验证记录。
- 执行完整质量门禁并发布 0.3.0。

## 21. 风险与应对

| 风险 | 表现 | 应对 |
| --- | --- | --- |
| 组件同时重构导致难定位 | modern loss 或 logits 异常 | 按 Norm → MLP → RoPE → GQA 顺序独立集成 |
| RoPE 全局位置不一致 | cached/uncached 超窗后分叉 | 显式 position offset，长序列逐 Token 对照 |
| GQA 实现复制 K/V | 结果正确但无内存收益 | 直接验收 Cache shape 和 bytes |
| 参数量不公平 | modern loss 对比误导 | 报告绝对参数及差异，提供近似参数匹配配置 |
| 小模型 benchmark 噪声 | 吞吐结论不稳定 | warmup、多次测量、报告中位数和环境 |
| classic 权重命名被破坏 | v0.2 Checkpoint 无法加载 | 保留 classic 构建路径和真实旧 Checkpoint fixture |
| Cache API 复杂化 | 教学可读性下降 | position 和 eviction 逻辑集中在独立模块并写状态不变量 |

## 22. 后续版本候选

以下项目明确不进入 v0.3，可作为 v0.4 评审输入：

1. 完全流式、分片式 Token Cache 构建。
2. 梯度累积和按有效 Token 数定义的 batch 语义。
3. CUDA AMP、GradScaler 和非精确恢复环境定义。
4. `torch.compile` 与显式教学路径的性能对照。
5. SafeTensors 或拆分模型权重/训练状态的可信加载方案。
6. 批量生成、跨请求 Cache 和本地推理服务。

## 23. 完成定义

v0.3 完成必须同时满足：

```text
Classic TinyGPT 默认行为和 v0.2 Checkpoint 推理不回归
RMSNorm、RoPE、SwiGLU、GQA 均可独立配置并有参考测试
Modern TinyGPT 可训练、评估、保存、严格恢复和生成
RoPE 长序列生成使用 rolling KV Cache 且不整窗重建
MHA/MQA/GQA Cache shape 与内存收益有自动化证据
Classic/modern 对比包含身份、参数、loss、吞吐和内存
所有 V03-TST 验收项有自动化或真实命令证据
系统架构、README、验证记录和发布包同步更新
```

## 24. 实施决策

1. v0.3 一次性交付 RMSNorm、RoPE、SwiGLU 和 GQA，并保持四个开关正交。
2. 正式 modern 配置采用近似参数匹配；报告仍显示绝对参数量与差异比例。
3. 最低 smoke 使用单 seed，并强制标记统计证据有限；多 seed 质量结论留给正式实验。
4. 公开生成器使用单 Token rolling decode；模型 API 支持未超过 Cache 容量的多 Token chunk。
5. 比较器输出版本化 JSON 和可选 Markdown；v0.3 不增加 CSV。
