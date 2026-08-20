# TinyLLM v0.2 产品需求文档

> 在保持 v0.1 教学可读性的前提下，使训练数据可复用、恢复训练可证明、生成推理可缓存。

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 产品版本 | TinyLLM v0.2 |
| 文档版本 | v1.1 |
| 文档状态 | 已确认，可进入开发 |
| 基线版本 | v0.1（提交 `5a86b5c`） |
| 更新日期 | 2026-08-20 |

版本命名约定：本文的产品版本始终为 `v0.2`，Python 包版本为
`0.2.x`，Checkpoint 格式版本为整数 `2`；三者不得简称为同一个“v2”。

## 2. 背景

v0.1 已打通字符与 Byte-BPE Tokenizer、Bigram、TinyGPT、训练、验证、Checkpoint 和生成链路，但真实重复实验仍有三个明显成本：

1. 每次启动训练都会重新读取、切分和编码完整语料，Token IDs 只存在于进程内存。
2. Checkpoint 虽保存随机状态，却没有绑定语料内容和影响优化轨迹的配置，无法证明恢复训练与连续训练等价。
3. 自回归生成每一步都重新计算完整上下文，已经计算过的 Attention Key/Value 没有复用。

v0.2 聚焦解决以上问题，不改变 v0.1 的基础模型目标，也不以增加模型规模作为交付成果。

## 3. 版本目标

### 3.1 核心目标

1. 为编码后的训练集和验证集提供带内容指纹的二进制缓存。
2. 训练和评估通过 NumPy memory map 访问缓存，不把完整 Token 流复制为 PyTorch LongTensor。
3. Checkpoint v2 绑定数据指纹和恢复签名，并默认执行严格恢复校验。
4. 在 CPU 上证明“连续训练 N 步”和“训练 K 步后恢复至 N 步”的模型及优化器状态一致。
5. 为 TinyGPT Attention、Block、Model 和生成循环增加 KV Cache。
6. 保证缓存与非缓存推理的 logits 和 greedy token 序列在容差内一致。
7. 保持 v0.1 Checkpoint 可用于评估和生成；缺少 v0.2 身份信息时不得宣称精确恢复。

### 3.2 成功标准

- 首次数据准备生成 manifest、训练集二进制文件和验证集二进制文件。
- 相同语料、数据配置和 Tokenizer 的第二次准备命中同一缓存。
- 修改任意语料内容、切分配置、EOS 策略或 Tokenizer 后产生不同数据指纹。
- 缓存文件大小与 manifest 中的 dtype 和 Token 数严格一致。
- 缓存二进制内容校验和与 manifest 一致，等长内容损坏也会触发重建。
- 训练 batch 直接来源于只读 `numpy.memmap`，且 `x/y` 偏移关系不变。
- 严格恢复遇到数据或优化配置不一致时，在加载模型前给出清晰错误。
- CPU 确定性测试中，连续训练和断点恢复后的模型参数、优化器状态、step、Token 数、全局 RNG 和 batch RNG 状态完全一致。
- 只有数据、配置、必需状态和运行环境均通过校验时，日志才可记录 `exact_resume: true`。
- TinyGPT prefill 与逐 Token decode 均可返回 KV Cache。
- 未达到上下文上限时，KV Cache 生成处理的模型输入 Token 数少于非缓存生成。
- 超过上下文上限时，生成器能够安全重建滑动窗口缓存，输出与非缓存 greedy 生成一致。
- 固定采样参数和随机种子时，缓存与非缓存采样序列一致。
- v0.1 全部测试继续通过，并新增 v0.2 自动化测试。

## 4. 非目标

v0.2 不包含：

- 语料缓存构建阶段的完全流式 Tokenization；首次构建允许暂时加载原始文档。
- FlashAttention、`scaled_dot_product_attention` 或替换教学版 Attention。
- RoPE、RMSNorm、SwiGLU、GQA 或模型参数结构迁移。
- 混合精度、梯度累积、分布式训练或 `torch.compile`。
- 跨设备、跨 PyTorch 版本的位级确定性承诺。
- KV Cache 跨请求服务、批量动态调度或生产级推理服务器。
- 不可信 Checkpoint 的安全反序列化格式迁移。
- 跨主机共享文件系统上的分布式缓存构建协调；v0.2 只保证同一主机上的并发构建安全。

## 5. 用户流程

### 5.1 数据准备

```text
语料文件 + 数据配置 + Tokenizer
  → 流式计算源文件 SHA-256
  → 计算数据指纹
  → 查找并校验缓存 manifest
  ├─ 命中：只读 mmap train.bin / validation.bin
  └─ 未命中：原始文本切分与编码 → 原子写入缓存 → 只读 mmap
```

用户可以显式预热缓存：

```bash
python -m tinyllm.prepare_data --config configs/tiny-gpt-smoke.yaml
```

训练和评估也必须自动执行同样的“命中或构建”逻辑。

### 5.2 严格恢复

```text
加载当前配置、Tokenizer 和数据指纹
  → 加载 Checkpoint 元数据
  → 校验 Checkpoint 格式、Tokenizer、模型、数据、恢复签名
  → 校验通过后加载模型、优化器、全局 RNG 和 batch RNG
  → 从下一 step 继续
```

有意修改学习率、最大步数等优化轨迹配置时，用户必须显式传入：

```bash
python -m tinyllm.train ... --resume ... --allow-non-exact-resume
```

该选项允许恢复签名变化或缺少新增的精确恢复状态，仍不得绕过模型、
Tokenizer 和数据指纹校验。

v0.1 Checkpoint 没有数据指纹，因此属于单独的遗留恢复路径。用户必须显式
传入 `--allow-legacy-resume`；系统仍校验模型和 Tokenizer，并记录
`exact_resume: false`、`data_identity_verified: false`。遗留恢复不得复用
`--allow-non-exact-resume` 静默绕过数据身份。

### 5.3 KV Cache 生成

```text
Prompt prefill
  → 每层返回 K/V
  → 采样下一个 Token
  → 只输入新 Token，并复用历史 K/V
  → 达到 context_length 后用最后一个窗口重建缓存
```

TinyGPT 默认使用 KV Cache；用户可以通过 `--no-kv-cache` 运行参考路径并进行结果对照。Bigram 自动使用原有无缓存路径。

## 6. 功能需求

### 6.1 数据身份与缓存

#### V02-DAT-001 内容指纹

数据指纹必须由以下内容的规范化序列化结果计算 SHA-256：

- 按配置顺序排列的训练文件内容 SHA-256 与字节数。
- 显式验证文件内容 SHA-256 与字节数；没有显式验证文件时记录切分比例。
- 文本编码、清洗策略和文档 EOS 策略。
- 数据切分算法及其版本，包括多文档取整规则和单文档切分单位。
- 数据处理流水线版本；任何会改变 Token 流的实现变更都必须升级该版本。
- 完整 Tokenizer 状态指纹。
- Token Cache 格式版本。

文件路径可以记录在 manifest 中用于诊断，但不得作为内容指纹的必要组成部分；同内容文件移动位置后应产生相同身份。

`add_eos_between_documents: true` 为兼容保留的配置名，其精确定义是“在每个
非空文档编码结果末尾追加一个 EOS”，包括最后一个文档；为 `false` 时不得
将多个文档直接拼接。指纹必须记录该规范化语义，而不只记录字段名。

构建期间必须保证身份与实际编码内容来自同一数据快照。编码完成后应重新
校验源文件内容身份；如果文件在两次校验间发生变化，必须中止并提示重试，
不得把新内容提交到旧指纹目录。

#### V02-CACHE-001 缓存布局

默认缓存根目录为 `artifacts/token-cache`，每个数据指纹使用独立子目录：

```text
artifacts/token-cache/<data-fingerprint>/
├── .build.lock
├── manifest.json
├── train.bin
└── validation.bin
```

manifest 至少包含：

- 格式版本和数据指纹。
- 源文件路径、字节数和 SHA-256。
- Tokenizer 指纹。
- 影响缓存的 DataConfig。
- 存储 dtype。
- 训练/验证文档数和 Token 数。
- 二进制文件名、预期字节数和 SHA-256。

#### V02-CACHE-002 紧凑 dtype 与 mmap

- `vocab_size <= 65536` 时使用 little-endian unsigned 16-bit。
- `vocab_size <= 2^32` 时使用 little-endian unsigned 32-bit。
- 更大词表使用 little-endian unsigned 64-bit。
- 加载后必须使用只读 `numpy.memmap`。
- 构造 batch 时只转换当前索引窗口为 `torch.long`。
- 写入前必须拒绝负数或大于等于 `vocab_size` 的 Token ID。
- 加载时 dtype 必须等于当前词表可用的最紧凑 dtype，且 Token ID 必须仍在词表范围内。

#### V02-CACHE-003 完整性与原子写入

- 写入 `.bin` 和 manifest 时必须先写同目录临时文件，再原子替换目标。
- manifest 必须最后写入，使其成为缓存完整提交标志。
- 加载时必须校验格式、指纹、规范文件名、dtype、Token 数、实际文件字节数、
  文件 SHA-256 和 Token ID 范围。
- 缓存不完整或损坏时必须重新构建，不得静默使用部分数据。
- 同一主机上同一数据指纹的重建必须使用单写者锁；等待者获得锁后必须再次
  检查缓存，避免重复构建。锁只协调构建，不改变内容指纹。

#### V02-CACHE-004 配置和 CLI

DataConfig 新增：

```yaml
data:
  cache_enabled: true
  cache_dir: artifacts/token-cache
```

- 默认启用缓存。
- 关闭缓存时仍计算数据指纹，用于严格恢复校验。
- `prepare_data` CLI 必须输出数据指纹、是否命中、缓存路径、dtype 和 Token 数。

### 6.2 Checkpoint 与精确恢复

#### V02-RES-001 Checkpoint v2 身份信息

Checkpoint v2 必须新增：

- `data_fingerprint`。
- `resume_signature`。
- Token batch sampler RNG 状态。
- `resume_environment`，至少包含解析后的设备类型、参数 dtype、PyTorch 版本和
  影响确定性的运行时开关。

恢复签名必须覆盖会改变后续优化轨迹的配置：

- 随机种子。
- 有效模型配置。
- batch size。
- 最大训练步数。
- 学习率、最小学习率与调度方式。
- warmup steps。
- weight decay。
- gradient clipping。
- 训练设备类型配置。

日志路径、Checkpoint 路径以及日志、评估、保存频率不进入恢复签名。

#### V02-RES-002 严格恢复校验

默认严格恢复必须依次校验：

1. Checkpoint 格式是否支持恢复。
2. Tokenizer 指纹。
3. 有效模型配置。
4. 数据指纹。
5. 恢复签名。

精确恢复还必须校验 `resume_environment` 和 Token batch sampler RNG 状态。
缺少、损坏或不匹配时不得记录精确恢复；用户只有显式启用
`--allow-non-exact-resume` 才能继续。任一必需校验失败时不得调用
`model.load_state_dict` 或 `optimizer.load_state_dict`，并应指出不一致类型。

v0.2 的位级等价自动化承诺仅覆盖相同 PyTorch 版本、相同运行时设置下的
CPU FP32。其他设备可以保存和继续训练，但不得引用 CPU 等价性测试作为证明。

#### V02-RES-003 精确等价性

项目必须提供 CPU 自动化测试：

```text
Run A: 相同配置连续训练 N 步
Run B: 相同配置训练 K 步 → 保存 → 新进程语义恢复 → 训练到 N 步
```

Run A 和 Run B 最终必须满足：

- 每个模型参数 `torch.equal`。
- 优化器状态递归相等。
- step 与 tokens_seen 相等。
- Python 与 PyTorch CPU 全局 RNG 状态相等。
- batch sampler RNG 状态相等。

Run B 的 K 步 Checkpoint 必须在计划终点仍为 N 的配置下产生；测试用提前停止
只模拟中断，不得把 `max_steps` 从 K 改成 N 后仍宣称精确恢复。测试必须使用
独立进程，或提供等价证据证明没有继承未持久化的进程全局状态。

#### V02-RES-004 非精确继续训练

- `--allow-non-exact-resume` 只允许恢复签名不一致或精确恢复新增状态/环境无法证明。
- 模型、Tokenizer 和数据指纹仍必须一致。
- 日志必须记录 `exact_resume: false`。
- 当新 `max_steps` 小于 Checkpoint 当前 step 时必须拒绝继续，而不是产生空训练运行。
- v0.1 Checkpoint 可评估、可生成；继续训练必须使用
  `--allow-legacy-resume`，并明确记录数据身份未经验证。

### 6.3 KV Cache

#### V02-KV-001 Attention Cache API

每层 Cache 使用：

```text
(key, value)
key/value shape = [B, n_heads, cached_length, head_dim]
```

CausalSelfAttention 必须：

- 接收可选 `past_key_value`。
- 将当前 K/V 追加到历史 K/V。
- 根据 `past_length` 选择正确的 causal mask 行。
- 在 `use_cache=True` 时返回完整更新后 Cache。
- 校验 batch、head、head_dim、dtype、device 和上下文长度。

#### V02-KV-002 Model Cache API

TinyGPT 必须：

- 接收每层 `past_key_values` 和 `use_cache`。
- 使用 `past_length` 生成 learned position IDs。
- 校验 Cache 层数及每层长度一致。
- 普通训练调用继续只返回 logits，保持 v0.1 API 兼容。
- 缓存调用返回 `(logits, updated_past_key_values)`。

Bigram API 不需要伪造 KV Cache。

#### V02-KV-003 缓存生成

- Prompt 必须一次 prefill。
- 上下文未满时，每次 decode 只向模型传入一个新 Token。
- 上下文已满时，必须用最后 `context_length` 个 Token 重新 prefill，使 learned absolute positions 与非缓存滑动窗口语义一致。
- EOS、采样和随机种子行为不得因 Cache 改变。
- KV Cache 仅承诺 `model.eval()` 推理模式下的行为，不承诺训练模式复用。
- 模型通过显式 capability 声明是否支持 Cache，不得依赖具体类名判断；不支持
  Cache 的模型自动回退到参考路径。

#### V02-KV-004 可观测性与开关

GenerationResult 新增：

- `kv_cache_requested`。
- `used_kv_cache`。
- `model_forward_calls`。
- `model_input_tokens`。
- `cache_rebuilds`。
- `kv_cache_fallback_reason`。

`used_kv_cache` 只有在至少执行过一次 `use_cache=True` 的模型调用后才为 true；
仅请求缓存、生成零个 Token 或自动回退均不得记为已使用。未回退时
`kv_cache_fallback_reason` 为 null。

CLI 新增 `--no-kv-cache`。缓存与非缓存路径必须能用相同 Checkpoint 直接对比。

CPU FP32、`model.eval()` 下的 prefill logits 使用 `atol=rtol=1e-6`，逐 Token
decode logits 使用 `atol=rtol=1e-5`。工作量下降验收使用不会提前 EOS、至少生成
两个 Token 且不触发窗口重建的场景；若 prompt 长度为 P、生成数为 G，则缓存
路径输入 Token 数应为 `P + G - 1`，参考路径为
`sum(P + i for i in range(G))`。

## 7. 兼容性需求

- v0.1 配置缺少 cache 字段时采用 v0.2 默认值。
- v0.1 模型权重结构不变，v0.2 TinyGPT 可严格加载已有权重。
- v0.1 Checkpoint 格式可用于生成和评估。
- v0.2 Checkpoint 必须包含精确恢复所需的新字段。
- 普通 `model(input_ids)` 返回值和 v0.1 保持一致。
- Bigram 训练和生成行为不得回归。

## 8. 测试与验收

| 编号 | 测试 | 验收标准 |
| --- | --- | --- |
| V02-TST-001 | Cache 首次构建 | 生成完整 manifest 和两个 `.bin` 文件 |
| V02-TST-002 | Cache 命中 | 第二次准备返回相同指纹且 `cache_hit=true` |
| V02-TST-003 | Cache 失效 | 修改语料或 Tokenizer 后生成不同指纹 |
| V02-TST-004 | mmap batch | Token 源为只读 memmap，batch 为 long，偏移正确 |
| V02-TST-005 | 损坏检测 | 文件大小异常时重建而非加载 |
| V02-TST-006 | 严格身份校验 | 数据或恢复签名变化时恢复失败 |
| V02-TST-007 | 精确恢复 | 连续与断点恢复的模型、优化器和 RNG 完全相等 |
| V02-TST-008 | KV prefill | 缓存 prefill logits 与普通 forward 一致 |
| V02-TST-009 | KV decode | 逐 Token Cache logits 与完整前缀最后位置一致 |
| V02-TST-010 | KV 生成 | cached/uncached greedy Token 相同，且缓存处理 Token 更少 |
| V02-TST-011 | Cache 重建 | 超过上下文后输出仍一致并记录 rebuild |
| V02-TST-012 | 向后兼容 | 普通 forward、Bigram 和 v0.1 Checkpoint 推理继续工作 |
| V02-TST-013 | 等长损坏检测 | 翻转 `.bin` 字节且不改变长度时校验和失败并重建 |
| V02-TST-014 | 构建快照稳定性 | 构建中源文件变化时中止，不提交错误指纹 |
| V02-TST-015 | 并发缓存构建 | 同指纹并发准备只提交一个完整、可加载缓存 |
| V02-TST-016 | 精确恢复状态校验 | 环境或 batch RNG 缺失、损坏、不匹配时不得标记精确恢复 |
| V02-TST-017 | 遗留恢复显式授权 | v0.1 训练仅接受 legacy 开关并记录数据身份未经验证 |
| V02-TST-018 | KV 采样一致性 | 固定 seed 的 top-k/top-p 序列与参考路径一致 |
| V02-TST-019 | KV 使用语义 | 零生成和不支持模型不会误报 `used_kv_cache` |

## 9. 建议代码结构

```text
src/tinyllm/
├── data.py                 # batch API 与高层数据准备
├── data_cache.py           # 指纹、manifest、二进制缓存与 mmap
├── prepare_data.py         # 显式缓存准备 CLI
├── checkpoint.py           # v1 读取兼容与 v2 保存/恢复校验
├── model/
│   ├── attention.py        # 单层 KV Cache
│   ├── block.py            # Block Cache 透传
│   └── gpt.py              # 多层 PastKeyValues
└── generate.py             # prefill/decode/rebuild 与统计
```

## 10. 里程碑

### V02-M1：数据身份与缓存

- 完成数据指纹、manifest、紧凑二进制和 mmap。
- 完成 `prepare_data` CLI、配置和缓存测试。

### V02-M2：严格恢复

- 完成 Checkpoint v2、恢复签名和严格校验。
- 完成连续/断点训练等价性测试。

### V02-M3：KV Cache

- 完成 Attention、Block、TinyGPT Cache API。
- 完成生成 prefill/decode/rebuild、CLI 开关和一致性测试。

### V02-M4：验收与发布

- 更新 README、示例配置、版本号和验证记录。
- 运行完整测试、覆盖率、真实 CLI 和缓存性能对照。
- CI 至少执行 `pytest`、`ruff check`、`ruff format --check` 和包构建；总体语句
  覆盖率不得低于 85%，`data_cache.py`、`checkpoint.py`、`gpt.py` 新增逻辑
  的语句覆盖率不得低于 90%。
- 提交 v0.2 实现。

## 11. 完成定义

v0.2 完成必须同时满足：

```text
数据缓存可命中、可失效、可校验、可 mmap
Checkpoint 能绑定数据和优化轨迹
CPU 断点恢复与连续训练有完整等价证据
TinyGPT 能通过 KV Cache prefill 和逐 Token decode
缓存与非缓存生成有一致性和工作量下降证据
v0.1 行为和 Checkpoint 推理保持兼容
所有 V02-TST 验收项均有自动化或真实命令证据
```
