# TinyLLM 详细系统架构

> 本文描述 TinyLLM v0.3 的当前实现架构，重点解释数据、可组合现代模型、训练恢复、滚动 KV Cache 和实验比较如何协作，以及系统用什么机制保证可复现性与可验证性。

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 产品版本 | TinyLLM v0.3 / Python 包 0.3.0 |
| 架构文档版本 | v1.1 |
| 对应需求 | [PRD-v0.3.md](PRD-v0.3.md)，兼容基线 [PRD-v0.2.md](PRD-v0.2.md) |
| 验收证据 | [VERIFICATION.md](VERIFICATION.md) |
| 更新日期 | 2026-08-20 |

## 2. 架构目标与约束

TinyLLM 是教学优先的 Decoder-only Language Model 实现。系统架构围绕以下目标设计：

1. 从 UTF-8 文本到训练、验证、Checkpoint 和生成形成完整闭环。
2. Tokenizer、数据层、模型和训练器之间使用稳定接口，可以独立替换实现。
3. 数据身份、模型身份和优化轨迹都有可持久化证据。
4. CPU 上的中断恢复能够与连续训练进行位级等价验证。
5. TinyGPT 的 Norm、Position、MLP 和 K/V head 数可独立组合，同时保留 v0.2 classic 权重结构。
6. learned position 使用安全整窗重建；RoPE 使用显式全局位置和有界 rolling KV Cache。
7. Checkpoint 可形成版本化比较报告，显式判断数据、Tokenizer、Token 预算和 seed 是否可比。
8. 核心 Attention、Tokenizer 和训练逻辑保持可阅读、可测试，不用高级框架隐藏关键过程。

当前架构不是生产级推理服务，不包含分布式训练、混合精度、动态批处理、模型服务调度或不可信 Checkpoint 的安全反序列化。

## 3. 系统上下文

```mermaid
flowchart LR
    User[用户 / CLI] --> Config[实验 YAML]
    User --> Corpus[UTF-8 语料]

    Config --> TokenizerApp[Tokenizer 训练]
    Corpus --> TokenizerApp
    TokenizerApp --> TokenizerArtifact[Tokenizer JSON]

    Config --> DataApp[数据准备]
    Corpus --> DataApp
    TokenizerArtifact --> DataApp
    DataApp --> TokenCache[Token Cache<br/>manifest + bin + mmap]

    Config --> TrainApp[训练器]
    TokenizerArtifact --> TrainApp
    TokenCache --> TrainApp
    TrainApp --> Checkpoint[Checkpoint v2]
    TrainApp --> Metrics[JSONL 指标]

    Checkpoint --> EvalApp[评估器]
    TokenCache --> EvalApp
    EvalApp --> EvalResult[Validation metrics]

    Checkpoint --> GenerateApp[生成器]
    GenerateApp --> Text[Token IDs / 文本]

    Checkpoint --> CompareApp[实验比较器]
    Metrics --> CompareApp
    CompareApp --> CompareResult[版本化 JSON / Markdown]
```

系统由五类外部输入或输出组成：

- 实验配置：定义数据、Tokenizer、模型和训练参数。
- 原始语料：一个或多个 UTF-8 文本文件。
- Tokenizer Artifact：可独立加载的 JSON 状态。
- Token Cache：按内容寻址的二进制 Token 流。
- Checkpoint 与日志：训练状态、恢复证据和指标记录。

## 4. 逻辑分层

| 层 | 主要模块 | 职责 |
| --- | --- | --- |
| 命令与应用编排层 | `tokenizer/train.py`、`prepare_data.py`、`train.py`、`evaluate.py`、`generate.py`、`compare.py` | 解析 CLI、加载配置、组织完整用例 |
| 配置层 | `config.py` | YAML 反序列化、类型转换、默认值、未知字段和约束校验 |
| Tokenizer 领域层 | `tokenizer/base.py`、`char.py`、`byte_bpe.py` | 训练词表、编解码、状态序列化和恢复 |
| 数据领域层 | `data.py`、`data_cache.py` | 文档读取、切分、编码、数据身份、缓存和 batch |
| 模型领域层 | `model/bigram.py`、`norm.py`、`position.py`、`attention.py`、`mlp.py`、`block.py`、`gpt.py` | Bigram、RMSNorm、RoPE、MHA/GQA 和 Decoder-only Transformer |
| 训练、推理与实验层 | `train.py`、`evaluate.py`、`generate.py`、`experiment.py`、`compare.py` | 优化、验证、采样、KV Cache、实验身份与比较 |
| 持久化与运行时层 | `checkpoint.py`、`runtime.py` | Checkpoint、RNG、设备选择、日志和运行指标 |

依赖方向遵循“应用层依赖领域层，领域层依赖配置和 PyTorch/NumPy 基础能力”。模型不会读取 YAML、语料或 Checkpoint；Tokenizer 也不依赖训练器。

## 5. 代码结构

```text
src/tinyllm/
├── config.py                 # ExperimentConfig 及子配置
├── runtime.py                # seed、device、同步、JSONL logger
├── tokenizer/
│   ├── base.py               # Tokenizer 抽象接口与工厂
│   ├── char.py               # 字符级 Tokenizer
│   ├── byte_bpe.py           # Byte-level BPE
│   └── train.py              # Tokenizer CLI
├── data.py                   # 文档、切分、编码、TokenBatcher
├── data_cache.py             # 指纹、manifest、bin、mmap、并发锁
├── prepare_data.py           # 数据缓存 CLI
├── model/
│   ├── bigram.py             # Bigram 基线
│   ├── norm.py               # RMSNorm 与 Norm 工厂
│   ├── position.py           # RoPE 频率与旋转
│   ├── attention.py          # 显式 MHA/GQA 因果自注意力
│   ├── mlp.py                # GELU MLP / SwiGLU
│   ├── block.py              # Pre-Norm Transformer Block
│   └── gpt.py                # TinyGPT 与 PastKeyValues
├── checkpoint.py             # Checkpoint v1/v2 读取与恢复证据
├── train.py                  # 训练、验证、保存与恢复
├── evaluate.py               # Checkpoint 验证集评估
├── generate.py               # 采样、learned rebuild、RoPE rolling Cache
├── experiment.py             # 实验身份与指标提取
└── compare.py                # JSON/Markdown 比较报告
```

## 6. 配置架构

所有公开用例以一个 YAML 文件为入口。`ExperimentConfig` 聚合四个不可变配置对象：

```text
ExperimentConfig
├── name
├── seed
├── DataConfig
├── TokenizerConfig
├── ModelConfig
└── TrainingConfig
```

### 6.1 DataConfig

定义训练/验证文件、验证集比例、字符编码、清洗策略、EOS 策略和缓存位置。没有显式验证文件时，系统从训练语料尾部切出验证集。

### 6.2 TokenizerConfig

定义 `char` 或 `byte_bpe`、Tokenizer 文件路径、目标词表大小、最低 pair 频率、预分词策略及特殊 Token。

### 6.3 ModelConfig

定义 `bigram` 或 `gpt`、上下文长度、层数、隐藏维度、Query/KV head 数、FFN 维度、Norm、Position Encoding、MLP、Dropout、Bias 和 Embedding 权重共享。新增字段的 classic 默认值是 `layernorm`、`learned`、`gelu` 和 `n_kv_heads=n_heads`；因此缺失 v0.3 字段的 v0.2 配置会规范化为原结构。

配置中的 `vocab_size=0` 表示由实际 Tokenizer 注入。构建模型前，系统使用 `with_vocab_size()` 生成有效模型配置；如果显式配置的词表大小与 Tokenizer 不一致，则立即失败。

### 6.4 TrainingConfig

定义 batch size、最大 step、学习率、最小学习率、权重衰减、梯度裁剪、调度器、warmup、评估/日志/保存频率、设备和输出路径。

配置解析会拒绝未知字段和非法取值，避免拼写错误被静默忽略。`ExperimentConfig.to_dict()` 生成可持久化配置，Checkpoint 中保存的是已经注入真实词表大小的有效模型配置。

## 7. Tokenizer 架构

### 7.1 统一接口

抽象类 `Tokenizer` 定义以下稳定能力：

```python
train(corpus)
encode(text, *, add_bos=False, add_eos=False) -> list[int]
decode(ids, *, errors="strict") -> str
to_dict() -> dict
save(path)
```

`tokenizer_from_dict()` 和 `load_tokenizer()` 根据序列化状态中的类型字段恢复具体实现。训练、评估和生成只依赖该抽象接口。

### 7.2 CharTokenizer

- 以 Python Unicode 字符为普通词表单元。
- 稳定排序字符，保证相同训练语料产生相同 ID。
- 支持 BOS、EOS、UNK 等特殊 Token。
- 词表内文本满足严格往返编码。

### 7.3 ByteBPETokenizer

- 将文本编码为 UTF-8 bytes，基础词表覆盖 256 个 byte。
- 在文档边界内统计相邻 pair，并按稳定规则逐次 merge。
- 编码时严格按照已保存的 merge 优先级执行。
- 普通 UTF-8 文本不依赖 UNK 即可往返。
- 支持 `none` 和 `whitespace` 预分词边界。

### 7.4 Tokenizer 身份

系统对 `tokenizer.to_dict()` 的规范 JSON 计算 SHA-256。该指纹绑定完整词表、特殊 Token 和 BPE merge 状态，不依赖本地文件路径。数据缓存和 Checkpoint 都使用该指纹阻止 Token ID 语义漂移。

## 8. 数据与缓存架构

### 8.1 文档读取和切分

每个配置文件路径被视为一个文档，空文件不进入有效文档列表。切分发生在 Tokenization 和上下文窗口构造之前：

- 有显式验证文件：训练和验证文档分别读取。
- 多个训练文档：按配置顺序把尾部文档划入验证集，数量由比例、`round` 和边界夹紧共同决定。
- 单个训练文档：按 Unicode code point 位置切分连续文本。

`add_eos_between_documents=true` 是兼容字段名，实际语义是为每个非空文档末尾追加 EOS，包括最后一个文档。多个文档不允许在没有 EOS 的情况下直接 packing。

### 8.2 数据身份

`build_data_identity()` 对以下规范化信息计算 SHA-256：

- 按配置顺序排列的训练、验证文件 SHA-256 和字节数。
- 显式验证集或验证比例。
- 切分算法、算法版本、取整规则和单文档切分单位。
- 文本 encoding、cleaning 和规范化 EOS 策略。
- Tokenizer 指纹与词表大小。
- 数据流水线版本和 Token Cache 格式版本。

文件绝对路径只用于诊断，不参与指纹，因此内容相同的文件移动位置后仍保持同一数据身份。

### 8.3 Token Cache

缓存按数据指纹寻址：

```text
artifacts/token-cache/<data-fingerprint>/
├── .build.lock
├── manifest.json
├── train.bin
└── validation.bin
```

Token ID 使用能够容纳词表的最紧凑 little-endian unsigned dtype：

| 词表范围 | 存储 dtype |
| --- | --- |
| `vocab_size <= 2^16` | `<u2` |
| `vocab_size <= 2^32` | `<u4` |
| 更大 | `<u8` |

manifest 保存格式版本、数据身份、源文件元数据、Tokenizer 指纹、规范化数据配置、文档数量，以及两个二进制文件的文件名、Token 数、字节数和 SHA-256。

### 8.4 缓存构建与命中

```mermaid
flowchart TD
    Start[配置 + Tokenizer + 语料] --> Identity[计算数据身份]
    Identity --> Load{manifest 与 bin<br/>是否完整有效?}
    Load -- 是 --> Mmap[只读 numpy.memmap]
    Load -- 否 --> Lock[获取同指纹单写者锁]
    Lock --> Recheck{等待后缓存<br/>是否已有效?}
    Recheck -- 是 --> Mmap
    Recheck -- 否 --> Encode[读取、切分、编码]
    Encode --> Rehash[重新计算源数据身份]
    Rehash --> Stable{身份是否未变化?}
    Stable -- 否 --> Abort[中止并提示重试]
    Stable -- 是 --> TempBin[写同目录临时 bin]
    TempBin --> ReplaceBin[原子替换 bin]
    ReplaceBin --> Manifest[最后原子提交 manifest]
    Manifest --> Validate[重新完整校验]
    Validate --> Mmap
```

命中缓存时会校验：

- manifest JSON、格式版本和数据指纹。
- Tokenizer 指纹与最紧凑 dtype。
- 固定文件名、Token 数和字节数。
- 二进制 SHA-256，因此可以发现等长内容损坏。
- 所有 Token ID 均小于 `vocab_size`。

构建者通过本机文件锁串行化。等待者获得锁后重新检查缓存，避免重复编码。同一份语料在编码前后会各计算一次身份，防止文件在构建过程中变化后被提交到旧指纹目录。

### 8.5 TokenBatcher

`TokenBatcher` 接收一维 Token 流和 `context_length=T`，生成：

```text
x = tokens[i : i + T]
y = tokens[i + 1 : i + T + 1]
```

- 训练使用私有 CPU `torch.Generator` 随机抽取起点；其状态进入 Checkpoint。
- 验证按固定起点顺序生成 batch，窗口步长为 `context_length`。
- mmap 路径只读取当前 batch 的索引窗口，再转换为 `torch.long`。
- 完整 Token 流不会复制成常驻的 PyTorch LongTensor。

## 9. 模型架构

### 9.1 统一模型边界

训练器依赖的普通前向接口是：

```python
logits = model(input_ids)  # [B, T, vocab_size]
```

Bigram 和 TinyGPT 都满足该接口。`build_model(ModelConfig)` 负责选择具体模型，训练 loss 和生成参考路径不需要知道模型内部结构。

### 9.2 Bigram 基线

Bigram 使用形状为 `[vocab_size, vocab_size]` 的 Embedding 表。每个输入 Token ID 直接索引出下一个 Token 的 logits。它用于验证 Tokenizer、batch、loss、优化、Checkpoint 和生成链路，不支持 KV Cache：

```text
input_ids [B,T] → token_embedding → logits [B,T,V]
```

### 9.3 可组合 TinyGPT

```mermaid
flowchart LR
    IDs[input_ids B×T] --> Tok[Token Embedding]
    Pos{Position Encoding} --> Learned[Learned Embedding]
    Pos --> RoPE[RoPE on Q/K]
    Learned --> Add((+))
    Tok --> Add
    Add --> Drop[Embedding Dropout]
    Drop --> Blocks[N × TransformerBlock]
    RoPE --> Blocks
    Blocks --> Norm[Final LayerNorm / RMSNorm]
    Norm --> Head[LM Head]
    Head --> Logits[logits B×T×V]
```

Classic TinyGPT 使用 learned absolute position embedding、LayerNorm、GELU MLP 和 MHA；其参数名和 shape 与 v0.2 相同。Modern 组件可正交选择 RMSNorm、RoPE、SwiGLU 和 GQA。RoPE 模型不创建 learned position 参数。默认 LM Head 与 Token Embedding 共享权重，但可由配置关闭。

单个 Pre-Norm Block 的计算为：

```text
x = x + CausalSelfAttention(ConfiguredNorm(x))
x = x + ConfiguredMLP(ConfiguredNorm(x))
```

GELU MLP 为 `Linear(d_model,d_ff) → GELU → Linear(d_ff,d_model) → Dropout`。SwiGLU 分别计算 gate/value 上投影，经 `SiLU(gate) × value` 后执行 down projection；RMSNorm 使用 float32 RMS 统计且没有 bias。

### 9.4 Causal MHA/GQA 与 RoPE

Attention 显式执行以下步骤：

1. MHA classic 路径用原 `qkv_projection` 一次生成 Q/K/V；GQA 路径使用稳定的独立 Q/K/V 投影。
2. Q 拆成 `[B,n_heads,T,head_dim]`，K/V 拆成 `[B,n_kv_heads,T,head_dim]`。
3. RoPE 模式按显式全局位置旋转 Q/K；K 进入 Cache 后不再重新旋转。
4. 计算前只在临时 Attention 视图中按 group 复制 K/V，持久化 Cache 不复制。
5. 计算 `Q @ K^T / sqrt(head_dim)`。
6. 在 Softmax 前应用因果 mask；长 RoPE 参考前向同时限制每个 Query 只能看到最近 `context_length` 个位置。
7. Softmax 在 float32 中计算，再转回查询 dtype。
8. Attention weights 聚合 V，多头合并后做输出投影。

模型要求 `d_model % n_heads == 0`、`n_heads % n_kv_heads == 0`；RoPE 还要求偶数 `head_dim`。cached forward 的总长度不能超过 `context_length`，无缓存 RoPE 严格参考允许完整前缀，但 Attention 可见窗口仍有界。

### 9.5 KV Cache API

每层 Cache 为：

```text
(key, value)
key/value: [B, n_kv_heads, cached_length, head_dim]
```

`CausalSelfAttention` 接收单层 `past_key_value`；`TransformerBlock` 透传并返回更新后的 Cache；`TinyGPT` 使用 tuple-compatible `PastKeyValues` 聚合每层 Cache，并携带 `next_position` 与 `position_encoding` 身份。rolling eviction 替换张量时保留这两个元数据，因此错误的全局位置会在 Attention 计算前被拒绝。

使用 Cache 时：

- 当前 K/V 追加到历史 K/V。
- causal mask 从 `past_length` 对应的行开始选择。
- 当前 Token 的位置由 `position_offset` 显式定义；无淘汰的旧式调用仍兼容从 `past_length` 推断。
- 层数、各层长度、batch、head、head_dim、dtype、device 和上下文上限均会校验。

普通 `model(input_ids)` 仍只返回 logits；只有 `use_cache=True` 才返回 `(logits, updated_past_key_values)`。KV Cache 的一致性承诺限定在推理模式。

## 10. 训练架构

```mermaid
sequenceDiagram
    actor User
    participant Train as train_experiment
    participant Config as ExperimentConfig
    participant Tok as Tokenizer
    participant Data as Data/TokenCache
    participant Model as Model
    participant Opt as AdamW
    participant Log as JSONL Logger
    participant Ckpt as Checkpoint

    User->>Train: config, optional resume
    Train->>Config: load + validate YAML
    Train->>Tok: load tokenizer state
    Train->>Data: build identity and batchers
    Train->>Model: build effective model
    Train->>Opt: build parameter groups
    opt resume supplied
        Train->>Ckpt: load and validate evidence
        Ckpt-->>Model: state_dict after validation
        Ckpt-->>Opt: optimizer state after validation
        Ckpt-->>Data: restore sampler RNG
    end
    loop step = start+1 ... target
        Train->>Data: sample training batch
        Train->>Model: forward
        Train->>Model: cross-entropy backward
        Train->>Opt: clip gradients + step
        Train->>Log: training metrics
        opt evaluation point
            Train->>Data: deterministic validation batches
            Train->>Model: eval forward
            Train->>Log: validation metrics
            Train->>Ckpt: save best if improved
        end
        opt checkpoint point
            Train->>Ckpt: save latest
        end
    end
    Train->>Ckpt: save final latest
```

### 10.1 Loss

模型输出 `[B,T,V]`，目标为 `[B,T]`。训练器展平 batch 和时间维，通过 PyTorch cross entropy 计算 next-token loss。

### 10.2 Optimizer

训练使用 AdamW：

- 参数维度大于等于 2 的矩阵权重进入 weight-decay 组。
- Bias、LayerNorm 等向量参数进入零 weight-decay 组。
- 每一步在反向传播后执行可配置的全局梯度范数裁剪。

### 10.3 学习率

支持：

- constant learning rate。
- linear warmup 后 cosine decay 至 `min_learning_rate`。

`max_steps` 会影响 cosine 轨迹，因此属于恢复签名的一部分。测试用 `stop_after_step` 只模拟中断，不改变计划终点。

### 10.4 验证和保存

验证使用确定性顺序 batch，并按 Token 数加权汇总平均 loss。模型在验证期间切换到 `eval()`，结束后恢复原训练状态。

- `best.pt`：验证 loss 创新低时保存。
- `latest.pt`：按保存周期和训练结束保存。
- 保存发生在完整 optimizer step 之后。

## 11. Checkpoint 与恢复架构

### 11.1 Checkpoint v2 内容

| 类别 | 主要字段 |
| --- | --- |
| 格式 | `format_version`、`schema_revision` |
| 训练状态 | `model_state`、`optimizer_state`、`step`、`tokens_seen` |
| 实验身份 | 有效 `config`、Tokenizer 状态及指纹、`data_fingerprint` |
| 优化轨迹 | `resume_signature`、`best_validation_loss` |
| 精确恢复环境 | resolved device type、参数 dtype、PyTorch 版本、确定性开关 |
| RNG | Python、PyTorch CPU、可用的 CUDA/MPS、训练 batch sampler RNG |
| 诊断 | Git revision、Torch version、Tokenizer 原路径、`extra_state` |

Checkpoint 先写同目录临时文件，再通过 `os.replace` 原子替换目标文件。

### 11.2 恢复签名

恢复签名是规范 JSON 的 SHA-256，覆盖：

- seed 和有效模型配置。
- batch size、最大 step。
- 学习率、最小学习率、调度器和 warmup。
- weight decay、gradient clipping。
- 配置中的训练设备类型。
- Optimizer 类型标识。

日志、评估和保存频率及输出路径不进入签名，因为它们不应改变优化轨迹。

### 11.3 严格恢复顺序

```mermaid
flowchart TD
    Load[反序列化 Checkpoint] --> Format{格式支持?}
    Format -- 否 --> Reject[拒绝]
    Format -- 是 --> Tok{Tokenizer 指纹一致?}
    Tok -- 否 --> Reject
    Tok -- 是 --> Model{有效模型配置一致?}
    Model -- 否 --> Reject
    Model -- 是 --> Data{数据指纹一致?}
    Data -- 否 --> Reject
    Data -- 是 --> Signature{恢复签名一致?}
    Signature -- 否 --> NonExact{显式允许非精确?}
    Signature -- 是 --> Env{环境与 sampler RNG 有效?}
    Env -- 否 --> NonExact
    Env -- 是 --> Exact[exact_resume = true]
    NonExact -- 否 --> Reject
    NonExact -- 是 --> Continue[exact_resume = false]
    Exact --> LoadState[加载模型、优化器和 RNG]
    Continue --> LoadState
```

所有身份校验在 `model.load_state_dict()` 和 `optimizer.load_state_dict()` 前完成。CPU FP32 的自动化测试在独立进程中比较连续训练与中断恢复后的模型、优化器、step、Token 数、全局 RNG 和 batch RNG。

### 11.4 三种恢复模式

| 模式 | 授权 | 数据身份 | 恢复签名/环境 | 日志语义 |
| --- | --- | --- | --- | --- |
| v2 严格恢复 | 默认 | 必须一致 | 必须一致且状态完整 | `exact_resume=true` |
| v2 非精确继续 | `--allow-non-exact-resume` | 仍必须一致 | 允许配置变化或证据不完整 | `exact_resume=false` |
| v1 遗留继续 | `--allow-legacy-resume` | 无法证明 | 无法证明 | `exact_resume=false`, `data_identity_verified=false` |

v0.1 Checkpoint 可直接用于评估和生成；只有继续训练时才需要 legacy 授权。新的 `max_steps` 小于 Checkpoint 当前 step 时始终拒绝继续。

## 12. 评估架构

`evaluate_checkpoint()` 完成以下工作：

1. 加载 Checkpoint 内嵌的配置和 Tokenizer。
2. 验证 Tokenizer 指纹。
3. 根据当前语料和 Tokenizer 构建或命中数据缓存。
4. 构建模型并严格加载权重。
5. 使用确定性验证 batch 计算 Token 加权 loss 和 perplexity。

评估返回 step、tokens_seen、验证 Token 数、loss 和 perplexity，不加载 optimizer 状态用于计算。

## 13. 生成与 KV Cache 架构

### 13.1 生成入口

`generate_from_checkpoint()` 从 Checkpoint 内嵌状态恢复模型和 Tokenizer，然后调用 `generate_tokens()`。生成支持：

- greedy。
- temperature。
- top-k。
- top-p / nucleus sampling。
- 固定随机种子。
- EOS 提前停止。
- 可选 BOS 和空 prompt 回退。

logits 的过滤顺序是 temperature → top-k → top-p。

### 13.2 双 Cache 策略

```mermaid
flowchart TD
    Prompt[Prompt Token IDs] --> Window[取最后 context_length]
    Window --> Prefill[一次 prefill<br/>返回 logits + 每层 K/V]
    Prefill --> Sample[采样 next token]
    Sample --> EOS{EOS 或达到上限?}
    EOS -- 是 --> Done[返回 GenerationResult]
    EOS -- 否 --> Position{Position 类型?}
    Position -- learned --> Full{cached_length 已满?}
    Full -- 否 --> Decode[只输入新 Token<br/>追加 K/V]
    Decode --> Sample
    Full -- 是 --> Rebuild[取最新完整滑动窗口<br/>重新 prefill]
    Rebuild --> Sample
    Position -- RoPE --> Evict{cached_length 已满?}
    Evict -- 是 --> DropOld[左侧淘汰最旧 K/V]
    Evict -- 否 --> RopeDecode[保留 Cache]
    DropOld --> RopeDecode[只输入新 Token<br/>使用单调全局位置]
    RopeDecode --> Sample
```

TinyGPT 通过 `supports_kv_cache=True` 声明能力；Bigram 声明为 false 并自动使用无缓存参考路径。生成器不依赖具体模型类名。

使用 learned absolute position embedding 时，一旦窗口滑动，保留旧 Cache 会让位置语义错误，因此仍对最新窗口完整 prefill。RoPE 的 K 已绑定原全局位置：生成器在送入新 Token 前从每层 Cache 左侧淘汰旧 K/V，当前 Token 使用单调 `position_offset`，全程不重建。

### 13.3 一致性与工作量

CPU FP32 推理验收要求：

- prefill logits 与普通 forward：`atol=rtol=1e-6`。
- 逐 Token decode 最后位置 logits：`atol=rtol=1e-5`。
- greedy 和固定 seed 的 top-k/top-p 序列与参考路径一致。

在不重建且生成 `G` 个 Token 的场景中，Prompt 长度为 `P`：

```text
RoPE KV Cache 输入 Token 数 = min(P, context_length) + G - 1
RoPE 严格参考输入 Token 数 = Σ(min(P, context_length) + i), i ∈ [0, G-1]
```

两条路径的 forward 调用次数相同，但 Cache 路径避免重复处理历史 Token。

### 13.4 GenerationResult

| 字段 | 含义 |
| --- | --- |
| `text` / `new_text` | 完整解码文本 / 新生成文本 |
| `token_ids` / `new_token_ids` | 完整 Token 序列 / 新生成 Token |
| `kv_cache_requested` | 调用方是否请求使用 Cache |
| `used_kv_cache` | 是否至少实际执行过一次 cached forward |
| `model_forward_calls` | 模型前向调用次数 |
| `model_input_tokens` | 所有前向调用处理的输入 Token 总数 |
| `cache_rebuilds` | 滑动窗口 Cache 重建次数 |
| `cache_evictions` | RoPE rolling Cache 左侧淘汰的 Token 位置数 |
| `peak_kv_cache_bytes` | 所有层 K/V Cache 的实际峰值字节数 |
| `peak_kv_cache_bytes_per_layer` | 每一层 K/V Cache 的实际峰值字节数 |
| `position_encoding` | 当前生成的 Position Encoding |
| `position_parameters` | learned/RoPE 位置参数量 |
| `theoretical_kv_cache_bytes_per_layer` / `all_layers` | 当前配置在上下文上限时的理论 Cache 字节数 |
| `kv_cache_fallback_reason` | 不支持 Cache 时的回退原因，否则为 null |

生成零个 Token 时即使请求了 Cache，`used_kv_cache` 也为 false。

## 14. 运行时、设备与可观测性

### 14.1 设备选择

`select_device()` 支持 `auto`、`cpu`、`cuda` 和 `mps`。`auto` 的优先顺序为 CUDA → MPS → CPU。显式请求不可用设备会失败，不会静默回退。

### 14.2 随机性

`set_seed()` 设置 Python 和 PyTorch RNG，并在可用时设置 CUDA/MPS。训练 batch 使用独立 CPU Generator，避免训练采样序列与模型全局随机调用耦合。

### 14.3 JSONL 事件

训练日志每行是一个独立 JSON 对象：

- `run_start`：完整有效配置及 SHA-256、设备/dtype、架构、参数、数据/Tokenizer/Git/Python/PyTorch 身份和恢复可信度。
- `train`：step、tokens_seen、loss、perplexity、学习率、梯度范数、吞吐和设备内存。
- `validation`：验证 loss、perplexity、best loss、是否改进。
- `run_end`：最终 step、Token 数、wall-clock 和 Checkpoint 路径。可比较指标摘要同时写入 Checkpoint `extra_state`，使比较不依赖本机日志路径。

### 14.4 实验比较

`tinyllm-compare` 从两个或更多 Checkpoint 提取身份、参数、训练/验证指标，并在同一设备和固定 Prompt 上测量生成吞吐、模型输入 Token、Cache rebuild/eviction 和峰值字节。数据指纹、Tokenizer 指纹、训练 Token 预算或 seed 不一致时，报告明确标记 `comparable=false`；单 seed 比较始终附带统计证据有限警告。输出为版本化 JSON，可同时生成 Markdown 摘要。

JSONL 同时输出到 stdout 和配置文件，便于命令行观察及后续脚本处理。

## 15. 持久化 Artifact

| Artifact | 默认/示例位置 | 所有者 | 生命周期 |
| --- | --- | --- | --- |
| Tokenizer JSON | `artifacts/char-tokenizer.json` | Tokenizer CLI | 配置或语料变化后重新训练 |
| Token Cache | `artifacts/token-cache/<fingerprint>/` | Data Cache | 内容寻址，可跨实验复用 |
| Latest Checkpoint | `checkpoints/<experiment>/latest.pt` | Trainer | 周期和训练结束更新 |
| Best Checkpoint | `checkpoints/<experiment>/best.pt` | Trainer | 验证 loss 改进时更新 |
| Metrics JSONL | `logs/*.jsonl` | Trainer | 追加写入 |
| Comparison | `artifacts/comparisons/*.json` / `*.md` | Compare CLI | 按评审需求生成 |
| Distribution | `dist/*.whl`, `dist/*.tar.gz` | 构建流程 | 发布产物 |

本地语料、Artifact、Checkpoint 和日志默认被 Git 忽略。

## 16. 正确性、并发与故障边界

### 16.1 核心不变量

1. Tokenizer 指纹相同，Token ID 语义才被视为相同。
2. 数据指纹相同，才允许复用 Token Cache 或执行 v2 恢复。
3. `x[:,1:] == y[:,:-1]`，且采样起点必须存在后继 Token。
4. learned-position 普通前向不得超过上下文上限；长 RoPE 参考前向必须使用有界局部因果 mask。
5. Cache 层数、长度、`n_kv_heads`、shape、dtype 和 device 必须一致。
6. 只有所有精确恢复证据通过校验，才能记录 `exact_resume=true`。
7. 窗口滑动后必须重建 learned-position KV Cache。
8. RoPE 超窗后必须只淘汰 K/V、保持全局位置单调，且 `cache_rebuilds == 0`。

### 16.2 原子性与故障恢复

- Token 二进制和 manifest 使用同目录临时文件与原子替换。
- manifest 最后提交，是缓存完整性的提交标志。
- Checkpoint 使用临时文件和原子替换。
- 缓存缺失、截断、等长损坏或越界 Token 会触发重建。
- 数据构建期间源文件变化会中止，而不是提交错误身份。

### 16.3 安全边界

Checkpoint 使用 `torch.load(..., weights_only=False)` 读取完整 Python/PyTorch 状态，因此只应加载可信来源文件。不可信模型格式迁移不属于 v0.3 范围。

缓存锁只保证同一主机上的构建协调，不承诺跨主机共享文件系统的一致性。

## 17. 测试与质量架构

测试分为：

- Tokenizer 往返、确定性、BPE merge 与边界测试。
- 数据切分、batch 偏移、mmap 和缓存损坏/并发测试。
- 模型 shape、因果性、参数量、RMSNorm/RoPE/SwiGLU/GQA 参考公式和单 batch 过拟合测试。
- Checkpoint 兼容、严格校验和独立进程精确恢复测试。
- KV Cache prefill、MHA/MQA/GQA bytes、learned rebuild、RoPE rolling、长序列采样和工作量测试。
- CLI 端到端训练、评估、JSON 生成和实验比较测试。

CI 执行：

```text
dependency sync
  → ruff format --check
  → ruff check
  → pytest + overall coverage >= 87%
  → data_cache/checkpoint/gpt 及 v0.3 新模块 coverage >= 90%
  → source distribution + wheel build
```

详细需求到测试映射见 [VERIFICATION.md](VERIFICATION.md)。

## 18. 扩展点

### 18.1 新 Tokenizer

实现 `Tokenizer` 接口、稳定 `to_dict()` 状态和工厂恢复分支，即可接入数据、训练、评估和生成链路。

### 18.2 新模型

普通训练模型只需实现 `model(input_ids) -> logits`，并在 `build_model()` 注册。需要 KV Cache 时，应提供显式 capability 和与 TinyGPT 等价的 cache 参数语义。

### 18.3 新数据流水线

任何会改变 Token 流的清洗、切分或 packing 逻辑都必须：

1. 进入规范化数据身份。
2. 升级数据流水线版本或缓存格式版本。
3. 提供失效、命中和 batch 正确性测试。

### 18.4 新训练能力

增加 optimizer、梯度累积、混合精度或分布式训练时，需要重新定义：

- 恢复签名覆盖范围。
- Checkpoint 必需状态。
- 精确恢复的设备和数值承诺。
- tokens_seen 和有效 batch size 的语义。

## 19. 当前限制

- 首次缓存构建会把原始文档和编码 Token ID 暂时放在内存中。
- KV Cache 只服务单次生成调用，不跨请求共享。
- learned position 上下文滑动后仍会完整重建 Cache；RoPE 已支持有界 rolling eviction，但尚无预分配环形缓冲区。
- 没有 FlashAttention、混合精度、`torch.compile` 或分布式训练。
- 位级恢复的自动化承诺限定为相同 PyTorch 和运行设置下的 CPU FP32。
- 没有生产服务层、鉴权、限流、在线监控和多租户隔离。

这些限制保持了核心实现的教学可读性，并为后续版本提供了清晰的演进边界。
