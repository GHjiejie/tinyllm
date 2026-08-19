# TinyLLM 项目需求文档

> 使用 PyTorch 从零实现一个可训练、可评估、可保存、可推理的袖珍 Decoder-only Language Model。

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 项目名称 | TinyLLM |
| 文档版本 | v1.0 |
| 文档状态 | 已确认，可进入开发 |
| 更新日期 | 2026-08-20 |
| 目标读者 | 项目开发者、学习者、代码审查者 |

## 2. 背景

本项目以理解大语言模型的完整工作链路为首要目的。项目不追求短期内实现聊天助手，也不以模型规模或生成质量作为唯一成果，而是要求开发者亲手打通以下流程：

```text
原始文本
  → Tokenizer 训练与编码
  → Token IDs
  → Dataset 与 Batch
  → Decoder-only Transformer
  → Cross-Entropy Loss 与反向传播
  → 训练、验证与 Checkpoint
  → 自回归生成与采样
```

项目使用 Python 和 PyTorch，但核心学习模块不得直接依赖 Hugging Face Transformers、Hugging Face Tokenizers 或 `torch.nn.Transformer` 完成。

## 3. 项目目标

### 3.1 核心目标

1. 从零实现字符级 Tokenizer，并在后续阶段实现 Byte-level BPE Tokenizer。
2. 从 Bigram Language Model 开始验证语言模型训练链路。
3. 从基础张量运算实现一个 Decoder-only Transformer，而不是调用封装好的 Transformer 模块。
4. 使用几十 MB 以内的合法文本语料，训练约 4M 参数的模型。
5. 支持训练、验证、保存、恢复和文本生成。
6. 通过自动化测试验证 Tokenizer、因果掩码、模型前向计算、训练和 Checkpoint 的正确性。
7. 记录训练过程中的关键指标，使实验结果可解释、可比较、可复现。

### 3.2 成功标准

项目达到以下状态时，视为完成首个稳定版本：

- 可以通过命令行完成数据准备、训练、评估和生成。
- 字符级 Tokenizer 和 Byte-level BPE Tokenizer 均可正确往返编码 UTF-8 文本。
- Bigram 与 TinyGPT 共用同一套 Dataset、训练和生成接口。
- 模型能够将一个固定 batch 过拟合到接近零 loss。
- 修改未来位置的输入，不会影响此前位置的 logits。
- 训练集与验证集指标被分开记录，验证 loss 能够正常计算。
- Checkpoint 重新加载后，相同模型输入产生相同 logits。
- 约 4M 参数的 TinyGPT 能够从 prompt 连续生成结构上类似训练语料的文本。

## 4. 非目标

首个稳定版本不包含以下内容：

- 训练 7B 或更大规模模型。
- 对标 ChatGPT 的问答、指令遵循或事实准确性。
- 指令微调、RLHF、DPO、RAG、工具调用或多模态能力。
- 分布式训练、多机训练或生产级在线服务。
- 自研 Tensor、Autograd、矩阵乘法、CUDA Kernel 或深度学习框架。
- MoE、FlashAttention、量化和投机解码。
- 为追求性能而牺牲核心实现的可读性。

## 5. 设计原则

### 5.1 正确性优先

每增加一个复杂模块，必须先用最小输入或参考实现验证其正确性。训练 loss 下降和生成文本看似合理，不能替代单元测试。

### 5.2 先打通链路，再增加复杂度

Tokenizer、Dataset、训练循环和生成流程应先由 Bigram 模型验证，再接入 Transformer。Byte-level BPE 不得阻塞字符级 TinyGPT 的首次训练。

### 5.3 教学实现优先

第一版 Attention 必须显式完成 Q、K、V 投影、缩放点积、因果掩码、Softmax 和 Value 聚合。后续可以接入 PyTorch 优化算子作为等价实现和性能对照。

### 5.4 配置驱动与可复现

模型结构、数据路径、训练超参数和生成参数不得散落在代码中。相同配置、随机种子和输入应尽可能得到可复现的结果。

### 5.5 模块边界稳定

Tokenizer、Dataset、Model、Trainer 和 Generator 应通过明确接口交互，使字符 Tokenizer 可以替换为 Byte-level BPE，Bigram 可以替换为 TinyGPT，而不需要重写其余链路。

## 6. 用户使用流程

### 6.1 训练流程

```text
准备 UTF-8 文本
  → 划分训练集与验证集
  → 训练或加载 Tokenizer
  → 将文本编码为 Token IDs
  → 训练 Bigram 或 TinyGPT
  → 定期执行验证并保存 Checkpoint
```

### 6.2 推理流程

```text
加载配置、Tokenizer 和 Checkpoint
  → 编码 prompt
  → 截取最大上下文窗口
  → 自回归预测下一个 Token
  → 根据采样策略选择 Token
  → 遇到 EOS 或达到长度上限后解码文本
```

### 6.3 目标命令行体验

具体参数名称可在实现时调整，但稳定版本至少应提供等价能力：

```bash
python -m tinyllm.tokenizer.train --config configs/char.yaml
python -m tinyllm.train --config configs/bigram.yaml
python -m tinyllm.train --config configs/tiny-gpt.yaml
python -m tinyllm.evaluate --checkpoint checkpoints/latest.pt
python -m tinyllm.generate --checkpoint checkpoints/latest.pt --prompt "宇宙"
```

## 7. 功能需求

### 7.1 Tokenizer

#### TOK-001 统一接口

所有 Tokenizer 必须实现以下能力：

- `train(corpus)`：从训练语料建立词表或 merge 规则。
- `encode(text)`：将字符串转换为整数 ID 序列。
- `decode(ids)`：将整数 ID 序列转换为字符串。
- `save(path)` 与 `load(path)`：持久化并恢复完整 Tokenizer 状态。
- 暴露 `vocab_size`、特殊 Token ID 和版本信息。

#### TOK-002 字符级 Tokenizer

第一阶段必须实现字符级 Tokenizer：

- 支持任意合法 Python Unicode 字符串。
- 至少定义 `<bos>`、`<eos>` 和 `<unk>`；只有变长 batch 确实需要补齐时才使用 `<pad>`。
- 词表排序规则必须稳定，确保相同语料生成相同 Token ID。
- 对词表内文本满足 `decode(encode(text)) == text`。

#### TOK-003 Byte-level BPE Tokenizer

稳定版本必须实现 Byte-level BPE：

- 将文本编码为 UTF-8 bytes，基础词表覆盖全部 256 个 byte。
- 在 byte 序列上统计相邻 pair 并按确定性规则执行 merge。
- 保存 merge 列表及其优先级，并在编码时严格复用训练顺序。
- 任意合法 UTF-8 文本均可无 `<unk>` 地往返编码。
- 特殊 Token 不得参与普通 BPE merge。
- 文档边界不得被错误地跨文档合并。

预分词规则、是否保留空格边界及训练效率优化可以逐步增加，但其行为必须有测试覆盖并记录在配置中。

### 7.2 数据处理

#### DAT-001 输入与清洗

- 输入为一个或多个 UTF-8 纯文本文件。
- 数据必须具有明确、允许训练和再分发衍生成果的来源或许可。
- 清洗过程不得静默丢弃或改写大量内容；清洗规则必须可配置并记录。

#### DAT-002 数据划分

- 必须提供互斥的训练集与验证集。
- 应先按文档或连续区间划分，再创建上下文窗口，避免相邻样本跨越训练/验证边界。
- Tokenizer 默认只使用训练集建立词表或 merge 规则；如实验选择使用全量语料，必须明确记录。

#### DAT-003 Next-token 样本

对于长度为 `T + 1` 的 Token 序列，Dataset 必须产生：

```text
x = tokens[i : i + T]
y = tokens[i + 1 : i + T + 1]
```

其中 `x` 和 `y` 的形状均为 `[batch_size, context_length]`。

#### DAT-004 Batch 生成

- 支持固定长度的随机训练 batch。
- 支持确定性的验证 batch。
- 不得从不存在后继 Token 的位置开始取样。
- 必须支持固定随机种子。
- 可选支持按文档 packing，但不得让模型在未插入 EOS 的情况下跨文档连续预测。

### 7.3 Bigram 基线模型

#### MOD-001 Bigram Language Model

必须先实现 Bigram 模型，用于验证端到端链路：

```python
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, vocab_size)
```

Bigram 模型必须支持与 TinyGPT 一致的前向、loss 计算、训练、Checkpoint 和生成入口。

### 7.4 TinyGPT 模型

#### MOD-002 基础结构

第一版 TinyGPT 使用传统 GPT 风格结构：

```text
Token Embedding + Learned Position Embedding
  → N × Pre-Norm Transformer Block
  → Final LayerNorm
  → Language Model Head
  → logits [B, T, vocab_size]
```

每个 Transformer Block 包含：

```text
x = x + CausalMultiHeadAttention(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

#### MOD-003 Causal Multi-head Attention

第一版不得直接调用 `torch.nn.MultiheadAttention`、`torch.nn.Transformer` 或 `scaled_dot_product_attention` 代替核心逻辑。实现必须显式包含：

1. Q、K、V 线性投影。
2. 从 `[B, T, d_model]` 拆分为 `[B, n_heads, T, head_dim]`。
3. 计算并缩放 `Q @ Kᵀ`。
4. 在 Softmax 前应用 causal mask。
5. 使用注意力权重聚合 V。
6. 合并多头并完成输出投影。

必须满足 `d_model % n_heads == 0`，且序列长度不得超过 `context_length`。

#### MOD-004 MLP 与残差

- MLP 第一版使用 `Linear → GELU → Linear`。
- 默认 `d_ff = 4 × d_model`。
- Attention 和 MLP 均使用残差连接。
- Dropout 可配置；最小正确性测试允许设为 0。

#### MOD-005 输出层与权重共享

- Language Model Head 将隐藏状态映射到 `vocab_size`。
- 默认共享 Token Embedding 与 Language Model Head 的权重。
- 是否共享权重必须写入配置和 Checkpoint，参数统计必须反映实际选择。

### 7.5 训练与验证

#### TRN-001 Loss

模型使用 next-token cross-entropy loss：

```python
loss = F.cross_entropy(
    logits.reshape(-1, vocab_size),
    targets.reshape(-1),
)
```

#### TRN-002 优化器

- 第一版使用 AdamW。
- 学习率、weight decay、batch size 和最大步数必须可配置。
- 必须先提供固定学习率；warmup 和 cosine decay 可在基础训练稳定后增加。
- 支持可配置的 gradient clipping，并记录 gradient norm。

#### TRN-003 训练循环

训练循环必须：

- 正确执行清空梯度、前向、反向和参数更新。
- 按配置间隔输出训练指标。
- 按配置间隔在不计算梯度的模式下执行验证。
- 支持 CPU，并自动选择可用的 CUDA 或 MPS 设备。
- 设备选择和实际精度必须记录在日志中。
- 混合精度属于可选优化，不得作为正确运行的前提。

#### TRN-004 指标

至少记录：

- 训练 loss。
- 验证 loss。
- Perplexity；为避免溢出，必须对极端 loss 做合理处理。
- Learning rate。
- Gradient norm。
- Tokens per second。
- 已训练 Token 数。
- GPU 或 MPS 内存；当前后端无法提供时可标记为不可用。

#### TRN-005 Checkpoint

Checkpoint 至少包含：

- 模型参数。
- 优化器参数。
- 当前 step 和累计训练 Token 数。
- 完整模型与训练配置。
- Tokenizer 文件引用、版本或内容校验值。
- Python 与 PyTorch 随机数状态；使用对应设备时还应保存设备随机数状态。
- 当前最佳验证指标。

训练必须支持从 Checkpoint 恢复。恢复时如 Tokenizer、词表大小或模型结构不兼容，应给出清晰错误，而不是静默继续。

### 7.6 生成与采样

#### GEN-001 自回归生成

生成流程必须：

- 接受文本 prompt 并用 Checkpoint 对应的 Tokenizer 编码。
- 将上下文裁剪到模型的 `context_length`。
- 仅使用最后一个位置的 logits 预测下一 Token。
- 在 `eval()` 和禁用梯度的模式下运行。
- 遇到 EOS 或达到 `max_new_tokens` 时停止。
- 将完整 Token 序列或新增 Token 序列解码为文本。

#### GEN-002 采样策略

按以下顺序实现并测试：

1. Greedy decoding。
2. Temperature。
3. Top-k。
4. Top-p。

采样参数必须通过命令行配置，并检查非法值。指定随机种子后，随机采样结果应可复现。

### 7.7 模型统计

系统必须输出总参数量和可训练参数量，并按模块提供统计。默认 4M 配置为：

```yaml
vocab_size: 4096
context_length: 256
n_layers: 4
d_model: 256
n_heads: 4
d_ff: 1024
tie_embeddings: true
```

在使用带 bias 的 Linear、LayerNorm 和权重共享时，该配置约为 **4.27M 参数**；不共享输出权重时会额外增加约 **1.05M 参数**。最终数值以实际实现的逐参数统计为准。

## 8. 非功能需求

### 8.1 可读性

- 关键张量变换必须标注形状，例如 `[B, H, T, D]`。
- Attention、Mask 和 Dataset 偏移逻辑必须有必要注释。
- 避免为了减少代码行数而合并不相关职责。
- 对外接口使用类型标注和简洁 docstring。

### 8.2 可测试性

- 使用 `pytest` 编写自动化测试。
- 单元测试不得依赖长时间训练或外部网络。
- 慢速训练与性能测试必须和快速测试分离。
- 所有核心模块必须能在 CPU 上用极小配置测试。

### 8.3 可复现性

- 配置、代码版本、随机种子、数据来源和 Tokenizer 版本必须能够随实验一起保存。
- 训练日志不得只保留平滑后的指标。
- 相同 Checkpoint 与生成种子应得到相同的 Token 序列；后端算法无法完全确定时必须说明限制。

### 8.4 性能边界

- 正确性版本无需达到生产级吞吐量。
- 约 4M 模型应能在常见消费级 GPU 或 Apple Silicon 上训练。
- CPU 必须能完成测试、微型训练和生成，但不承诺完整训练时长。
- 数据量用 Token 数作为主要度量，文件 MB 仅用于辅助描述。

### 8.5 安全与数据合规

- 不得默认下载来源或许可不明的数据集。
- Checkpoint 和生成结果不得包含项目未声明保存的个人敏感信息。
- 外部数据下载脚本必须显示来源、许可和校验信息。

## 9. 测试与验收要求

### 9.1 必须通过的正确性测试

| 编号 | 测试 | 验收标准 |
| --- | --- | --- |
| TST-001 | 字符 Tokenizer 往返 | 词表内 UTF-8 文本完全一致 |
| TST-002 | Byte-BPE 往返 | 任意合法 UTF-8 测试文本完全一致且不使用 `<unk>` |
| TST-003 | Dataset 偏移 | 对任意样本满足 `y[:-1] == x[1:]` |
| TST-004 | Logits 形状 | 输出严格为 `[B, T, vocab_size]` |
| TST-005 | 因果不变性 | 修改位置 `t` 之后的 Token，不改变 `0..t` 的 logits |
| TST-006 | 初始 loss | 近似均匀初始化时接近 `ln(vocab_size)`；4096 词表约为 8.32 |
| TST-007 | 单 batch 过拟合 | 小模型可将固定 batch 的 loss 降至预设阈值 |
| TST-008 | Checkpoint 一致性 | 保存前后相同输入的 logits 在容差内一致 |
| TST-009 | 采样约束 | Greedy、temperature、top-k、top-p 均满足预期候选范围 |
| TST-010 | 参数统计 | 自动统计结果与逐模块手算结果一致 |

### 9.2 阶段验收不以主观文本质量为唯一依据

生成样例应保存用于观察模型行为，但“看起来像中文”或“读起来合理”不能替代 loss、验证集、因果性和序列化测试。

## 10. 里程碑

### M0：数据与字符 Tokenizer

交付物：

- 字符 Tokenizer 及其保存、加载逻辑。
- UTF-8 文本读取、训练/验证划分和 Dataset。
- Tokenizer 与 Dataset 单元测试。

验收出口：

- 字符编码可以稳定往返。
- 可以连续生成符合要求的 `x, y` batch。

### M1：Bigram 端到端链路

交付物：

- Bigram 模型。
- 训练、验证、Checkpoint 和基础 greedy 生成。
- 初始 loss、单 batch 过拟合和 Checkpoint 测试。

验收出口：

- 从原始文本到生成文本的完整链路可运行。
- Bigram 能在小语料上明显降低训练 loss。

### M2：字符级 TinyGPT

交付物：

- LayerNorm、Causal Self-Attention、MLP、Transformer Block 和 TinyGPT。
- Multi-head Attention 与 causal mask 测试。
- Temperature、top-k 和 top-p 采样。
- 参数量、训练速度和显存统计。

建议先用 0.5M～1M 参数配置完成调试，再运行约 4M 参数配置。

验收出口：

- 所有核心正确性测试通过。
- 训练 loss 与验证 loss 能够稳定记录。
- 模型能够根据 prompt 生成具有训练语料统计特征的文本。

### M3：Byte-level BPE

交付物：

- Byte-level BPE 训练、编码、解码、保存与加载。
- BPE 正确性和确定性测试。
- 与字符 Tokenizer 的词表大小、序列长度、训练速度和验证 loss 对比实验。

验收出口：

- 任意合法 UTF-8 测试文本均可正确往返。
- 可以替换字符 Tokenizer，而无需修改 Model 和 Trainer 接口。

### M4：架构与推理实验

在基础版本稳定后，按独立实验逐项增加：

1. RMSNorm。
2. RoPE。
3. SwiGLU。
4. GQA。
5. KV Cache。

每项实验必须记录参数量、验证 loss、吞吐量和内存变化。KV Cache 主要以生成延迟和吞吐量衡量，不以训练 loss 衡量。

## 11. 建议的仓库结构

```text
tinyllm/
├── configs/
│   ├── bigram.yaml
│   └── tiny-gpt.yaml
├── data/
│   └── README.md
├── src/
│   └── tinyllm/
│       ├── tokenizer/
│       │   ├── base.py
│       │   ├── char.py
│       │   └── byte_bpe.py
│       ├── model/
│       │   ├── bigram.py
│       │   ├── attention.py
│       │   ├── mlp.py
│       │   ├── block.py
│       │   └── gpt.py
│       ├── data.py
│       ├── train.py
│       ├── evaluate.py
│       └── generate.py
├── tests/
│   ├── test_tokenizer.py
│   ├── test_data.py
│   ├── test_attention.py
│   ├── test_model.py
│   └── test_checkpoint.py
├── checkpoints/
├── REQUIREMENTS.md
├── README.md
└── pyproject.toml
```

训练数据和 Checkpoint 默认不提交到 Git；仓库中应仅保留目录说明、小型测试 fixture 和可复现实验所需的元数据。

## 12. 数据与实验规模建议

| 阶段 | 建议数据量 | 目标 |
| --- | --- | --- |
| 冒烟测试 | 10 万～100 万 Token | 验证代码能够运行 |
| 模块调试 | 100 万～500 万 Token | 验证 loss、采样和 Checkpoint |
| 4M 模型实验 | 500 万～2000 万 Token 起步 | 观察验证 loss 和文本结构 |
| 扩展实验 | 2000 万～8000 万 Token | 研究数据规模与模型表现 |

实际规模应根据硬件和实验目的调整。训练日志必须记录看到的 Token 总量，从而避免仅用文件大小比较不同 Tokenizer 或语料。

## 13. 风险与应对

| 风险 | 表现 | 应对措施 |
| --- | --- | --- |
| 多模块同时出错 | loss 不下降且难以定位 | 先完成 Bigram，再替换为 Transformer |
| 因果掩码错误 | 模型偷看未来，loss 异常漂亮 | 添加因果不变性测试 |
| 数据泄漏 | train/validation 指标都异常乐观 | 先划分数据，再创建窗口 |
| BPE 规则不稳定 | 同一文本在不同运行得到不同 ID | 固定 pair 决胜规则并测试序列化 |
| 只看训练 loss | 将背诵误认为泛化 | 强制记录 validation loss |
| Checkpoint 不完整 | 无法可靠恢复实验 | 保存优化器、配置、Tokenizer 和随机状态 |
| 中文 byte 序列变长 | 训练变慢、上下文有效字符减少 | 对比字符与 Byte-BPE 的平均序列长度 |
| 生成文本重复 | greedy 或低温采样退化 | 比较 temperature、top-k 与 top-p |
| 范围持续膨胀 | 核心版本迟迟不能完成 | M0～M3 完成前不加入现代架构特性 |

## 14. 待确认事项

以下选择不会阻塞 M0 开发，但应在对应阶段开始前写入配置或数据说明：

1. 首个正式训练语料的领域、来源和许可证。
2. 主力训练设备及可接受的单次实验时长。
3. 4M 模型实验的目标训练 Token 数。
4. 实验日志使用纯文本、TensorBoard 或其他本地工具。
5. Byte-level BPE 的预分词与文档边界策略。

## 15. 完成定义

首个稳定版本的完成定义为：

```text
Tokenizer 是项目实现的
Dataset 与 Batch 是项目实现的
Attention 与 Transformer 是项目实现的
训练、验证与采样循环是项目实现的
Checkpoint 可以恢复完整实验状态
关键正确性结论有自动化测试支撑
用户可以用自己的合法文本从头训练并从 prompt 生成文本
```

模型即使只有约 4M 参数，只要以上链路完整、结果可验证、实验可复现，本项目的核心目标即已实现。
