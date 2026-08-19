# TinyLLM v0.3 产品需求文档

> 在保持 v0.2 数值语义和教学可读性的前提下，降低生成推理与首次 Token Cache 构建的内存峰值。

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 产品版本 | TinyLLM v0.3 |
| 文档版本 | v1.0 |
| 文档状态 | 已确认，可进入开发 |
| 基线版本 | v0.2（提交 `d80cee6`） |
| 更新日期 | 2026-08-20 |

## 2. 背景

v0.2 已提供内容寻址 Token Cache、只读 NumPy mmap、Checkpoint v2 精确恢复和 TinyGPT KV Cache。它解决了重复编码、恢复身份和重复 Attention 计算，但仍有四类可观测的内存浪费：

1. KV Cache 每次 decode 都使用 `torch.cat` 生成更大的 K/V Tensor；旧缓存和新缓存会在复制期间同时存在，并产生分配器抖动。
2. 生成只消费最后一个位置的 logits，TinyGPT 却仍为整个 prefill 或参考上下文计算 `[B, T, vocab_size]` 输出。
3. 推理始终以 FP32 加载模型，无法显式选择 BF16/FP16 来压缩模型、激活和 KV Cache。
4. Token Cache 首次构建会同时持有完整文档字符串、完整 Python Token ID 列表和 NumPy 写入副本；mmap 只降低后续使用阶段的内存。

v0.3 聚焦消除这些峰值，不改变模型参数结构、训练数学或 v0.2 Checkpoint 格式。

## 3. 版本目标

### 3.1 核心目标

1. 为 TinyGPT 增加按完整上下文容量一次性分配、原地写入的静态 KV Cache。
2. 生成过程中复用同一组 K/V 存储；达到上下文上限并重建时也不得重新分配缓存存储。
3. TinyGPT 支持只返回最后 K 个位置的 logits，生成默认只保留最后一个位置。
4. Checkpoint 生成 CLI 支持显式 `float32`、`bfloat16` 和 `float16` 推理 dtype。
5. BF16 KV Cache 的字节数必须是相同形状 FP32 Cache 的一半。
6. Token Cache 首次构建按配置块大小读取、编码并直接增量写入临时二进制文件。
7. 字符 Tokenizer 和默认 whitespace Byte-BPE 的流式输出必须与 v0.2 整文档编码逐 Token 完全一致。
8. 保持普通训练 forward、v0.2 动态 KV API、v0.1/v0.2 Checkpoint 推理和 Checkpoint v2 精确恢复兼容。

### 3.2 成功标准

- 静态 KV Cache 每层 K/V 的 `data_ptr` 在 prefill、逐 Token decode 和窗口重建前后保持不变。
- 静态 Cache 的有效长度单调增加，超过上下文前给出明确错误，`reset()` 后可安全复用。
- 静态 Cache 与 v0.2 动态 Cache 的 prefill、decode logits 在 FP32 容差内一致。
- 缓存与非缓存 greedy 生成 Token 完全一致，跨上下文窗口重建后仍一致。
- 生成期间模型输出峰值从 `B × T × V` 降为 `B × 1 × V`。
- 显式 BF16 推理能够加载 FP32 Checkpoint，模型参数和静态 KV Cache 均为 BF16。
- BF16 与 FP32 logits 在声明容差内接近；不承诺跨 dtype Token 序列逐位一致。
- 大字符语料构建时，每次传给 Tokenizer 的普通文本块不超过配置块大小。
- 流式缓存的二进制 Token 序列、文档数、Token 数和 mmap batch 与 v0.2 参考路径一致。

## 4. 非目标

v0.3 不包含：

- INT8/INT4 权重量化或量化 KV Cache。
- Activation Checkpointing、梯度累积、8-bit Optimizer 或训练混合精度。
- FlashAttention、`scaled_dot_product_attention`、PagedAttention 或连续批处理服务。
- Checkpoint meta-device 初始化、权重 mmap 或不可信 Checkpoint 格式迁移。
- 跨 FP32/BF16/FP16 的逐位相等承诺。
- 对 Byte-BPE `pretokenization: none` 声称任意块边界可独立编码。该模式必须使用严格等价的单文档回退，并在 manifest 中公开构建模式。
- 改变模型权重名称、形状、位置编码或 v0.2 Cache 滑动窗口语义。

## 5. 用户流程

### 5.1 低内存生成

```text
加载 FP32 Checkpoint
  → 解析 --dtype
  → 模型转换为目标推理 dtype
  → 一次性分配 [layers, 2, B, H, context, head_dim] KV 存储
  → Prompt prefill 原地写入 Cache，仅返回最后一个 logits
  → 单 Token decode 原地追加
  → 上下文已满：reset Cache，用最终滑动窗口原地重建
```

参考命令：

```bash
python -m tinyllm.generate \
  --checkpoint checkpoints/tiny-gpt-smoke/latest.pt \
  --prompt "模型" \
  --max-new-tokens 100 \
  --device cpu \
  --dtype bfloat16
```

`--no-kv-cache` 仍使用参考生成路径，但 TinyGPT 同样只计算最后一个位置的 logits。`--dtype float32` 提供与 v0.2 一致的默认精度。

### 5.2 流式 Token Cache 构建

```text
源文件身份扫描
  → 按字符数规划 train/validation 文档或单文档切分
  → 每次读取 data.cache_chunk_chars 个字符
  → 增量 Tokenize
  → Token 小块直接写同目录临时 .bin
  → fsync/关闭并原子替换 train.bin / validation.bin
  → 最后原子提交 manifest
  → 只读 mmap 验证
```

默认配置：

```yaml
data:
  cache_enabled: true
  cache_dir: artifacts/token-cache
  cache_chunk_chars: 1048576
```

`cache_chunk_chars` 只影响构建内存和吞吐，不改变 Token 序列，因此不进入数据指纹。

## 6. 功能需求

### 6.1 静态 KV Cache

#### V03-KV-001 Cache 结构与分配

TinyGPT 必须提供显式静态 Cache 分配 API。每层包含：

```text
key/value storage shape = [B, n_heads, context_length, head_dim]
shared valid length     = [0, context_length]
```

- 存储 dtype 和 device 默认跟随模型参数。
- 静态 Cache 仅用于 `torch.inference_mode()`；启用梯度时必须明确拒绝，避免静默截断训练图。
- 分配时必须校验 batch size、dtype、device 和模型配置。
- Cache 必须公开 `capacity`、`length`、`nbytes` 和 `reset()`。
- `nbytes` 只统计 K/V Tensor 实际存储字节。
- 所有层共享一个逻辑有效长度，避免逐层更新造成不一致状态。

#### V03-KV-002 原地 prefill 与 decode

- Attention 接收静态层 Cache 和写入起点。
- 当前 K/V 必须通过原地 `copy_` 写入 `[past_length:total_length]`。
- Attention 仅对 `[:total_length]` 的有效 Cache 视图计算注意力。
- 写入前必须完成容量、shape、dtype 和 device 校验。
- 成功完成所有层后才提交新的共享有效长度。
- prefill 和每次 decode 后，每个 K/V Tensor 的 `data_ptr` 必须保持不变。
- 静态路径不得调用 `torch.cat` 扩展历史 K/V。

#### V03-KV-003 重置、重建与异常安全

- `reset()` 将有效长度设为 0，不重新分配也不要求清零存储。
- 达到 learned-position 上限后，生成器必须 reset 并用最后一个完整上下文窗口重新 prefill。
- 重建前后底层 K/V `data_ptr` 必须相同。
- 超容量请求在任何层写入前失败。
- v0.2 `(key, value)` 动态 PastKeyValues 输入和返回行为继续支持，供兼容和对照测试使用。

#### V03-KV-004 可观测性

`GenerationResult` 新增：

- `used_static_kv_cache`。
- `kv_cache_bytes`。
- `peak_model_output_elements`。
- `model_dtype`。

Bigram 返回 `used_static_kv_cache=false`、`kv_cache_bytes=0`。

### 6.2 最小 logits 输出

#### V03-LOGITS-001 TinyGPT API

TinyGPT forward 新增可选 `logits_to_keep`：

- `None`：返回全部位置，保持训练和 v0.2 API。
- 正整数 K：只把最后 K 个 hidden states 送入 `lm_head`。
- K 大于当前输入序列长度或非正数时必须拒绝。
- `logits_to_keep=1` 的结果必须与完整 logits 的最后位置在相同 dtype 下完全相同或处于机器精度容差内。

#### V03-LOGITS-002 生成集成

- TinyGPT 的 cached prefill、decode、rebuild 和无 Cache 参考路径全部请求 `logits_to_keep=1`。
- 生成器不得通过“先计算完整 logits 再切片”伪装优化。
- Bigram 保持原有 API，不需要实现该参数。
- `peak_model_output_elements` 必须反映模型实际返回 Tensor 的最大元素数。

### 6.3 推理 dtype

#### V03-DTYPE-001 解析与设备策略

生成 API 和 CLI 支持：

```text
float32 | bfloat16 | float16
```

- 默认 `float32`，保持 v0.2 行为。
- CPU 支持 `float32` 和 `bfloat16`；显式 CPU `float16` 必须拒绝，避免声明不可移植的路径。
- CUDA 支持 `float32`、`float16`，仅在设备报告支持时接受 `bfloat16`。
- MPS 支持 `float32`、`float16`；v0.3 不承诺 MPS BF16。
- 不支持的组合必须在模型构建前给出明确错误。

#### V03-DTYPE-002 模型、Cache 与采样

- FP32 Checkpoint 必须先严格加载，再整体转换到目标 device/dtype。
- Embedding、Linear、LayerNorm 参数和浮点 buffer 使用目标 dtype；布尔 causal mask 保持布尔类型。
- 静态 KV Cache dtype 必须等于模型参数 dtype。
- 采样前 logits 转为 FP32，以提高 softmax/过滤兼容性和稳定性。
- `GenerationResult.model_dtype` 使用稳定字符串记录实际 dtype。

#### V03-DTYPE-003 数值与内存证据

- CPU BF16 forward 必须能完成 prefill 和 decode。
- BF16 logits 与同权重 FP32 logits 使用适合低精度的容差比较。
- 相同 Cache 形状下 `bf16_cache.nbytes * 2 == fp32_cache.nbytes`。
- FP32 仍必须通过所有 v0.1/v0.2 精确一致性测试。

### 6.4 流式 Token Cache 构建

#### V03-STREAM-001 构建规划

- 构建前允许多遍扫描源文件以计算 SHA-256、字节数、非空文档和字符数。
- 显式 validation 文件保持独立文档语义。
- 多训练文档继续按文档数选择末尾 validation 文档。
- 单文档继续按 Unicode 字符位置切分，切分位置必须与 v0.2 完全一致。
- 空文件过滤和“无非空文档”错误语义保持不变。

#### V03-STREAM-002 增量编码

- CharTokenizer 按不超过 `cache_chunk_chars` 的文本块编码。
- whitespace Byte-BPE 在块间保留最后一个未闭合的 whitespace/non-whitespace lexical run，保证与整文档 `_chunks` 结果一致。
- EOS 每个逻辑文档只追加一次，行为与 v0.2 `encode_documents` 一致。
- 多文档且关闭 EOS 时继续拒绝打包。
- Byte-BPE `pretokenization: none` 使用单逻辑文档回退，不允许按任意块独立编码。

#### V03-STREAM-003 增量原子写入

- Writer 接收 Token ID 小块并立即以 manifest dtype 追加到同目录临时文件。
- 不得构造完整语料级 `list[int]` 或完整 NumPy Token 数组。
- Writer 统计 Token 数和字节数，关闭后原子替换目标 `.bin`。
- 任一编码或写入异常必须删除临时文件，manifest 不得提前提交。
- manifest 继续最后写入，并增加构建模式与配置块大小诊断信息。

#### V03-STREAM-004 身份与兼容性

- `cache_chunk_chars` 和构建模式不得进入数据指纹。
- 相同内容、Tokenizer 和语义配置从 v0.2 升级后仍命中原 Cache。
- v0.3 新 manifest 必须能被同版本严格校验并只读 mmap。
- cache 关闭时继续使用 v0.2 内存路径；该路径不在 v0.3 流式承诺范围内。

## 7. 兼容性需求

- 普通 `model(input_ids)` 继续返回完整 logits Tensor。
- `model(input_ids, use_cache=True)` 不传静态 Cache 时继续返回 v0.2 动态 PastKeyValues。
- v0.1/v0.2 TinyGPT state dict 必须 strict load，不新增持久化参数或 buffer。
- Checkpoint 格式保持 v2，精确恢复签名和训练默认 FP32 行为不变。
- v0.2 Token Cache 指纹和已提交 manifest 可继续读取。
- Bigram、训练、评估和所有 v0.1/v0.2 测试不得回归。

## 8. 测试与验收

| 编号 | 测试 | 验收标准 |
| --- | --- | --- |
| V03-TST-001 | 静态 Cache 分配 | shape、capacity、length、dtype、device、nbytes 正确 |
| V03-TST-002 | 原地 decode | 多步 decode 前后所有 K/V `data_ptr` 不变 |
| V03-TST-003 | 静态/动态一致性 | prefill 与逐 Token logits 在 FP32 容差内一致 |
| V03-TST-004 | 静态 Cache 重建 | 超窗输出与参考路径一致，reset/rebuild 不重新分配 |
| V03-TST-005 | Cache 校验 | batch、dtype、device、容量和非法状态得到明确错误 |
| V03-TST-006 | 最小 logits | `logits_to_keep=1` 等于完整输出最后位置，lm_head 仅接收一个位置 |
| V03-TST-007 | 生成输出峰值 | TinyGPT cached/uncached 的峰值模型输出均为 `B × 1 × V` |
| V03-TST-008 | BF16 推理 | CPU BF16 prefill/decode 成功，logits 与 FP32 在容差内 |
| V03-TST-009 | BF16 Cache 内存 | 相同配置下 BF16 K/V 字节数恰为 FP32 一半 |
| V03-TST-010 | dtype 拒绝 | CPU FP16 和不支持的设备/dtype 组合在加载模型前失败 |
| V03-TST-011 | Char 流式等价 | 大单文档含 Unicode 切分时，二进制 Token 与 v0.2 参考完全相同 |
| V03-TST-012 | Byte-BPE 流式等价 | lexical run 跨读取块时，whitespace BPE 输出仍完全一致 |
| V03-TST-013 | 流式块上限 | CharTokenizer 单次普通文本 encode 输入不超过配置块大小 |
| V03-TST-014 | BPE none 回退 | 输出完全一致，manifest 明确记录 document fallback |
| V03-TST-015 | 指纹兼容 | 改变 chunk size 不改变数据指纹，既有 v0.2 Cache 仍可命中 |
| V03-TST-016 | 向后兼容 | v0.1/v0.2 checkpoint、动态 KV、普通 forward、Bigram、精确恢复继续工作 |

## 9. 建议代码结构

```text
src/tinyllm/
├── data_cache.py           # 流式规划、编码、原子 Token writer
├── generate.py             # dtype 解析、静态 Cache 生命周期和内存统计
├── runtime.py              # device/dtype 组合校验
└── model/
    ├── attention.py        # 动态 Cache 兼容 + 静态层存储原地写入
    └── gpt.py              # StaticKVCache、分配 API、logits_to_keep
```

## 10. 里程碑

### V03-M1：静态 KV Cache

- 完成 Cache 类型、分配、原地 prefill/decode、reset/rebuild。
- 完成动态 API 兼容和 data pointer 稳定测试。

### V03-M2：最小 logits 与 dtype

- 完成 `logits_to_keep`、生成集成和输出峰值统计。
- 完成 CLI dtype、CPU BF16 和 Cache 字节数验证。

### V03-M3：流式 Token Cache

- 完成源文件规划、分块编码、增量原子写入和 manifest 诊断。
- 完成 Char、whitespace BPE、BPE none 回退及身份兼容测试。

### V03-M4：发布验收

- 更新 README、版本、验证记录和真实内存对照。
- 运行全部 v0.1/v0.2/v0.3 测试、覆盖率、构建和 CLI smoke。
- 审计 V03-TST-001 至 V03-TST-016 后提交 v0.3。

## 11. 完成定义

v0.3 完成必须同时满足：

```text
KV Cache 固定容量、原地更新、可复用且兼容 v0.2 动态 API
生成只物化需要的最后位置 logits
FP32 Checkpoint 可显式以 BF16/FP16 推理并报告真实 dtype/Cache 字节
首次 Token Cache 构建不再物化语料级 Token ID 列表
流式与参考 Token 序列完全一致，无法安全分块的模式明确回退
所有 16 个 v0.3 验收项均有自动化或真实命令证据
v0.1/v0.2 行为、Checkpoint、精确恢复和 Cache 身份无回归
```
