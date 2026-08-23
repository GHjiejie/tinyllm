# TinyLLM v0.5 产品需求文档

> 将数据管线从“小型文本一次性装入内存”扩展为文档感知、可流式构建、可分片校验和可恢复采样的数据系统，同时保持数据身份、训练/验证隔离和教学可观察性。

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 产品版本 | TinyLLM v0.5 |
| 建议 Python 包版本 | 0.5.0 |
| 文档版本 | v1.0-draft |
| 文档状态 | 待评审，尚未实现 |
| 基线版本 | v0.4；可从 v0.3 先行评审数据设计 |
| 主线 | 可扩展数据管线 |
| 更新日期 | 2026-08-24 |

## 2. 背景与问题

当前缓存构建会在首次处理时暂存文档和 Token ID，适合随仓库提供的微型语料，但无法良好覆盖大量文件、JSONL/Parquet 文档、局部损坏重建和文档 packing。现有 sample 训练集约 1,244 Token、验证集约 140 Token，数据规模也是模型质量的主要限制。

v0.5 不直接承诺模型质量提升，而是建立可证明的数据基础：相同源数据和配置产生相同分片、相同样本顺序和可恢复的训练位置；不同文档不会在无 EOS 或 mask 的情况下被错误拼接。

## 3. 版本目标

### 3.1 核心目标

1. 支持纯文本、JSONL 和可选 Parquet 文档源。
2. 流式读取、清洗、切分和 Tokenization，峰值内存不随语料总 Token 数线性增长。
3. 将 Token Cache 拆分为有界 shard，并支持分片校验和局部重建。
4. 实现文档感知 packing、padding mask 和 loss mask。
5. 支持独立的 train/validation manifest，禁止数据泄漏。
6. 持久化 sampler 的 epoch、shard、document/window offset 和 RNG 状态。
7. 提供数据检查、统计和缓存迁移 CLI。

### 3.2 成功标准

- 能处理明显大于可用内存的语料，构建过程内存峰值受配置的缓冲区和 shard 大小约束。
- 同一规范化输入和配置在不同绝对路径下产生相同数据身份。
- 修改一个源文件只使相关分片或其后依赖失效，不要求删除全部缓存。
- packing 不跨越未声明边界；被 mask 的位置对 loss 和梯度无贡献。
- 恢复后下一批样本身份与中断前预期一致。
- v0.2 单文件缓存可继续读取，或通过显式迁移命令转换；不得静默误解格式。

## 4. 非目标

- 不实现分布式 sampler、多节点对象存储和远程流式训练。
- 不提供网页数据抓取、版权判断或自动隐私脱敏。
- 不支持任意用户 Python 清洗函数进入可复现管线。
- 不实现动态 curriculum、在线数据混合或无限数据流。
- 不修改 Tokenizer 算法；Byte-BPE 训练可复用新文档迭代接口。
- 不引入 SFT 对话语义；通用 loss mask 是 v0.7 的前置能力。

## 5. 数据不变量

1. **文档身份稳定**：文档 ID 来自规范化源身份和记录位置，不来自进程内对象地址。
2. **先切分后窗口化**：train/validation 分配在 Token 窗口生成前完成。
3. **边界显式**：跨文档连续预测必须由 EOS 或 loss mask 明确定义。
4. **manifest 最后提交**：只有所有 shard 校验完成后才发布可见 manifest。
5. **样本可追溯**：任意训练 window 能追溯到 split、shard 和文档范围，但默认日志不泄露正文。
6. **有效 Token 统一**：吞吐、loss 加权和 Token budget 使用 loss mask 后真实 Token 数。

## 6. 用户流程

### 6.1 声明文档源

```yaml
data:
  sources:
    - type: text
      paths: [data/corpus/*.txt]
    - type: jsonl
      paths: [data/articles/*.jsonl]
      text_field: text
      id_field: id
  split:
    strategy: hash_document
    validation_fraction: 0.01
    seed: 1337
  cache:
    enabled: true
    dir: artifacts/token-cache-v2
    shard_max_tokens: 1000000
```

### 6.2 检查与准备

```bash
uv run python -m tinyllm.data inspect --config configs/pretrain-large.yaml
uv run python -m tinyllm.data prepare --config configs/pretrain-large.yaml
uv run python -m tinyllm.data verify --cache artifacts/token-cache-v2/<fingerprint>
```

### 6.3 训练

训练命令不变；训练器消费 manifest 暴露的 split 和 batch API，不直接解析 JSONL/Parquet。

## 7. 数据源需求

### V05-SRC-001 统一文档接口

内部 `DocumentSource` 逐条产生：

```text
Document(document_id, text, source_ref, metadata)
```

`source_ref` 用于本地可追溯性；默认指标和公开 manifest 只保存不可逆或相对化标识，避免暴露绝对路径和正文。

### V05-SRC-002 Text

支持一个文件一个文档和按明确 delimiter 切分。编码错误策略必须配置为 `strict` 或明确替换，不允许默认静默跳过非法字节。

### V05-SRC-003 JSONL

- 配置必填 `text_field`，可选 `id_field`。
- 缺字段、非字符串、重复 ID、非法 JSON 的处理策略为 `error | skip`，默认 `error`。
- `skip` 时记录数量、原因类别和记录位置，不记录整行正文。

### V05-SRC-004 Parquet

Parquet 作为可选依赖；支持投影读取 text/id 列和 row group 流式迭代。未安装依赖时，只在使用 Parquet 配置时给出安装提示，不影响基础安装。

### V05-SRC-005 稳定枚举

glob、目录和多源输入在读取前按规范化相对标识稳定排序。数据身份包含源类型、格式版本、文件内容摘要、字段映射和顺序。

## 8. 清洗、切分与身份

### V05-DAT-001 版本化清洗

清洗只允许内置、可序列化步骤，例如换行规范化、Unicode normalization 和空文档策略。步骤顺序进入数据指纹；报告清洗前后文档数、字符数和丢弃原因。

### V05-DAT-002 文档切分

支持：

- `explicit`：训练集和验证集分别声明源。
- `hash_document`：对稳定 document ID 和 seed 哈希分桶。
- `contiguous`：兼容已有连续区间切分。

同一 document ID 不得出现在多个 split。显式 split 中的重复内容可由检查器报告，是否阻止由配置决定。

### V05-DAT-003 指纹层级

身份至少分为 source fingerprint、split fingerprint、tokenizer fingerprint、encoding fingerprint 和 cache fingerprint。manifest 保存组成证据，使工具能解释“为何缓存失效”，而不仅返回新哈希。

### V05-DAT-004 快照稳定性

构建前后验证所有本地源的大小、mtime 辅助信息和内容摘要。构建过程中源发生变化时，当前发布失败，临时 shard 不得进入正式 manifest。

## 9. 流式 Tokenization 与分片缓存

### V05-CACHE-001 Cache v2 布局

建议布局：

```text
<cache_dir>/<fingerprint>/
├── manifest.json
├── train/
│   ├── shard-000000.tokens
│   ├── shard-000000.index
│   └── ...
└── validation/
    └── ...
```

`.tokens` 使用紧凑 little-endian dtype；`.index` 保存文档和 Token 边界，不包含正文。manifest schema 必须版本化。

### V05-CACHE-002 有界构建

编码器逐文档处理，缓冲 Token 达到 `shard_max_tokens` 后写入临时 shard。单个超大文档允许分段编码，但必须保持 Tokenizer 语义和文档边界索引。验收记录峰值 RSS 与最大缓冲配置。

### V05-CACHE-003 原子提交与锁

- shard 使用同目录临时文件、fsync/close 后原子 rename。
- shard checksum 与范围校验成功后才写 manifest 条目。
- manifest 最后原子替换。
- 同一 cache fingerprint 的 builder 互斥；只读 consumer 不得看到半成品。

### V05-CACHE-004 局部验证和重建

`verify` 对 manifest、大小、checksum、dtype、Token 范围和 index 单调性检查。损坏一个 shard 时只重建可从源证据确定的 shard；无法安全映射时必须完整重建并解释原因。

### V05-CACHE-005 兼容与迁移

v0.2 cache reader 保持只读兼容。`tinyllm.data migrate` 可将旧缓存转换为 Cache v2；迁移后 Token 序列和 train/validation 边界逐项相同，并保留原 fingerprint 作为 provenance，而不是冒充同一格式。

## 10. Packing、Padding 与 Loss Mask

### V05-PACK-001 Batch 模式

支持：

- `window`：兼容连续 Token window。
- `packed`：将多个短文档填入固定上下文。
- `padded`：单文档变长样本补齐到 batch 最大长度或 context length。

模式进入训练身份。

### V05-PACK-002 文档边界

packed 模式必须在相邻文档间插入 EOS，或将新文档首 Token 对前文预测的 loss 置零。Attention 是否允许跨文档可见必须显式配置；v0.5 默认允许上下文可见但禁止错误的跨边界 target，隔离 Attention 留作可选能力并需独立测试。

### V05-PACK-003 Mask 契约

batch 统一返回 `input_ids`、`target_ids`、`loss_mask`，可选 `attention_mask` 和样本身份。`loss_mask` 与 target shape 相同；loss 为有效位置交叉熵之和除以有效位置数。全零 mask 的 batch 必须拒绝。

### V05-PACK-004 确定性

相同 manifest、seed、epoch 和 sampler state 产生相同 document 顺序、packing 决策和 window。不得依赖 Python hash 随机化或文件系统返回顺序。

## 11. Sampler 与恢复

### V05-SAM-001 状态模型

sampler state 至少包含 schema version、split fingerprint、epoch、permutation/RNG state、shard cursor、document cursor、Token/window offset 和 packing buffer state。

### V05-SAM-002 恢复验证

恢复前先验证数据/Tokenizer/cache fingerprint，再加载 sampler state。cursor 超界、shard 缺失、packing buffer 与配置不匹配时必须失败，不得从近似位置继续并声明 exact。

### V05-SAM-003 Epoch 语义

有限数据集定义 epoch 为每个 eligible training Token 或 document 按策略被访问一次。随机 window 模式如无法自然定义 epoch，必须使用 update/Token budget 并明确标记 `epoch=null`。

### V05-SAM-004 多 worker

v0.5 可以支持本机预取 worker，但样本顺序必须由主 sampler 决定。worker 完成顺序不得改变训练顺序；worker 数变化是否影响 exact resume 必须有测试和身份声明。

## 12. 数据质量与可观测性

### V05-OBS-001 Inspect 报告

报告包含文档数、空/跳过数、字符和 UTF-8 byte 数、Token 数、长度分位数、split 比例、重复 ID、可选内容重复摘要、UNK 比例、packing 利用率和缓存预计大小。

### V05-OBS-002 隐私边界

默认报告不输出文档正文；样本预览必须由显式 CLI 选项开启，限制数量和字符数，并标注可能包含敏感数据。日志不得包含访问凭据或远程签名 URL。

### V05-OBS-003 训练指标

训练记录 read/cache wait、decode/packing 时间、有效 Token/s、padding 比例、packing 利用率、shard cache hit 和 sampler cursor 摘要。

## 13. CLI 与配置需求

- `tinyllm-prepare-data` 保持兼容并路由到新实现。
- 新增 `tinyllm-data inspect|prepare|verify|migrate|stats`。
- 所有会改写缓存的命令支持 `--dry-run`；`verify` 默认只读。
- config schema 对旧 `train_files` 自动规范化为 text source，同时拒绝新旧字段产生歧义。
- CLI JSON 输出版本化，错误使用非零退出码并包含稳定 error code。

## 14. 测试与验收

| ID | 验收项 |
| --- | --- |
| V05-TST-001 | Text/JSONL 文档枚举稳定且字段错误策略正确 |
| V05-TST-002 | 可选 Parquet row group 流式读取与缺依赖提示 |
| V05-TST-003 | hash split 稳定且 train/validation 无 document ID 交集 |
| V05-TST-004 | 路径变化不改变内容身份，内容/字段/顺序变化会改变身份 |
| V05-TST-005 | 构建中源变化使发布失败 |
| V05-TST-006 | 流式构建峰值内存受 shard/buffer 上限约束 |
| V05-TST-007 | Cache v2 manifest-last 原子提交 |
| V05-TST-008 | Token/index shard checksum、范围和边界校验 |
| V05-TST-009 | 单 shard 损坏局部重建或明确升级为全量重建 |
| V05-TST-010 | 并发 builder 只发布一份一致缓存 |
| V05-TST-011 | 旧缓存只读兼容和迁移 Token 等价 |
| V05-TST-012 | window 模式与 v0.3 batch 结果兼容 |
| V05-TST-013 | packed 模式 EOS/target 边界正确 |
| V05-TST-014 | padded 模式 padding 不贡献 loss/梯度 |
| V05-TST-015 | loss mask 加权公式与独立参考一致 |
| V05-TST-016 | 相同 sampler state 的下一批样本身份完全一致 |
| V05-TST-017 | 损坏或越界 cursor 在加载前被拒绝 |
| V05-TST-018 | 多 worker 不改变承诺范围内的样本顺序 |
| V05-TST-019 | inspect 统计正确且默认不泄露正文 |
| V05-TST-020 | 大于测试内存预算的合成语料端到端训练 smoke |
| V05-TST-021 | classic/modern 与 v0.4 precision/累积路径均可消费新 batch |
| V05-TST-022 | 完整旧测试、lint、coverage、构建和 CLI 门禁通过 |

## 15. 建议代码结构

```text
src/tinyllm/data/
├── document.py          # Document 与 Source 抽象
├── sources.py           # text/jsonl/parquet
├── cleaning.py          # 版本化清洗步骤
├── split.py             # explicit/hash/contiguous
├── identity.py          # 分层 fingerprint
├── cache_v2.py          # shard 与 manifest
├── packing.py           # window/packed/padded
├── sampler.py           # 可恢复 sampler
└── cli.py               # inspect/prepare/verify/migrate/stats
```

旧的 `tinyllm.data` 公开导入需要提供兼容 re-export 或明确迁移期，避免模块改为 package 时破坏调用方。

## 16. 里程碑

### V05-M1：契约与身份

- 冻结 Document、Source、split 和分层 fingerprint schema。
- 用旧 text 数据证明规范化兼容。

### V05-M2：流式 Cache v2

- 实现 shard、index、manifest、锁、校验和迁移。
- 完成内存上限与损坏恢复测试。

### V05-M3：Packing 与 Mask

- 实现统一 batch contract 和三种 batch 模式。
- 训练/评估 loss 全面切换为有效 Token 语义。

### V05-M4：Sampler 与恢复

- 持久化 cursor、RNG 和 packing buffer。
- 完成中断恢复下一批样本等价证明。

### V05-M5：实测与发布

- 使用至少一个多文件或 JSONL 合法语料生成统计和 smoke 证据。
- 更新架构、数据责任说明、验证记录和包。

## 17. 风险与应对

| 风险 | 应对 |
| --- | --- |
| 分片边界改变训练样本 | sampler 基于逻辑 Token/document identity，不依赖偶然文件切点 |
| packing 引入跨文档泄漏 | EOS、loss mask、可选 attention mask 分别测试 |
| 局部重建映射不安全 | 无法证明时全量重建，禁止猜测 |
| JSONL 坏记录被静默丢弃 | 默认 error；skip 必须计数和分类 |
| 大语料 fingerprint 成本高 | 缓存分层摘要，但发布前仍验证内容证据 |
| 目录重构破坏 API | 兼容 re-export 和真实旧调用测试 |
| 数据质量报告泄露正文 | 默认仅聚合统计，预览显式 opt-in |

## 18. 完成定义

```text
text/jsonl/可选 parquet 使用统一稳定文档接口
构建内存有界，Cache v2 可分片校验、并发构建和安全发布
split 在窗口化前完成且有无泄漏证据
window/packed/padded 均遵守文档边界和统一 loss mask 契约
sampler cursor、RNG 和 packing state 可验证恢复
旧配置与缓存有明确兼容或迁移路径
数据 inspect/prepare/verify 输出可审查且默认不泄露正文
所有 V05-TST 验收项有自动化或大语料 smoke 证据
```
