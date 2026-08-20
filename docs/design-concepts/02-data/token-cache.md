# Token Cache

## 功能定位

Token Cache 把昂贵的语料读取和 Tokenizer 编码结果持久化为紧凑二进制文件，并通过内容指纹、校验和、原子提交和只读 mmap 保证缓存既快又可信。

## 架构图

```mermaid
flowchart LR
    corpus[语料内容] --> identity[构建数据身份]
    splitPolicy[切分与 EOS 策略] --> identity
    tokenizerState[Tokenizer 完整状态] --> identity
    identity --> fingerprint[SHA-256 指纹]
    fingerprint --> cachePath[指纹目录]
    cachePath --> validate{缓存是否完整有效}
    validate -->|是| mmap[只读 NumPy mmap]
    validate -->|否| lock[获取构建锁]
    lock --> encode[重新读取切分并编码]
    encode --> recheck[再次验证源身份]
    recheck --> tempBins[写临时二进制]
    tempBins --> atomicBins[原子替换 train 和 validation]
    atomicBins --> manifest[最后原子提交 manifest]
    manifest --> mmap
```

## 核心原理

缓存键不是文件路径，而是会影响 Token ID 输出的全部语义输入的规范化摘要：

- 训练和验证源文件的内容 SHA-256 与字节数；
- 数据管线、缓存格式和切分算法版本；
- 显式验证或尾部留出策略及比例；
- 编码、清洗、EOS 策略；
- Tokenizer 完整状态指纹和实际词表大小。

这样相同内容移动到不同路径仍可得到相同身份，而内容、Tokenizer 或处理规则变化会自然失效旧缓存。

## 缓存布局

```text
artifacts/token-cache/<data-fingerprint>/
├── .build.lock
├── train.bin
├── validation.bin
└── manifest.json
```

`manifest.json` 记录来源、身份负载、文档数、Token 数、dtype、文件名、字节数和每个二进制文件的 SHA-256。

## 当前实现思路

1. 根据词表规模选择能容纳所有 Token ID 的最小小端无符号 dtype：`uint16`、`uint32` 或 `uint64`。
2. 加载缓存时验证格式版本、指纹、Tokenizer、dtype、固定文件名、Token 数、文件长度、SHA-256 和 Token ID 范围。
3. 任一验证失败都不把缓存交给训练，而是在锁内尝试重建。
4. 同一指纹目录使用进程级文件锁，避免多个构建者同时提交。
5. 先写同目录临时文件、`fsync`，再 `os.replace`；manifest 最后提交，作为缓存完成标志。
6. 编码完成后重新计算数据身份，若源文件在构建中变化则中止，不允许用旧指纹提交新内容。
7. 最终以 `mode="r"` 的 NumPy memmap 打开，Batch 时只复制被采样的小窗口。

## 一致性状态图

```mermaid
stateDiagram-v2
    [*] --> Unknown
    Unknown --> Valid: manifest 和二进制全部通过验证
    Unknown --> Invalid: 缺失 损坏 身份不匹配
    Invalid --> Building: 获得构建锁
    Building --> Aborted: 构建期间源数据改变
    Building --> Valid: 二进制先提交且 manifest 最后提交
    Valid --> Mapped: 只读 mmap 打开
    Aborted --> [*]
    Mapped --> [*]
```

## 设计不变量

- manifest 不能早于它描述的二进制文件提交。
- 仅文件长度正确不足以证明有效，必须验证内容 SHA-256。
- 加载后仍必须检查最大 Token ID 小于 `vocab_size`。
- 强制重建也必须遵守原子提交和源快照稳定性。
- 构建锁只解决同一主机、同一指纹目录的并发，不应被误写成分布式锁。
- mmap 是存储优化，不改变 Batch 的 Token 语义和确定性。

## 失败与恢复策略

缓存是可再生制品，不是唯一真相。损坏时自动重建是合理策略；源语料或 Tokenizer 才是事实来源。相反，Checkpoint 包含不可轻易重算的训练状态，因此采用显式拒绝和受控恢复策略，两者不能混用。

## 源码与验证

- 实现：`src/tinyllm/data_cache.py`、`src/tinyllm/prepare_data.py`
- 重点测试：首次构建与命中、内容失效、等长损坏、并发构建、源变化中止、越界 ID、mmap Batch

