# 字符级 Tokenizer

## 功能定位

字符级 Tokenizer 把每个 Unicode code point 映射为一个 Token。它算法最小、行为直观，适合先验证从文本到训练和生成的完整链路。

## 架构图

```mermaid
flowchart LR
    corpus[训练语料] --> collect[收集 Unicode 字符集合]
    collect --> stableSort[按字符稳定排序]
    special[特殊 Token] --> vocabulary[词表]
    stableSort --> vocabulary
    text[输入文本] --> lookup[逐字符查表]
    vocabulary --> lookup
    lookup --> ids[Token IDs]
    ids --> reverseLookup[按 ID 反查]
    vocabulary --> reverseLookup
    reverseLookup --> decoded[解码文本]
```

## 核心原理

设语料字符集合为 $C$，特殊 Token 集合为 $S$，词表就是稳定排列后的 $S \cup C$。编码是映射 $f: C \rightarrow \mathbb{N}$，解码是它在有效 ID 范围内的逆映射。

字符级方案没有子词合并，序列长度大致等于 Python 字符串长度。它的优势是透明和易测；代价是词表外字符需要 `<unk>`，并且英语等文本通常比子词方案产生更长序列。

## 当前实现思路

1. 特殊 Token 默认包含 `<bos>`、`<eos>`、`<unk>`，并固定在词表前部。
2. 扫描全部训练文档，使用集合去重，再通过 `sorted` 得到稳定字符顺序。
3. 编码时逐字符查 `_token_to_id`；未知字符映射到 `<unk>`，若未配置 `<unk>` 则报错。
4. `add_bos` 和 `add_eos` 只在调用方显式要求时增加边界。
5. 解码默认跳过特殊 Token，可选 `strict`、`replace`、`ignore` 错误策略接口。
6. JSON 保存完整 Token 序列，因此加载后 ID 分配与训练时完全一致。

## 设计不变量

- 同一字符集合不受语料出现顺序影响。
- 特殊 Token 字符串不能是单字符，避免与普通字符发生歧义。
- 词表内文本必须严格往返。
- 任意负 ID 或大于等于 `vocab_size` 的 ID 都必须被拒绝。
- 特殊 Token 在序列化后仍必须位于预期前缀位置。

## 复杂度

| 操作 | 时间复杂度 | 主要空间 |
| --- | --- | --- |
| 训练 | `O(N + U log U)` | `O(U)` |
| 编码 | `O(L)` | `O(L)` 输出 |
| 解码 | `O(L)` | `O(L)` 输出 |

其中 `N` 是语料字符数，`U` 是唯一字符数，`L` 是输入或 Token 序列长度。

## 适用与限制

适合小语料、教学、单元测试和快速 smoke run。不适合直接假设为跨域生产 Tokenizer：训练集外的新字符会变成 `<unk>`，而较长的 Token 序列也会增加 Attention 的平方计算量。

## 源码与验证

- 实现：`src/tinyllm/tokenizer/char.py`
- 重点测试：字符往返与确定性、保存加载、不同 Tokenizer 的端到端替换

