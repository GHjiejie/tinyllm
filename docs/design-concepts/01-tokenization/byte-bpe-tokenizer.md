# Byte-level BPE Tokenizer

## 功能定位

Byte-level BPE 先把文本变成 UTF-8 字节，再反复合并高频相邻 Token。基础词表覆盖 256 个字节，因此任意合法 UTF-8 文本都能无 `<unk>` 往返；合并规则则让常见片段使用更少 Token 表示。

## 架构图

```mermaid
flowchart LR
    documents[独立文档] --> pretokenize[可选空白预分词]
    pretokenize --> utf8[编码为 UTF-8 bytes]
    utf8 --> pairStats[统计相邻 Token 对]
    pairStats --> choosePair[选择最高频并稳定破同分]
    choosePair --> merge[替换出现的 Token 对]
    merge --> enough{达到词表目标或低于频次阈值}
    enough -->|否| pairStats
    enough -->|是| mergeTable[有序 Merge 表]
    inputText[待编码文本] --> applyRanks[按 Merge rank 应用]
    mergeTable --> applyRanks
    applyRanks --> ids[Token IDs]
    ids --> bytes[递归展开为 bytes]
    bytes --> outputText[UTF-8 解码]
```

## 核心原理

BPE 从字节序列开始，每轮选择频次最高的相邻对 $(a,b)$，创建新 Token $c = a \Vert b$，并把序列中的该相邻对替换为 $c$。Merge 的先后顺序就是编码时的优先级。

TinyLLM 的确定性规则是：优先频次更高的 pair；频次相同则按两个 Token ID 的字典序选择。这样语料、配置相同就能得到完全相同的 merge 列表。

## 当前实现思路

1. 每份输入保留为独立文档；预分词模式为 `none` 或 `whitespace`。
2. 每个 chunk 独立编码为 UTF-8 字节序列，特殊 Token 不进入普通 merge 训练。
3. 基础 ID `0..255` 对应单字节；特殊 Token 紧随其后；新 merge ID 再向上增长。
4. 使用 `Counter`、pair 到序列的倒排集合和最大堆，只更新受本轮 merge 影响的序列，避免每轮全量扫描。
5. 保存 `(left_id, right_id, new_id)` 的有序 merge 列表和每个 ID 对应的 bytes。
6. 编码时按训练出的 rank 复现合并；解码时把普通 Token 展开为 bytes 后统一 UTF-8 解码。

## 文档与特殊 Token 边界

训练统计不会跨文档建立 pair，也不会让特殊 Token 参与普通 merge。数据层在多个文档拼接时另外插入 EOS；二者共同避免把“文档 A 结尾 + 文档 B 开头”学习成一个自然词片段。

## 设计不变量

- 256 个基础字节永远可用，合法 UTF-8 文本不需要 `<unk>`。
- Merge 列表的顺序是模型输入语义的一部分，保存加载后不能重排。
- 同分 pair 必须使用稳定规则选择。
- 编码不得跨预分词 chunk 或文档边界错误合并。
- 特殊 Token 字符串与普通字节序列使用不同处理路径。
- 目标词表过小、频次阈值非法或序列化结构不一致必须立即报错。

## 性能与取舍

Byte-BPE 通常能压缩重复片段，但效果取决于语料规模、语言和目标词表。小型中文语料不保证比字符级 Tokenizer 更短。设计评估应同时比较：实际词表大小、训练/验证 Token 数、吞吐量、loss 与往返正确性，而不是只看理论压缩率。

## 源码与验证

- 实现：`src/tinyllm/tokenizer/byte_bpe.py`
- 重点测试：多语言 UTF-8 往返、确定性、序列化、文档边界、特殊 Token 隔离、merge 顺序

