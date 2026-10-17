# Short QA v2: contrastive short answers

本数据由开发助手编写的合成规则可复现生成，源规则位于
`scripts/prepare_short_qa_v2.py`，遵循仓库 MIT 许可。
没有下载外部数据，没有调用生成 API，也不以待训练模型的输出作为答案标签。
沿用现有混合简繁字符词表、64 token 上下文和单轮问答模板。
源规则直接选用词表内字形；未做运行时繁简转换。

这轮重点是让回答依赖问题：早晚问候、渴与累、升起与落下、近义与反义、
加与减、先与后、肯定与否定均有对照；姓名、物品、动作和位置可交换。
标准回答以一到十二字为主，只回答问题需要的内容，避免长客套话。
原始 `data/short-qa` 数据保持原样。旧版 32 条验证和 8 条 probes 已用于诊断，
不能再宣称它们是新盲测。本生成器不会读取独立测试文件或任何模型输出。

## 划分和边界

- `train.jsonl`：固定规则的训练集。近似问法和相同答案有意保留，使相同意图绑定一致答案。
- `validation.jsonl`：每类固定抽取 25 条，供调参、选 checkpoint；不属于最终盲测。
  对话、常识、词义和复制使用单独问法；上下文提取、先后和否定按实体/动作组合保留，
  训练与开发验证没有相同的标准化问题。算术以未训练问法检验已覆盖的运算。
- 这是小模型的窄域短答课程，不是通用对话或开放推理数据。
  开发验证可与训练复用答案和事实，因而只说明改写或组合的泛化。
- 算术覆盖零至十范围内的加减，组合题每步不超出该范围；不涉及负数。
  复制指令严格保持原文且不添标点；其他短答案通常以句号结束。

类别由 ID 的第二段标记（如 `train-arithmetic-0000`），JSONL 仍严格只有
`id` 与 `messages`；类别统计如下。

| 类别 | 训练 | 开发验证 |
| --- | ---: | ---: |
| arithmetic | 488 | 25 |
| conversation | 250 | 25 |
| copy | 465 | 25 |
| extract | 486 | 25 |
| facts | 200 | 25 |
| logic | 312 | 25 |
| negation | 288 | 25 |
| words | 400 | 25 |

## 模板与检查

训练和推理统一使用 `問：{question}\n答：{answer}`，追加真实 EOS token。
调用 `tinyllm.sft_data.encode_conversations` 严格检查：未知字直接报错，
不转换繁简、不替换或丢弃字符、不截断序列；只监督答案及其 EOS。
跨划分使用 `validate_disjoint_splits` 校验，所有问题再次做 NFKC 去重。

| 文件 | 条数 | 最长移位输入 token | 最长回答 token（含 EOS） | UNK |
| --- | ---: | ---: | ---: | ---: |
| `train.jsonl` | 2889 | 28 | 12 | 0 |
| `validation.jsonl` | 200 | 31 | 11 | 0 |

```sh
python scripts/prepare_short_qa_v2.py
python scripts/prepare_short_qa_v2.py --check
```

可通过 `--tokenizer PATH --output PATH` 选择路径；默认词表为
`artifacts/live-runs/run-7b2cf310a73a/tokenizer.json`。
`--reserved-file PATH` 可重复传入：生成前只按用户问题的 NFKC、casefold 和空白压缩
结果排除精确重合记录，并打印 train/validation 各移除多少条。无默认测试路径，
生成器开发阶段未读取独立测试。若使用此选项，复现和 `--check` 时也传入相同文件。
`--check` 对生成结果逐字比较，任何变化均失败。固定 seed 为 20261018。
词表 SHA-256：`3e9cb8a9ef974591b2675006bd6e641b5fe7e3d3590ecf763c12e1859e3168b6`。
