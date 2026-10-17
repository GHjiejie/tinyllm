# Short QA fixture

这是一份在本次开发中由开发助手直接编写的合成短问答，不是采集的真人对话。
未调用外部生成 API、抓取资料或以待微调模型的输出作为答案标签。
原始问答保存在 `scripts/prepare_short_qa.py`，
与仓库一起采用 MIT 许可（见根目录 `LICENSE`）。

## 数据与边界

- `train.jsonl`：问候、身份和限制、感谢道别、缺少实时天气信息时的回答、
  简单日常建议、近反义词、短指令、上下文内提取和极简单常识。
- `validation.jsonl`：固定划分的未见问法；允许与训练集复用意图和参考答案。
  这是窄域改写泛化检查，不能据此判断知识、通用推理或开放对话能力。
- `probes.jsonl`：组合算术、未见指令、关系提取、否定、排序、新反义词、
  私人未知信息和长篇写作要求；含参考答案，仅用于展示能力边界。
  不参与训练或选取检查点；也不应在看过输出后修改本轮数据来追逐分数。
- 不做随机切分。三个文件的问题与 ID 均不重复；相近问法是有意保留的。
  回答很短，不能用于训练多轮记忆或长回复。

每行格式为 `{"id":"...","messages":[{"role":"user","content":"..."},
{"role":"assistant","content":"..."}]}`。正文使用现有词表能表达的繁体中文；
没有自动繁简转换、未知字替换、截断或静默丢弃样本。

## 模板与上下文

训练和推理统一采用 `問：{question}\n答：{answer}`，不增加 BOS。
编码完整文本后追加 tokenizer 的真实 EOS ID（不是六个字符 `<eos>`）。
将序列移位一次得到输入与目标，只监督回答及其 EOS。
下表的输入长度为 `len(完整文本 token IDs + EOS) - 1`，均不超过 64。

| 文件 | 条数 | 最长输入 token | 最长回答 token（含 EOS） | 未知字数 |
| --- | ---: | ---: | ---: | ---: |
| `train.jsonl` | 160 | 34 | 21 | 0 |
| `validation.jsonl` | 32 | 37 | 21 | 0 |
| `probes.jsonl` | 8 | 32 | 16 | 0 |

## 复现与校验

从仓库根目录运行：

```sh
python scripts/prepare_short_qa.py
python scripts/prepare_short_qa.py --check
```

默认使用 `artifacts/live-runs/run-7b2cf310a73a/tokenizer.json`。
可用 `--tokenizer PATH --output PATH` 指定其他路径；必须为 v1 字符 tokenizer。
生成前严格检查所有模板/问答字符的词表覆盖、EOS、重复 ID/问题和序列长度。
`--check` 仅比较生成内容与现有文件，发现差异即失败。

本次校验 tokenizer SHA-256：`3e9cb8a9ef974591b2675006bd6e641b5fe7e3d3590ecf763c12e1859e3168b6`。
