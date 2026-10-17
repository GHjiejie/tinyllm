# 最小单轮短问答微调实验

2026-10-18，复用《红楼梦》模型完成一次真实全参数 SFT。模型开始输出简短回答并产生 EOS，但问题相关性、指令理解与回答正确性仍不稳定。没有在看到结果后修改数据或追加训练来追逐本轮验证和探测分数。

## 实现与数据

新增 `tinyllm.sft train` 和 `tinyllm.sft_evaluate compare/chat`。原模型权重、词表 ID、4 层 256 维结构、3,281,728 参数和 64 字符上下文均保持原配置。

单轮 JSONL 保存一条完整 `user → assistant` 会话。模板为 `問：{问题}\n答：{回答}`；回答后直接追加真实 EOS ID，不把字面 `<eos>` 当普通文字编码。移位后的 label 只保留助手回答及 EOS，问题、角色前缀及右侧 padding 都是 `-100`。既有因果注意力使真实 token 看不到其右侧 padding；本流程没有 packing，也不需要改变模型 Attention。

[合成数据说明](../../data/short-qa/README.md)和[可复现生成脚本](../../scripts/prepare_short_qa.py)保存全部来源与边界。问答由本次开发的助手直接编写，不是收集的真人对话，也没有把基础模型的输出当答案。

| 数据 | 样本 | 最长移位后输入 | 监督 token 总数 | 输入 UNK |
| --- | ---: | ---: | ---: | ---: |
| 训练 | 160 | 34 | 1,384 | 0 |
| 验证 | 32 | 37 | 307 | 0 |
| 边界探测 | 8 | 32 | 53 | 0 |

验证集是相同或相近意图的未见问法，可以共享参考答案。其 loss 同时用于选择最佳检查点，因此它不是独立测试集。八条探测包含新指令、新词汇、新组合、私人未知信息与长篇要求，不参与梯度更新或检查点选择。

未知字符、超长完整问答、非法角色顺序、模板边界混淆和跨训练/验证的重复问题均报错，不做静默清洗或截断。当前词表来自繁体小说，不能任意输入现代简体字；数据使用已有词表覆盖的文字。

## 本次训练

- 基础模型：`artifacts/live-runs/run-7b2cf310a73a/checkpoints/latest.pt`，原预训练第 3,000 步。
- 基础模型 SHA-256：`5af31deb32fa61f86b96dae4bd47e735308be8ee2a5dd4bfc65dccacdb83899f`，训练前后相同。
- 新任务目录：`artifacts/sft-short-qa/first-run/`，原文件未覆盖。
- 全参数 AdamW；batch=8；800 步；seed=1337；MPS/FP32。
- 学习率 `1e-4 → 1e-5`，20 步预热，cosine 衰减，weight decay=0.01，梯度裁剪=1.0。
- 新优化器、计数与随机状态，不继承原优化器或把基础模型的训练步数当作 SFT 步数。
- 6,400 条样本呈现，相当于完整遍历 160 条训练集 **40 次**；不是单个 epoch。
- 累计输入 137,920 tokens，监督 55,360 个回答/EOS tokens；本机训练循环约 27.6 秒。
- 每 100 步完整验证；本轮最佳与最终检查点都是第 800 步。

`run.json`、`metrics.jsonl`、`summary.json`、固定数据快照、词表与 `checkpoints/{best,latest}.pt` 留在该本机目录。Checkpoint 保留 base、Tokenizer、数据和模板指纹。本最小版本不提供 SFT resume、LoRA、多轮记忆或新词表/位置表迁移。

## 实际效果

完整逐题结果及特殊词元、停止原因、生成预算都保存在[对比表](short-qa-sft-results.md)和[原始 JSON](short-qa-sft-results.json)，不只展示成功样例。两模型使用相同提示、greedy 解码及最多 32 个新 token；生成预算进一步受剩余上下文限制，本轮 40 题均无问题截断或预算缩减。

| 指标 | 基础模型 | 微调后 |
| --- | ---: | ---: |
| 完整训练集助手 loss | 7.5630 | 0.7273 |
| 32 条验证集助手 loss（含 EOS） | 7.3247 | 1.3999 |
| 验证集与单条参考答案逐字匹配 | 0/32 | 4/32 |
| 验证集 EOS 正常结束 | 0/32 | 32/32 |
| 边界探测逐字匹配 | 0/8 | 0/8 |
| 边界探测 EOS 正常结束 | 0/8 | 8/8 |

逐字匹配不是正确率：例如“日出时太阳的方向”回答“東。”而参考是“東邊。”，文字不同但语义合理。损失下降也不等同于自由生成时答对问题；teacher forcing 给定此前的正确回答 token，生成时则使用自己此前的输出。

以下回答是模型真实输出，未纠字或润色；表格省略末尾真实 EOS，完整报告保留。

| 未参与梯度训练的问题 | 微调后回答 | 观察 |
| --- | --- | --- |
| 你好啊。 | 你好，好的，你想什麼？ | 出现问候形式，措辞仍不自然 |
| 你可以替我查今天的新消息嗎？ | 我不能查看即時消息。 | 与本轮参考答案相符 |
| 小明正在讀書。讀書的是誰？ | 小明。 | 简单提取成功 |
| 現在覺得口渴了。 | 好的，先把手洗洗洗。 | 答非所问并重复 |
| 和大意思相反的字是什麼？ | 冷。 | 词义判断错误 |
| 三加四再減二是多少？ | 二。 | 未见组合算术失败 |
| 請寫一篇一千字的故事。 | 春天。 | 不理解长篇要求 |

本轮证据支持“短回答格式与终止行为已适配”，还不支持“具备可靠的基本问答或通用对话能力”。小说基座、少量样本和短上下文共同限制了内容质量。后续应先提升基础语言能力与数据覆盖，再用新的独立测试问题验证；不要继续在这八条已看过的探测题上调参并称其为盲测。

## 复现与使用

从仓库根目录运行：

```bash
.venv/bin/python scripts/prepare_short_qa.py --check
.venv/bin/python -m tinyllm.sft train \
  --base-checkpoint artifacts/live-runs/run-7b2cf310a73a/checkpoints/latest.pt \
  --train-file data/short-qa/train.jsonl \
  --validation-file data/short-qa/validation.jsonl \
  --output-dir artifacts/sft-short-qa/another-run \
  --max-steps 800 --eval-interval 100
.venv/bin/python -m tinyllm.sft_evaluate compare \
  --base-checkpoint artifacts/live-runs/run-7b2cf310a73a/checkpoints/latest.pt \
  --checkpoint artifacts/sft-short-qa/another-run/checkpoints/best.pt \
  --validation-file data/short-qa/validation.jsonl \
  --probes-file data/short-qa/probes.jsonl \
  --output artifacts/sft-short-qa/another-run/comparison.json \
  --markdown artifacts/sft-short-qa/another-run/comparison.md
.venv/bin/python -m tinyllm.sft_evaluate chat \
  --checkpoint artifacts/sft-short-qa/first-run/checkpoints/best.pt \
  --prompt '小明正在讀書。讀書的是誰？'
```

输出目录必须新建或为空，避免覆盖已有训练。重新准备基础模型会产生不同 run ID；请相应替换 checkpoint 与 `prepare_short_qa.py --tokenizer` 的路径。这里只承诺数据与设置可复核，不承诺 MPS 跨环境逐位重现。
