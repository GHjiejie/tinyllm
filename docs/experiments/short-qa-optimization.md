# 短问答优化与独立新题测试

本轮针对上一版的答非所问、词义和简单常识错误，保留同一个 3,281,728 参数模型、原词表与 64 字符上下文，通过合成短问答课程、每条回答均权和开发验证迭代改进。最终比较对象是上一版 SFT 与仅根据开发验证选出的优化模型。

**最终冻结新题的参考答案命中由 2/120 提升到 24/120（1.7% → 20.0%）。有改善，但远没有解决可靠问答：算术、否定关系与排序仍是 0/12，部分自然问法仍答非所问。**

## 训练改动

上一轮训练集只有 160 条。近义词和反义词占 10% 的样本，却只占 3.9% 的监督 token；较长的日常回复占 29.5% 的监督 token。原先按 token 均值优化，较长回答获得更大权重。本轮新增 `--loss-weighting example`：每条回答先对有效回答/EOS token 取均值，再在 batch 内取均值，使短答案与长答案的样本权重一致。

默认 `token` 模式保留原行为。验证同时记录 token 加权 loss 与样本均值 loss；本轮使用后者选 checkpoint，保存明确的 `selection_metric`，避免混用两种指标。

### 第一阶段：问题与答案的对应关系

[v2 生成器](../../scripts/prepare_short_qa_v2.py)产生 2,889 条训练问答与 200 条开发验证，分为 conversation、words、facts、copy、extract、arithmetic、logic、negation 八类。训练包括相同意图的自然改写，以及只改变人物、物品、动作、否定或运算就必须改变答案的对照样本。答案平均 2.99 字，减少长客套话。

从上一版 `first-run/checkpoints/best.pt` 初始化，batch=32，训练 3,000 步，学习率 `3e-4 → 3e-5`，预热 100 步，每 300 步验证。最低开发样本均值 loss 为 **0.7453（第 600 步）**；最后一步训练 loss 更低，但开发 loss 变差，因此下一阶段使用第 600 步，未使用第 3,000 步追求训练拟合。

开发检查发现：提取、先后顺序已能泛化到若干新实体组合，但五类共 125 条开发问法使用了从未在当前 SFT 训练中出现的包装或指令。复制类别在第 600 步仅 8/25 命中规范化参考，loss 约 3.18。部分问题包含词表中已有、当前课程中却没出现的指令字。开发集并不只测知识，还测问法覆盖。

### 第二阶段：指令表达覆盖

[v3 生成器](../../scripts/prepare_short_qa_v3.py)保留全部 2,889 条原训练例，增加 1,160 条自然问法与指令表达，合计 **4,049 条**。包含复制、回答、相近/相反词、求和/相减等指令在其他词语、数值和问法上的使用。

排除 125 个与开发问题完全重合的候选；原 **200 条开发验证按字节保持不变**。v3 明确是开发错误驱动的迭代，开发集仍用于调参与选 checkpoint，不能再称为未见指令模板的独立泛化证据。

从第一阶段选出的 checkpoint 继续初始化，batch=32，训练 2,000 步，学习率 `1.5e-4 → 1.5e-5`，预热 50 步，每 200 步完整开发验证；仍只监督助手回答及真实 EOS。各阶段都是新优化器与新计数，权重、数据和日志分开保存。

最终选择第 **2,000 步**，开发样本均值 loss 为 **0.02566**，token 加权 loss 为 0.02373。第二阶段呈现 63,775 条样本，相当于训练集 15.75 遍；阶段训练循环分别约 215.7 秒和 206.5 秒（包含本机并行验证任务竞争资源的时间）。

所选权重为 `artifacts/sft-short-qa/v3-instructions/checkpoints/best.pt`，SHA-256 为 `0d59ac985a790bf38f167c0e9bbad07c25bc9c05d957dccb7f2dc816b9130309`。开发集上的低 loss 没有转化为同等程度的新题表现，显示当前学习仍很依赖训练表达与组合分布。

## 独立测试协议

另一位未参与训练数据编写的开发助手，在训练开始前冻结 **120 条新问题，10 类各 12 条**；题目、参考、允许答案及评分规则一并固定。测试题未提供给训练数据作者，训练过程中没有运行最终测试或根据其分数修改训练。

- 冻结时间：`2026-10-18T02:34:10+08:00`。
- 测试 SHA-256：`b8d196fb8a1e253558afb072b780796a927d342a8ca2b7b8decf105e5cb08971`。
- 清单 SHA-256：`24abc07729f96aeabab1997378e034143bbb0203c9fe77b195c42e553b6f0d86`。
- 文件为 `data/short-qa-v2/test.jsonl`、`test-manifest.json`，后续 v3 训练仍使用同一冻结测试。
- 训练前只自动检查问题精确重合，不读取测试答案来构造训练数据。与所有 SFT 阶段训练/开发问题的规范化精确重合均为零。
- 最终选择只依据 200 条开发问题的样本均值 loss。`artifacts/sft-short-qa/v2-plan.json`、`v3-plan.json` 记录两阶段计划与数据指纹，最终推理前另保存所选权重及 SHA。

新增 `tinyllm.sft_benchmark` 在任何测试推理前校验冻结 SHA、词表和模型配置，递归审计所有 SFT 祖先的训练及选模验证指纹，并拒绝测试问题重合。两个模型使用相同问答模板、greedy 解码、32 token 生成上限和设备，不增加规则答题或答案检索。

评分采用预先固定的允许答案列表，使用完整字符串匹配，不使用 substring。12 条严格指令按原样匹配，其余可规范化 NFKC、首尾空白和末端句号。社交类的自动分数仅是保守的参考答案匹配，未使用模型作语义裁判。因此以下分数衡量本批短题的规则命中，不是通用聊天准确率；精确问题隔离也不等于意图、事实或全部模板未见。

首次评测调用在模型推理前被清单解析器拦截：原实现误把额外评分说明字段也视为规则不兼容。修复后允许附加说明，仍严格校验规范化算法、冻结答案和禁止 substring；新增回归测试。模型、测试、允许答案及外部清单 SHA 均未改变，随后一次调用完成全部推理。

## 120 道新题的实际结果

完整逐题原始输出见[对比表](short-qa-optimization-results.md)与[JSON](short-qa-optimization-results.json)。两个模型均以 CPU/FP32、相同模板、greedy、最多 32 个新 token 生成。本轮均无 UNK、问题截断或生成预算缩减，120/120 均通过真实 EOS 停止。

| 类别（每类 12 题） | 上一版命中 | 优化后命中 |
| --- | ---: | ---: |
| 问候、礼貌、身份 | 1 | 5 |
| 日常相关性 | 0 | 1 |
| 简单常识 | 1 | 4 |
| 近反义词 | 0 | 6 |
| 严格短指令 | 0 | 6 |
| 实体提取 | 0 | 2 |
| 否定与关系 | 0 | 0 |
| 算术 | 0 | 0 |
| 排序 | 0 | 0 |
| 能力边界 | 0 | 0 |
| **合计** | **2/120** | **24/120** |

这些是冻结参考列表的命中数，不是人工语义正确率。例如“肚子餓時，該吃飯還是穿鞋？”回答“吃些飯。”语义合理，但允许列表只含“吃飯。”，因此仍按未命中记录；“你是人還是模型？”回答“不是，我是小模型。”同样未命中。本轮没有在看到输出后扩充允许列表或提高分数。

以下是新题真实输出，省略末尾 EOS，未纠字或润色：

| 新问题 | 上一版 | 优化后 | 观察 |
| --- | --- | --- | --- |
| 口渴了，應喝水還是梳頭？ | 水。 | 喝水。 | 能选择相关动作 |
| 把長換成意思相反的一個字。 | 水洗洗。 | 短。 | 反义词改写成功 |
| 眼睛和耳朵，哪個用來听聲音？ | 水。 | 耳朵。 | 常识选择成功 |
| 不要問好，只寫一個山字。 | （空） | 山 | 严格短指令成功 |
| 天冷時，加衣還是扇風較合适？ | 水。 | 水中。 | 仍答非所问 |
| 把四和三相加，得多少？ | 二。 | 六。 | 仍算错，正确是七 |
| 小青有傘，小白沒有。誰沒有傘？ | 水。 | 小青。 | 否定关系仍判断错误 |
| 把四、一、三從小到大排列。 | 春 | 一、四、四、四。 | 排序错误且重复 |

本轮只支持“词义映射、部分常识和短指令适配有所改善”的结论。对新表达的泛化、双实体关系和组合运算仍很弱，不能称为已经解决答非所问或基础问题错误。后续需要更广泛的语言与任务表达覆盖，并用另一批新问题验证；这 120 条现在已成为已观察的诊断材料，不能继续用于调参后再称独立盲测。

近反义词类的六条命中全部来自反义词，不能推断二选一近义词也已改善。另有“先洗手再吃饭，第一件事”回答“把手洗乾淨。”、无图片时看衣服回答“我看不到，無法知道。”等合理变体未命中，因此未匹配数不能直接解释成错误数。本轮同时改变数据、回答权重和训练预算，没有消融实验，不能把收益单独归因于均权或某一项改动。

## 本机复现

先具备上一版 `first-run` 权重。保持冻结题目不变，并使用新的输出目录复现训练：

```bash
.venv/bin/python scripts/prepare_short_qa_v2.py --check
.venv/bin/python scripts/prepare_short_qa_v3.py --check
.venv/bin/python -m tinyllm.sft train \
  --base-checkpoint artifacts/sft-short-qa/first-run/checkpoints/best.pt \
  --train-file data/short-qa-v2/train.jsonl \
  --validation-file data/short-qa-v2/validation.jsonl \
  --output-dir artifacts/sft-short-qa/v2-rerun \
  --max-steps 3000 --batch-size 32 --learning-rate 0.0003 \
  --min-learning-rate 0.00003 --warmup-steps 100 \
  --eval-interval 300 --loss-weighting example
.venv/bin/python -m tinyllm.sft train \
  --base-checkpoint artifacts/sft-short-qa/v2-rerun/checkpoints/best.pt \
  --train-file data/short-qa-v3/train.jsonl \
  --validation-file data/short-qa-v3/validation.jsonl \
  --output-dir artifacts/sft-short-qa/v3-rerun \
  --max-steps 2000 --batch-size 32 --learning-rate 0.00015 \
  --min-learning-rate 0.000015 --warmup-steps 50 \
  --eval-interval 200 --loss-weighting example
```

独立评测需明确列出所有祖先 SFT 的训练和选模验证快照，才会开始推理：

```bash
.venv/bin/python -m tinyllm.sft_benchmark \
  --model previous=artifacts/sft-short-qa/first-run/checkpoints/best.pt \
  --model optimized=artifacts/sft-short-qa/v3-instructions/checkpoints/best.pt \
  --test-file data/short-qa-v2/test.jsonl \
  --manifest data/short-qa-v2/test-manifest.json \
  --manifest-sha256 24abc07729f96aeabab1997378e034143bbb0203c9fe77b195c42e553b6f0d86 \
  --exclude-file artifacts/sft-short-qa/first-run/train.jsonl \
  --exclude-file artifacts/sft-short-qa/first-run/validation.jsonl \
  --exclude-file artifacts/sft-short-qa/v2-balanced/train.jsonl \
  --exclude-file artifacts/sft-short-qa/v2-balanced/validation.jsonl \
  --exclude-file artifacts/sft-short-qa/v3-instructions/train.jsonl \
  --exclude-file artifacts/sft-short-qa/v3-instructions/validation.jsonl \
  --output artifacts/sft-short-qa/final-test.json \
  --markdown artifacts/sft-short-qa/final-test.md --device cpu
```

复现新目录时请替换模型和排除快照路径。这里记录实际 MPS 实验，跨环境不承诺逐位一致。
