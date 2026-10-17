# TinyLLM v0.7 产品需求文档

> 在预训练主干之上增加版本化监督微调数据契约、assistant-only loss 和 LoRA Adapter，使 TinyLLM 能以可追溯、低成本和可组合的方式完成第一阶段任务适配。

> 实现状态补充（2026-10-18）：已落地最小单轮全参数 SFT、固定问答模板、assistant/EOS loss、独立初始化与逐题生成对比。本文完整范围仍未实现，包括多轮模板、LoRA、Adapter 合并和 SFT 恢复。当前入口与真实结果见[短问答实验](experiments/short-qa-sft.md)，下文的完整 v0.7 命令仍属于提案。

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 产品版本 | TinyLLM v0.7 |
| 建议 Python 包版本 | 0.7.0 |
| 文档版本 | v1.0-draft |
| 文档状态 | 完整范围待评审；单轮全参数 SFT 子集已实现 |
| 基线版本 | v0.6，依赖 v0.5 loss mask |
| 主线 | 监督微调与 LoRA |
| 更新日期 | 2026-08-24 |

## 2. 背景与问题

当前 TinyLLM 只执行 next-token 预训练。若直接把对话文本拼成普通语料，系统无法区分“作为上下文读取的 system/user Token”和“需要学习生成的 assistant Token”，也无法独立管理 base 模型与任务适配权重。

v0.7 先建立最小但严格的 SFT 能力。目标不是宣称微型模型达到通用助手质量，而是让数据模板、监督范围、Adapter 身份、训练参数量和推理组合都可验证。

## 3. 版本目标

### 3.1 核心目标

1. 定义版本化的单轮/多轮 SFT JSONL 数据格式。
2. 将 message 渲染为 Token 和监督 span，默认只对 assistant 内容及其终止 Token 计算 loss。
3. 支持 full fine-tuning 与 LoRA 两种训练模式。
4. LoRA 可配置注入目标、rank、alpha 和 dropout，并精确统计可训练参数。
5. 分离 base checkpoint、adapter artifact、Tokenizer、模板和数据身份。
6. 支持加载、保存、合并和验证 Adapter，同时保留非合并推理路径。
7. 提供 masked validation loss、样本级生成和基础任务评估报告。

### 3.2 成功标准

- 任意 SFT 样本都能输出可审查的 message、Token 区间和 loss mask 摘要。
- user/system/padding Token 对 loss 和梯度无直接贡献。
- LoRA 模式下只有声明的 Adapter 参数可训练；base 权重逐项不变。
- rank=0/disabled 路径与原模型 logits 一致。
- merged 与 unmerged LoRA 推理在容差内一致，merge 不改变原始 base artifact。
- base/tokenizer/template/adapter 不匹配在加载权重前失败。
- 旧预训练、评估、生成入口不回归。

## 4. 非目标

- 不实现 RLHF、DPO、PPO、奖励模型或偏好数据优化。
- 不实现 RAG、工具调用、多模态或长对话记忆。
- 不承诺安全对齐、事实准确性或生产可用的聊天质量。
- 不支持 QLoRA、4-bit 训练或分布式 PEFT。
- 不从 Hugging Face chat template 隐式导入未版本化行为。
- 不提供在线服务；v0.8 才定义请求和流式响应。

## 5. 设计原则

1. **监督范围显式**：模板渲染同时产生 Token IDs 和 span provenance，mask 不是事后猜测字符串位置。
2. **模板属于模型契约**：训练和推理使用完全相同的版本化模板。
3. **Adapter 不冒充模型**：Adapter artifact 必须声明所依赖的 base、Tokenizer 和注入拓扑。
4. **原件不可变**：merge 默认生成新制品，不覆盖 base 或 Adapter。
5. **能力如实陈述**：tiny smoke 证明机制，不作为通用问答质量证据。

## 6. 用户流程

### 6.1 检查 SFT 数据

```bash
uv run python -m tinyllm.sft inspect \
  --config configs/sft-lora-smoke.yaml \
  --examples 3
```

### 6.2 LoRA 微调

```bash
uv run python -m tinyllm.sft train \
  --config configs/sft-lora-smoke.yaml \
  --base-checkpoint checkpoints/tiny-gpt-modern/best.pt
```

### 6.3 使用 Adapter 生成

```bash
uv run python -m tinyllm.generate \
  --checkpoint checkpoints/tiny-gpt-modern/best.pt \
  --adapter adapters/sft-lora-smoke/best.pt \
  --messages data/examples/prompt.json \
  --max-new-tokens 128
```

### 6.4 生成合并制品

```bash
uv run python -m tinyllm.adapter merge \
  --base checkpoints/tiny-gpt-modern/best.pt \
  --adapter adapters/sft-lora-smoke/best.pt \
  --output checkpoints/sft-lora-smoke-merged/model.pt
```

## 7. SFT 数据契约

### V07-DAT-001 JSONL Schema

每行是一个样本，最低格式：

```json
{
  "id": "sample-0001",
  "messages": [
    {"role": "system", "content": "你是一个简洁的助手。"},
    {"role": "user", "content": "什么是因果注意力？"},
    {"role": "assistant", "content": "它限制每个位置只能关注当前及此前位置。"}
  ]
}
```

允许 role 为 `system | user | assistant`。内容必须为字符串；样本 ID 在 split 内唯一。未知 role、空 messages、非法顺序和缺失 assistant 按默认 `error` 处理。

### V07-DAT-002 对话约束

- system 最多一个且位于开头。
- user/assistant 默认交替；是否允许连续同 role 必须由模板版本声明。
- 样本必须至少有一个被监督的 assistant span。
- 文档 split 在模板渲染和窗口化前完成。

### V07-DAT-003 数据许可和隐私

数据 manifest 增加来源、许可、用途、隐私审查状态和可再分发策略字段。工具不能自动断言许可有效；缺少必填责任字段时正式训练配置失败，smoke 合成数据可使用明确的 `synthetic` 来源。

### V07-DAT-004 重复与泄漏

inspect 报告样本 ID 重复、规范化文本精确重复和 train/validation 内容摘要碰撞。默认阻止 ID 冲突和跨 split 精确重复；近似重复只报告，不做未经评审的自动删除。

## 8. Chat Template 与监督 Mask

### V07-TPL-001 模板制品

模板是版本化、可序列化的纯数据定义，至少声明 BOS/EOS 使用、role 起止 Token/文本、message separator、assistant generation prefix 和多轮规则。禁止通过任意 Python 表达式执行模板。

### V07-TPL-002 特殊 Token

模板需要的 role/control Token 必须存在于 Tokenizer，或使用显式普通文本表示。v0.7 不允许训练时动态扩词却不调整 embedding；Tokenizer 或词表改变必须形成新的 base/Tokenizer 身份。

### V07-TPL-003 Span 渲染

renderer 返回：

```text
input_ids, target_ids, loss_mask,
message_spans[{role, message_index, token_start, token_end}],
template_version
```

Token span 由编码过程产生，不通过 decode 后字符串查找反推。

### V07-TPL-004 Assistant-only Loss

默认监督 assistant `content` 及模板定义的 assistant 结束 Token；system、user、assistant 前缀、padding 和被截断的不完整 target 不参与 loss。可选 `all_tokens` 只用于对照实验并显式进入训练身份。

### V07-TPL-005 截断

支持 `drop | keep_last | truncate_messages` 策略。任何策略都不得留下角色边界破损或把 user Token 错标为 assistant。截断后没有有效监督 Token 的样本必须丢弃并计数或按配置报错。

### V07-TPL-006 推理一致性

生成 prompt 必须以同一模板渲染到 assistant generation prefix，且该 prefix 不作为已生成内容返回。Checkpoint/Adapter 内嵌模板身份，CLI 显式模板不一致时失败。

## 9. SFT 训练需求

### V07-SFT-001 训练模式

```yaml
sft:
  mode: lora             # full | lora
  loss_scope: assistant  # assistant | all_tokens
  template: configs/templates/tinyllm-chat-v1.yaml
```

full 模式更新既有 trainable 参数；LoRA 模式默认冻结全部 base 参数，仅 Adapter 参数可训练。

### V07-SFT-002 Loss

使用 v0.5 有效 Token 交叉熵：所有 micro-batch 的 loss 按监督 Token 数加权。训练日志分别记录输入 Token、监督 Token、mask ratio 和 assistant validation loss。

### V07-SFT-003 Packing

允许把多个完整会话 packing 到上下文窗口，但会话边界必须插入 EOS，并确保下一个会话的首 Token 不学习前一会话。`keep_last` 等截断策略在 packing 前执行。

### V07-SFT-004 恢复

SFT resume signature 包含 base fingerprint、Tokenizer、template、数据、loss scope、train mode、LoRA topology 和 v0.4 execution profile。恢复顺序先验证组合身份，再加载 Adapter/optimizer/sampler 状态。

## 10. LoRA 需求

### V07-LORA-001 数学定义

对选中的线性层 `W`，前向为：

```text
y = x W^T + (alpha / rank) * dropout(x) A^T B^T
```

其中 `A` shape 为 `[rank, in_features]`，`B` 为 `[out_features, rank]`。初始化使 Adapter 初始增量为零，同时保证后续两分支可获得有效梯度。

### V07-LORA-002 配置

```yaml
lora:
  rank: 8
  alpha: 16
  dropout: 0.0
  targets: [q_proj, k_proj, v_proj, out_proj]
  train_bias: none       # none | targeted | all
```

`rank > 0`、`alpha > 0`、`0 <= dropout < 1`。target 使用稳定的逻辑角色，不依赖偶然模块路径；classic combined QKV 与 modern split Q/K/V 必须有明确映射或拒绝不支持目标。

### V07-LORA-003 冻结和参数统计

训练开始前输出 total/base frozen/adapter trainable/bias trainable 参数数量和比例。任何未声明的 base 参数 `requires_grad=true` 都使 LoRA 模式失败。

### V07-LORA-004 Merge

merge 在 FP32 计算增量后转换到目标权重 dtype，生成新模型制品并记录 base+adapter provenance。不得原地覆盖只读 base；重复 merge 同一 Adapter 必须被检测或由制品身份阻止。

### V07-LORA-005 Unmerged 推理

运行时加载 base 后附加一个 Adapter。v0.7 最低要求单 Adapter，不要求同请求堆叠多个 Adapter。卸载 Adapter 后 base logits 必须恢复到附加前结果。

## 11. Adapter Artifact 与安全

### V07-ART-001 内容

Adapter artifact 至少包含 schema version、纯 Adapter state、LoRA config、target topology、base model fingerprint、Tokenizer/template fingerprint、SFT data fingerprint、训练摘要和 package/runtime 版本。

### V07-ART-002 格式

优先使用只保存张量和 JSON metadata 的安全格式；如仍使用 `torch.load`，CLI 必须标明只加载可信本地制品，并设计向 `weights_only`/SafeTensors 迁移的边界。Adapter 不得包含可执行模板代码。

### V07-ART-003 加载顺序

解析并验证 metadata、base topology、shape 和 dtype 后再应用任何 Adapter 张量。缺失、额外、重复 target 默认严格失败。

### V07-ART-004 最佳与最新

分别保存 `best` 与 `latest` Adapter：best 依据 masked validation loss 或明确的主指标；latest 用于恢复。二者包含所对应 step、监督 Token 和指标证据。

## 12. 评估需求

### V07-EVAL-001 Masked Metrics

报告 assistant-only validation loss/perplexity、监督 Token 数、每 role Token 比例和被截断/丢弃样本数。不得把输入上下文 Token 计入 assistant perplexity 分母。

### V07-EVAL-002 生成集

支持版本化 JSONL prompt 集，记录 prompt ID、生成参数、seed、base/adapter/template 身份、Token 输出和终止原因。默认不把自由生成主观观感作为唯一验收。

### V07-EVAL-003 任务指标

v0.7 提供可插拔但纯本地的 exact match、normalized match 和选择题 accuracy。自定义评估代码不进入 artifact；报告记录 evaluator name/version。至少一个合成可判定任务证明 SFT 前后机制差异。

### V07-EVAL-004 记忆风险抽查

对训练样本前缀续写提供可选审计，报告精确后缀匹配率和最长匹配长度。它不是完整隐私证明，但正式报告必须声明数据许可、记忆风险和限制。

## 13. CLI 与兼容

- 新增 `tinyllm-sft inspect|train|evaluate`。
- 新增 `tinyllm-adapter inspect|merge|verify`。
- `tinyllm-generate` 增加 `--adapter`、`--messages` 和模板身份输出。
- 原 `--prompt` 文本生成保持预训练模式，不自动套用 chat template。
- v0.1–v0.6 Checkpoint 不带 Adapter 时行为不变。
- compare 报告能区分 base、full-finetuned、base+adapter 和 merged 制品。

## 14. 测试与验收

| ID | 验收项 |
| --- | --- |
| V07-TST-001 | 单轮/多轮 JSONL schema 和非法 role/order 校验 |
| V07-TST-002 | split 在模板和窗口化前完成且无精确重复泄漏 |
| V07-TST-003 | 模板渲染 Token、message spans 和 generation prefix 稳定 |
| V07-TST-004 | assistant-only mask 独立参考公式一致 |
| V07-TST-005 | system/user/padding Token 不直接贡献 loss/梯度 |
| V07-TST-006 | assistant EOS 监督规则正确 |
| V07-TST-007 | 各截断策略不产生破损角色或错误监督 |
| V07-TST-008 | packed 会话边界和有效 Token 计数正确 |
| V07-TST-009 | full SFT 可过拟合固定合成 batch |
| V07-TST-010 | LoRA 初始 logits 与 base 完全一致 |
| V07-TST-011 | LoRA 公式和 A/B 梯度与独立参考一致 |
| V07-TST-012 | LoRA 模式仅声明参数发生变化 |
| V07-TST-013 | classic combined QKV 和 modern split target 映射正确 |
| V07-TST-014 | Adapter save/load 保持 logits |
| V07-TST-015 | base/tokenizer/template/topology 不匹配先于应用权重失败 |
| V07-TST-016 | merged/unmerged logits 在容差内一致 |
| V07-TST-017 | merge 不修改 base artifact 且阻止重复应用 |
| V07-TST-018 | Adapter unload 恢复 base logits |
| V07-TST-019 | SFT resume 恢复 optimizer/sampler/Adapter 状态 |
| V07-TST-020 | masked validation 指标只按监督 Token 聚合 |
| V07-TST-021 | 合成任务 SFT 前后生成/指标报告链路完整 |
| V07-TST-022 | train/evaluate/generate/merge CLI 端到端 smoke |
| V07-TST-023 | 旧预训练和生成测试不回归 |
| V07-TST-024 | 完整 lint、coverage、构建和制品验证通过 |

## 15. 建议代码结构

```text
src/tinyllm/
├── sft/
│   ├── schema.py        # message 数据契约
│   ├── template.py      # 纯数据模板与 span 渲染
│   ├── dataset.py       # mask、截断和 packing
│   ├── train.py         # SFT 编排
│   └── evaluate.py      # masked/task metrics
├── peft/
│   ├── lora.py          # LoRA layer 与注入
│   ├── artifact.py      # Adapter 保存/验证
│   └── merge.py         # 新制品合并
└── generate.py          # messages/adapter 接入
```

## 16. 里程碑

### V07-M1：数据和模板

- 冻结 JSONL schema、模板格式、span 和 mask 契约。
- 完成 inspect 与合成数据集。

### V07-M2：Full SFT

- 接入 assistant-only loss、packing、验证和恢复。
- 完成固定 batch 过拟合。

### V07-M3：LoRA

- 实现注入、冻结、参数统计、artifact 和恢复。
- 覆盖 classic/modern target topology。

### V07-M4：推理、合并和评估

- 实现 Adapter 加载、messages 生成、merge 和任务报告。
- 完成 merged/unmerged parity。

### V07-M5：发布

- 提交合法合成 smoke、限制说明和记忆风险记录。
- 更新架构、README、验证映射和发行包。

## 17. 风险与应对

| 风险 | 应对 |
| --- | --- |
| 模板变化导致训练/推理错位 | 模板 fingerprint 嵌入 Adapter 并严格校验 |
| 字符串反查产生 Token span 偏差 | renderer 在编码时直接产生 span provenance |
| LoRA 意外更新 base | 开始前 requires_grad 审计，结束后 base hash 对照 |
| merged 权重被重复应用 | 新制品 provenance 和 adapter ID 去重 |
| tiny smoke 被误解为助手能力 | 报告明确机制证据、数据规模和非目标 |
| SFT 数据泄露隐私 | manifest 责任字段、默认无正文日志、记忆风险抽查 |
| control Token 扩词破坏 embedding | 禁止隐式扩词；新 Tokenizer 必须形成新 base 身份 |

## 18. 完成定义

```text
版本化 SFT schema 和 chat template 可稳定渲染 Token、span 与 mask
assistant-only loss、截断和会话 packing 有独立正确性证据
full SFT 与 LoRA 都可训练、验证、保存和恢复
LoRA 只更新声明参数，base/adapter/template/data 身份可追溯
merged 与 unmerged 推理一致且不覆盖原始制品
生成和评估如实报告模板、监督 Token 和任务限制
旧预训练/生成链路保持兼容
所有 V07-TST 验收项有自动化或真实 CLI 证据
```
