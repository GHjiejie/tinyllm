# 正确性与回归验证策略

## 功能定位

TinyLLM 的测试目标不是证明“文本看起来像语言”，而是把关键算法不变量转成可自动判断的证据。验证层从局部纯函数、模型数学性质、状态持久化一直覆盖到完整 CLI 链路。

## 验证架构图

```mermaid
flowchart LR
    requirements[需求和设计不变量] --> unit[单元测试]
    requirements --> property[性质与等价测试]
    requirements --> integration[模块集成测试]
    requirements --> endToEnd[端到端测试]
    unit --> testSuite[Pytest 测试套件]
    property --> testSuite
    integration --> testSuite
    endToEnd --> testSuite
    testSuite --> coverage[覆盖率门槛]
    testSuite --> lint[格式与静态检查]
    testSuite --> package[构建与 CLI smoke]
    coverage --> evidence[验证记录]
    lint --> evidence
    package --> evidence
```

## 测试分层

| 层级 | 关注问题 | 代表例子 |
| --- | --- | --- |
| 单元 | 小函数边界和错误处理 | top-k 参数、配置未知键、dtype 选择 |
| 性质 | 与具体样本无关的数学/语义不变量 | Tokenizer 往返、未来不影响过去 logits |
| 等价 | 优化路径是否保持参考语义 | KV Cache 对完整前缀、mmap 对内存路径 |
| 集成 | 多模块身份和持久化是否正确 | Checkpoint 重载 logits、Tokenizer 替换 |
| 端到端 | 公共工作流能否真正完成 | 训练、恢复、评估、生成 |

## 各功能的关键证据

### Tokenizer

- 字符级与 Byte-BPE 的 UTF-8 往返；
- 同语料同配置得到相同状态；
- 保存加载不改变 ID；
- Byte-BPE 不跨文档或特殊 Token merge。

### 数据

- 原始文本先切分再开窗口；
- `y` 严格是 `x` 右移一位；
- 固定 seed 复现训练 Batch；
- 验证 Batch 固定；
- 缓存损坏、源变化、并发和越界 ID 都被检测。

### 模型

- Bigram 和 GPT logits 形状一致；
- 修改未来 Token 不影响过去 logits；
- 随机初始化 loss 接近 `log(vocab_size)`；
- TinyGPT 能把固定 Batch 过拟合；
- 目标配置参数量精确匹配。

### 状态与推理

- Checkpoint 重载后相同输入 logits 相同；
- 连续训练与中断恢复的嵌套状态递归 `torch.equal`；
- KV prefill/decode 与参考前向相同；
- 固定 seed 下缓存与无缓存生成 Token 一致；
- 缓存路径实际处理更少输入 Token。

## 为什么 loss 下降不是充分证据

错误的因果 Mask、错位 targets、训练/验证泄漏或错误的缓存位置编码，都可能让 loss 下降并生成貌似合理的文本。只有针对性构造反例，才能隔离这些缺陷。例如因果测试主动修改未来输入，再断言过去 logits 不变；缓存测试则在同一权重与前缀上直接比较 logits。

## 回归门槛

仓库当前记录的发布门槛包括：依赖锁检查、格式、lint、Pytest、覆盖率、包构建、CLI help/smoke 和 diff 完整性。`docs/VERIFICATION.md` 保存需求、实现、测试和实测命令之间的证据映射。

## 新功能的验证模板

1. 先写一句可判定的不变量，而不是“应该工作”。
2. 建立最简单的参考路径或手算样例。
3. 增加正常、边界、非法输入和序列化测试。
4. 若是性能优化，必须同时证明结果等价和工作量确实降低。
5. 若影响状态恢复，增加中断前后轨迹对比。
6. 把需求 ID、源码和测试名加入验证记录。

## 设计不变量

- 测试数据必须足够小，失败时可定位，不依赖肉眼评估生成质量。
- 性能优化不得只测速度而不测语义等价。
- 对错误输入的拒绝行为也是公共契约的一部分。
- 测试应隔离本地产物，不能依赖未提交语料或已有 Checkpoint。
- 覆盖率是遗漏提示，不替代高价值性质测试。

## 源码与验证入口

- 测试：`tests/`
- 覆盖率门槛脚本：`scripts/check_coverage.py`
- 证据记录：`docs/VERIFICATION.md`

