# 配置与运行时

## 功能定位

配置层把实验的语料、Tokenizer、模型和训练参数集中在一份 YAML 中，并在执行前转换为不可变、强校验的数据类。运行时层负责随机种子、设备选择、同步、设备内存、困惑度和 JSONL 日志，使训练、评估和生成共享同一套基础行为。

## 架构图

```mermaid
flowchart LR
    yaml[实验 YAML] --> safeLoad[YAML safe load]
    safeLoad --> rootConfig[ExperimentConfig]
    rootConfig --> dataConfig[DataConfig]
    rootConfig --> tokenizerConfig[TokenizerConfig]
    rootConfig --> modelConfig[ModelConfig]
    rootConfig --> trainingConfig[TrainingConfig]
    dataConfig --> validation[字段和跨字段校验]
    tokenizerConfig --> validation
    modelConfig --> validation
    trainingConfig --> validation
    validation --> effectiveConfig[注入实际 vocab size 的有效配置]
    effectiveConfig --> train[训练]
    effectiveConfig --> evaluate[评估]
    effectiveConfig --> generate[生成]
    runtime[种子 设备 同步 日志] --> train
    runtime --> evaluate
    runtime --> generate
```

## 配置分层

| 配置对象 | 负责内容 |
| --- | --- |
| `DataConfig` | 语料路径、验证切分、编码、清洗、EOS、缓存 |
| `TokenizerConfig` | 类型、制品路径、目标词表、频次、预分词、特殊 Token |
| `ModelConfig` | Bigram/GPT、上下文、层数、宽度、头数、MLP、dropout、bias、权重共享 |
| `TrainingConfig` | Batch、step、学习率、AdamW、裁剪、调度、评估、日志、保存、设备 |
| `ExperimentConfig` | 实验名、seed 和上述全部子配置 |

## Fail-fast 原理

配置错误越晚发现，浪费的训练成本越高。当前所有层级都拒绝未知字段，可及时捕获拼写错误；数值范围和跨字段关系也在构造时验证。例如：

- 无显式验证文件时，`validation_fraction` 必须在 `(0,1)`；
- Tokenizer 类型只允许 `char` 或 `byte_bpe`；
- 模型类型只允许 `bigram` 或 `gpt`；
- GPT 的 `d_model` 必须能被 `n_heads` 整除；
- warmup 必须小于 `max_steps`；
- 明确请求 CUDA/MPS 但不可用时必须报错。

## 实际词表注入

配置中的 `model.vocab_size` 可以为 0，表示由已训练 Tokenizer 决定。模型创建前调用 `with_vocab_size(tokenizer.vocab_size)`：

- 若配置值为 0，则注入实际值；
- 若配置写了非零值且不匹配，则拒绝；
- 有效配置随 Checkpoint 保存，避免恢复时再次猜测。

## 随机性设计

`set_seed` 同时设置 Python、CPU Torch、全部 CUDA 设备和 MPS。训练 Batcher 另外拥有私有 CPU Generator，使“取哪个数据窗口”的随机序列可以独立保存与恢复。

可复现不等于任何机器都位级相同。严格精确恢复还需要比较解析后的设备类型、参数 dtype、PyTorch 版本、确定性算法标志、float32 matmul 精度和 cuDNN 设置。

## 设备选择

`auto` 的优先级是 CUDA → MPS → CPU；显式请求不允许静默回退。吞吐计时前，CUDA/MPS 需要同步异步队列。设备内存只在后端可报告时记录，否则返回空值。

## 设计不变量

- 配置文件必须通过 `yaml.safe_load` 读取，根节点必须是 mapping。
- 未知字段不能被忽略。
- 运行中的模型结构必须来自注入实际词表后的有效配置。
- 显式设备请求失败不能静默换设备，否则精确恢复声明失真。
- 随机种子只是初始状态；恢复训练还必须保存和恢复运行中的 RNG 状态。
- JSONL 日志属于观测数据，不应反向改变优化轨迹。

## 源码与验证

- 实现：`src/tinyllm/config.py`、`src/tinyllm/runtime.py`
- 重点测试：最小配置、未知字段拒绝、head 可整除、词表匹配、端到端 CPU/设备路径、精确恢复环境验证

