# TinyLLM v0.8 产品需求文档

> 在已验证的生成器之上提供本地优先、请求隔离、可流式输出和可观测的 HTTP 推理服务，并通过有界动态批处理提高多请求吞吐。

## 1. 文档信息

| 项目 | 内容 |
| --- | --- |
| 产品版本 | TinyLLM v0.8 |
| 建议 Python 包版本 | 0.8.0 |
| 文档版本 | v1.0-draft |
| 文档状态 | 待评审，尚未实现 |
| 基线版本 | v0.7，复用 v0.6 Attention/KV Cache |
| 主线 | HTTP 流式推理服务 |
| 更新日期 | 2026-08-24 |

## 2. 背景与问题

当前生成器是单进程 CLI：一次加载一个 checkpoint、执行一个请求并在结束后输出文本。它适合验证模型算法，但无法表达并发请求隔离、流式 Token、取消、背压、TTFT/TPOT 或模型加载边界。

v0.8 将服务定义为生成器的编排层，而不是另写一套采样逻辑。相同模型、prompt、seed 和参数在单请求服务与 CLI 中必须得到相同 Token IDs；批处理只能改变调度和吞吐，不能改变请求语义。

## 3. 版本目标

### 3.1 核心目标

1. 提供版本化 HTTP JSON API 和 SSE 流式输出。
2. 提供模型/Tokenizer/可选 Adapter 注册表和启动时严格验证。
3. 为每个请求隔离 prompt、RNG、采样状态、KV Cache、停止条件和输出缓冲。
4. 支持有界队列、请求取消、超时和客户端背压。
5. 支持保守的动态 batching，并证明 batching 不改变单请求 Token 序列。
6. 记录 TTFT、TPOT、端到端延迟、吞吐、队列时间、Cache 内存和错误指标。
7. 定义本地可信制品、安全默认绑定地址和资源限制。

### 3.2 成功标准

- 同一请求在 CLI、服务单请求和批处理模式产生相同 Token IDs。
- 两个并发请求的 seed、KV Cache 和停止条件完全隔离。
- SSE 事件顺序稳定，客户端取消后请求停止占用调度和 Cache 资源。
- 队列、prompt、输出 Token 和并发上限在分配大张量前校验。
- readiness 只在模型、Tokenizer、Adapter 和 warmup 成功后返回 ready。
- 服务 shutdown 不接收新请求，并在超时内排空或取消现有请求。
- 负载报告展示延迟/吞吐权衡，而不是只报告聚合 Token/s。

## 4. 非目标

- 不承诺互联网暴露、租户隔离、计费、SLA 或生产级高可用。
- 不实现 OpenAI API 的完整兼容层；只提供 TinyLLM 自有版本化 API。
- 不实现 PagedAttention、分布式推理、张量并行或多 GPU。
- 不实现量化、投机解码、RAG、工具调用或持久化聊天历史。
- 不允许 HTTP 请求上传或指定任意本地 Checkpoint 路径。
- 不在 v0.8 支持在线训练、热更新权重或多个 Adapter 叠加。

## 5. 架构原则

1. **单一生成语义**：CLI 和服务调用同一个 generation engine、sampler 和停止条件实现。
2. **请求拥有状态**：请求对象是 RNG、Cache、位置、输出和取消令牌的唯一所有者。
3. **先验证后排队**：schema 和资源限制在进入 scheduler 前完成。
4. **批处理语义透明**：调度器按兼容性分组，但不得共享请求 RNG 或逻辑 Cache。
5. **有界资源**：队列、batch、上下文、输出、并发和总 Cache bytes 都有硬上限。
6. **安全默认**：默认只监听 loopback，只加载启动配置中的可信本地制品。

## 6. 系统架构

```mermaid
flowchart LR
    Client[HTTP Client] --> API[API / Validation]
    API --> Queue[Bounded Request Queue]
    Queue --> Scheduler[Dynamic Batch Scheduler]
    Scheduler --> Engine[Shared Generation Engine]
    Engine --> Registry[Model / Tokenizer / Adapter Registry]
    Engine --> KV[Per-request KV Cache]
    Engine --> Sampler[Per-request RNG / Sampler]
    Engine --> Stream[SSE Event Buffer]
    Stream --> Client
    API --> Metrics[Health / Metrics / Logs]
    Scheduler --> Metrics
    Engine --> Metrics
```

## 7. 启动与模型注册

### V08-REG-001 服务配置

```yaml
server:
  host: 127.0.0.1
  port: 8080
  models:
    - id: tinyllm-modern
      checkpoint: checkpoints/tiny-gpt-modern/best.pt
      adapter: null
      device: mps
      attention_backend: auto
  limits:
    max_queue_size: 64
    max_concurrent_requests: 16
    max_batch_size: 8
    max_prompt_tokens: 256
    max_new_tokens: 256
    max_total_cache_bytes: 536870912
```

配置中的路径仅由服务管理员在启动前提供，HTTP schema 不包含文件路径。

### V08-REG-002 Registry

每个 model ID 绑定 checkpoint、Tokenizer、模板、可选单 Adapter、device、dtype、backend 和模型能力。ID 唯一且符合稳定字符约束。注册失败使 readiness 失败；不得只跳过坏模型继续但仍报告全部 ready。

### V08-REG-003 加载安全

加载前解析 metadata、限制文件大小、验证 schema/shape/fingerprint，并使用 v0.7 可信权重边界。服务文档明确：PyTorch pickle Checkpoint 只可来自可信管理员目录。请求不能触发反序列化。

### V08-REG-004 Warmup

启动时对每个模型执行有界 prefill/decode warmup，验证 device、backend 和 Cache。warmup 结果不进入用户指标；失败包含 model ID 和稳定 reason code。

## 8. HTTP API

### V08-API-001 Endpoints

最低提供：

- `GET /health/live`：进程存活，不依赖模型可用。
- `GET /health/ready`：所有配置模型已加载且 scheduler 可接收请求。
- `GET /v1/models`：公开安全的模型能力和限制，不暴露本地路径。
- `POST /v1/generate`：非流式生成。
- `POST /v1/generate/stream`：SSE 流式生成。

### V08-API-002 请求 Schema

```json
{
  "model": "tinyllm-modern",
  "prompt": "研究员",
  "messages": null,
  "max_new_tokens": 64,
  "temperature": 0.8,
  "top_k": 20,
  "top_p": 0.95,
  "greedy": false,
  "seed": 1337,
  "stop": ["\n\n"]
}
```

`prompt` 与 `messages` 必须二选一；messages 仅对带 v0.7 template 的模型开放。参数默认值、上下界和互斥关系与 CLI 共享校验代码。

### V08-API-003 非流式响应

响应包含 request ID、model/adapter/template identity 摘要、生成文本、Token IDs（可由服务配置关闭）、finish reason、prompt/generated Token 数、seed、resolved backend 和延迟统计。错误响应使用版本化 code，不返回堆栈或本地路径。

### V08-API-004 SSE 事件

事件顺序：

```text
accepted → started → zero or more token → completed
                                └──────→ error/cancelled
```

每个事件包含 request ID、单调 sequence number 和 server event schema version。`token` 包含 token ID、text delta 和累计 generated Token；终态只出现一次。

### V08-API-005 UTF-8 增量解码

Byte-BPE Token 可能只构成部分 UTF-8 字节。流式 decoder 必须缓存未完成字节，只有形成合法增量时发送 `text_delta`；Token ID 仍可逐步报告。最终 strict/replace 策略与 Tokenizer 配置一致。

## 9. 请求状态与采样隔离

### V08-REQ-001 RequestContext

每个请求持有：request ID、validated config、prompt IDs、生成 IDs、独立 `torch.Generator` 或等价 RNG、每层 Cache、position state、stop matcher、deadline、cancel token、event buffer 和统计。

### V08-REQ-002 RNG

请求 seed 缺失时由服务安全地产生并回传；存在 seed 时相同请求必须可复现。batch 内张量采样不得因其他请求加入、完成或取消而改变该请求的随机数序列。

### V08-REQ-003 停止条件

支持 EOS、max new Tokens、Token 序列 stop、文本 stop、客户端取消、deadline 和 server shutdown。finish reason 使用稳定枚举。文本 stop 跨 Token 边界匹配，必要时延迟少量文本输出以避免先流出 stop 内容。

### V08-REQ-004 生命周期清理

所有终态都释放 Cache、event buffer 和队列引用。取消/异常清理必须幂等；资源统计最终回到零或已知模型常驻基线。

## 10. 调度与动态 Batch

### V08-SCH-001 有界队列

队列满时立即返回明确的 overload 响应和可选 `Retry-After`，不无限等待。队列顺序默认 FIFO；v0.8 不实现付费优先级。deadline 在排队期间仍生效。

### V08-SCH-002 兼容性分组

只有 model、adapter、dtype/backend、采样执行模式和可批处理 Cache 形状兼容的请求才能成 batch。采样参数可以不同，但每个请求独立过滤 logits 和采样。

### V08-SCH-003 Prefill

调度器可在短聚合窗口内合并新请求 prefill，使用 padding/attention mask 保持语义。prompt 太长或无法安全 batch 时允许单独执行，并记录 batch reason。

### V08-SCH-004 Decode

每个 active 请求每轮最多推进一个 Token，以避免长请求独占。已完成/取消请求在下一轮前移除。v0.8 可使用变长 batch 的 padding adapter，但逻辑 KV Cache 仍按请求隔离。

### V08-SCH-005 Batch Parity

对相同请求集合，batch size 1 与动态 batch 的每请求 Token IDs、finish reason 和 seed 必须一致。浮点 kernel 差异可能影响临界采样时，发布配置必须选择已通过 parity 的路径或明确限制 batch 模式。

### V08-SCH-006 公平与饥饿

记录排队和服务时间。持续新请求不能无限推迟已入队请求；scheduler 测试必须覆盖长短 prompt、长短输出和取消组合。

## 11. 背压、取消和 Shutdown

### V08-STR-001 Event Buffer

每请求 SSE buffer 有界。客户端消费过慢时，服务按配置在短时等待、合并安全的文本事件或取消请求；不得无限增长内存。Token ID/sequence 语义不能因合并丢失。

### V08-STR-002 断连

检测到客户端断连后设置 cancel token；scheduler 在下一安全边界移除请求。断连与正常完成竞态必须只产生一个内部终态并恰好释放一次资源。

### V08-STR-003 优雅关闭

收到终止信号：readiness 变 false、拒绝新请求、在 `shutdown_grace_seconds` 内完成或取消 active 请求、刷新聚合指标后退出。不得保存用户 prompt 或临时 Cache 到磁盘。

## 12. 资源与安全限制

### V08-LIM-001 Token 限制

在模型执行前 Tokenize prompt 并校验 prompt/new/total Token 上限。超出上下文时默认拒绝；可选 truncation 必须显式配置并在响应中标记，不允许静默截断。

### V08-LIM-002 Cache 预算

根据 layers、KV heads、head dim、dtype 和 requested context 预估每请求 Cache 上界。总预算不足时请求排队或拒绝，不能先分配后 OOM。实际峰值与估计偏差进入指标。

### V08-LIM-003 输入限制

限制 HTTP body bytes、message 数、stop 数/长度和字符串长度。拒绝 NaN/Infinity 数值和未知字段。request ID 由服务生成，不信任客户端作为日志键。

### V08-LIM-004 网络默认

默认 `127.0.0.1`，跨主机绑定需要显式配置和启动 warning。v0.8 可提供静态 bearer token 作为本地团队保护，但不宣称完整认证授权；日志对 token 和请求正文默认脱敏。

## 13. 可观测性

### V08-OBS-001 请求指标

记录 queue latency、tokenization、prefill、TTFT、每 Token decode、TPOT、总延迟、prompt/generated Token、batch size、Cache bytes、finish/error reason 和 backend。默认结构化日志不记录 prompt/生成正文。

### V08-OBS-002 服务指标

提供进程级 active/queued requests、request rate、Token/s、错误/取消/超时、batch utilization、队列长度、模型常驻内存、Cache 使用和 event buffer backpressure。

### V08-OBS-003 聚合统计

负载报告输出 count、P50/P90/P99 latency/TTFT/TPOT、吞吐、公平性和错误比例。低样本量必须警告；设备异步计时沿用 v0.4 同步规范。

### V08-OBS-004 隐私

正文日志为显式 opt-in，必须支持最大字符数和采样率，并在启动时产生醒目 warning。seed 和 Token 计数可记录；鉴权凭据、完整 header 和本地路径禁止进入普通日志。

## 14. 负载测试与容量

### V08-LOAD-001 场景

最低包括：单请求基线、固定并发、突发超队列、长短 prompt 混合、长短输出混合、随机取消、慢 SSE consumer 和优雅关闭。

### V08-LOAD-002 对照

对 batch size 1 与动态 batch 比较每请求 parity、TTFT、TPOT、P99、总 Token/s 和峰值 Cache。不能只用吞吐提升掩盖尾延迟恶化。

### V08-LOAD-003 发布证据

提交一个 CPU smoke 和至少一个目标加速设备报告，包含模型、dtype、backend、限制、客户端并发、请求分布、预热、持续时间和失败率。

## 15. Checkpoint 与兼容

- 服务只消费普通 base/merged checkpoint 或 base+单 Adapter，不产生训练 Checkpoint。
- Registry 校验 v0.1–v0.7 可推理制品，并按能力拒绝 messages/rolling Cache 等不支持功能。
- HTTP 层不改变 model/Tokenizer/Adapter artifact。
- CLI 生成继续可独立使用，作为服务 parity 的参考入口。
- API schema 与内部 Checkpoint schema 独立版本化。

## 16. 测试与验收

| ID | 验收项 |
| --- | --- |
| V08-TST-001 | 启动严格校验 model/tokenizer/adapter/template identity |
| V08-TST-002 | readiness 在加载和 warmup 前后状态正确 |
| V08-TST-003 | HTTP 请求默认值、边界、互斥和未知字段校验 |
| V08-TST-004 | 非流式响应与 CLI Token IDs parity |
| V08-TST-005 | SSE accepted/started/token/terminal 顺序和 sequence 单调 |
| V08-TST-006 | Byte-BPE 部分 UTF-8 Token 增量解码正确 |
| V08-TST-007 | prompt/messages 模板行为与 v0.7 一致 |
| V08-TST-008 | 并发请求 RNG 和 Cache 完全隔离 |
| V08-TST-009 | 请求加入/取消不改变其他请求 Token IDs |
| V08-TST-010 | EOS/max/Token stop/text stop finish reason 正确 |
| V08-TST-011 | 跨 Token 文本 stop 不提前泄露 stop 内容 |
| V08-TST-012 | batch size 1 与动态 batch 每请求 parity |
| V08-TST-013 | padded prefill mask 不改变短 prompt 结果 |
| V08-TST-014 | decode 公平调度无饥饿 |
| V08-TST-015 | 队列满在预算内快速拒绝且无大张量分配 |
| V08-TST-016 | prompt/output/body/cache 各资源上限生效 |
| V08-TST-017 | 慢 consumer buffer 有界并触发既定策略 |
| V08-TST-018 | 客户端断连取消并释放 Cache |
| V08-TST-019 | 完成/取消/异常竞态只释放一次资源 |
| V08-TST-020 | graceful shutdown 停止接收并排空/取消 |
| V08-TST-021 | 日志默认不包含正文、凭据和本地路径 |
| V08-TST-022 | TTFT/TPOT/queue/cache 指标定义和聚合正确 |
| V08-TST-023 | classic/modern/base+adapter 服务 smoke |
| V08-TST-024 | CPU 与目标设备负载报告可复现 |
| V08-TST-025 | 旧 CLI generate 和全部模型正确性测试不回归 |
| V08-TST-026 | lint、coverage、package、server CLI 和 API schema 门禁通过 |

网络和慢客户端测试必须使用真实本地 socket/ASGI 集成，不可全部由直接函数调用替代。

## 17. 建议代码结构

```text
src/tinyllm/serving/
├── config.py            # 服务模型和资源限制
├── registry.py          # 可信制品加载与能力
├── schema.py            # 版本化 HTTP/SSE schema
├── request.py           # RequestContext 与生命周期
├── scheduler.py         # 有界队列和动态 batching
├── engine.py            # 共享 generation engine adapter
├── streaming.py         # SSE、增量 decode、背压
├── metrics.py           # TTFT/TPOT/服务聚合
└── app.py               # ASGI 应用与生命周期

scripts/
└── load_test.py         # 可复现本地负载工具
```

Web 框架和 ASGI server 应作为 `serve` 可选依赖，避免基础训练安装被服务依赖膨胀。

## 18. 里程碑

### V08-M1：生成引擎与 Schema

- 从 CLI 提取共享 generation engine。
- 冻结 HTTP/SSE schema、limits 和错误码。

### V08-M2：单请求服务

- 实现 Registry、health、非流式/流式生成和 CLI parity。
- 完成 UTF-8、stop 和 request isolation。

### V08-M3：调度与资源

- 实现有界队列、Cache 预算、取消、背压和 shutdown。
- 完成竞态和资源释放测试。

### V08-M4：动态 Batch

- 实现兼容性分组、batched prefill/decode 和公平调度。
- 完成每请求 parity 和负载对照。

### V08-M5：可观测性与发布

- 完成 TTFT/TPOT/容量报告和安全审计。
- 更新架构、运维说明、验证记录和可选服务包。

## 19. 风险与应对

| 风险 | 应对 |
| --- | --- |
| batch 改变随机采样 | 每请求独立 RNG，逐请求 parity 测试 |
| 变长 Cache 拼接造成串请求 | RequestContext 拥有逻辑 Cache，batch adapter 只做临时视图 |
| 慢客户端导致内存增长 | 有界 event buffer、超时/取消和指标 |
| Token stop 跨边界提前输出 | 增量 stop matcher 和有限延迟缓冲 |
| 恶意超长输入 OOM | body/Token/Cache 预算在模型执行前校验 |
| 不可信 Checkpoint 执行代码 | 仅管理员可信目录、metadata 预检和安全格式演进 |
| 吞吐优化恶化 P99 | 发布报告同时门禁 TTFT/TPOT/P99 和错误率 |
| 服务层复制采样逻辑产生漂移 | CLI 与服务共享 engine，并以 Token parity 为门禁 |

## 20. 完成定义

```text
服务启动可严格加载和 warmup 已注册 base/adapter 模型
HTTP JSON 与 SSE schema 版本化，错误和 finish reason 稳定
CLI、单请求服务和动态 batch 的每请求生成语义一致
RNG、KV Cache、停止条件和输出缓冲按请求隔离
队列、Token、Cache、并发和 event buffer 全部有界
取消、断连、超时和 shutdown 能幂等释放资源
TTFT、TPOT、吞吐、尾延迟、内存和错误可观察
默认 loopback、可信制品、无正文日志的安全边界明确
所有 V08-TST 验收项有自动化、网络集成或负载实测证据
```
