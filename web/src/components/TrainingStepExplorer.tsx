import { useState } from "react";
import { ArrowRight, Check, ChevronRight, FlaskConical, LoaderCircle, Play, RefreshCw } from "lucide-react";
import useTrainingTrace from "../hooks/useTrainingTrace";
import { DEFAULT_TRAINING_TRACE_REQUEST } from "../lib/training-trace-api";
import type { TrainingTrace, TrainingTraceRequest } from "../lib/training-trace-types";
import { traceNumber, visibleToken } from "./TraceVectorInspector";
import TrainingLossPanel from "./TrainingLossPanel";
import TrainingGradientPanel from "./TrainingGradientPanel";
import TrainingUpdatePanel from "./TrainingUpdatePanel";
import TrainingResponsesPanel from "./TrainingResponsesPanel";
import "./ModelTraceExplorer.css";
import "./TrainingStepExplorer.css";

const models = [
  { id: "pretrain", label: "中文基础预训练" },
  { id: "sft-initial", label: "初版短问答" },
  { id: "sft-balanced", label: "对照问答与均衡损失" },
  { id: "sft-instructions", label: "自然指令与短答" },
];
const panels = [
  { id: "loss", title: "损失计算", description: "目标右移 · 监督掩码 · 交叉熵" },
  { id: "backward", title: "反向传播", description: "每层激活与梯度 · 残差分支" },
  { id: "update", title: "裁剪与参数更新", description: "全局梯度范数 · AdamW · Δθ" },
  { id: "responses", title: "回答与概率变化", description: "真实生成 · Token 概率 · 逐步对比" },
] as const;
type Panel = typeof panels[number]["id"];

function TrainingHistory({ trace, disabled, onInspectStep, onNextStep }: { trace: TrainingTrace; disabled: boolean; onInspectStep: (step: number) => void; onNextStep: () => void }) {
  const history = trace.history;
  const values = history.flatMap((item) => [item.trainLoss, item.evalLossBefore, item.evalLossAfter]);
  const min = Math.max(0, Math.min(...values) * .85);
  const max = Math.max(...values) * 1.08 + .00001;
  const left = 42;
  const right = 735;
  const top = 17;
  const bottom = 174;
  const x = (step: number) => left + step / Math.max(1, trace.experiment.steps) * (right - left);
  const y = (value: number) => bottom - (value - min) / (max - min) * (bottom - top);
  const first = history[0];
  const evaluation = first ? [{ step: 0, loss: first.evalLossBefore }, ...history.map((item) => ({ step: item.step, loss: item.evalLossAfter }))] : [];
  return <section className="trace-card step-history" aria-labelledby="step-history-heading"><div className="trace-section-title"><div><span className="trace-kicker">真实连续训练 · 最多 12 步</span><h3 id="step-history-heading">实验已训练 {trace.experiment.steps} 步，当前查看第 {trace.step.index} 步</h3><p>「下一步」沿相同种子重放并扩展这条轨迹；梯度和 AdamW 矩估计在轨迹中连续保留。下方步骤按钮只回看，不增加训练。</p></div><button className="step-primary-button" type="button" disabled={disabled || trace.experiment.steps >= 12} onClick={onNextStep}>{disabled ? <ChevronRight size={15} /> : <Play size={14} />}{trace.experiment.steps >= 12 ? "已完成 12 步实验" : `真实训练第 ${trace.experiment.steps + 1} 步`}</button></div>
    <div className="step-chart-legend"><span><i />固定样本评估损失 · dropout 关闭</span><span><i />本步训练损失 · dropout 开启</span></div>
    <svg className="step-history-chart" viewBox="0 0 760 208" role="img" aria-label={`真实训练损失与关闭 dropout 的评估损失曲线，共 ${history.length} 步。完整数值见下方记录表。`}><title>每一步的损失。两条曲线使用同一纵轴，评估曲线包含实验开始前的第 0 点。</title>{[0, 1, 2, 3].map((tick) => { const value = min + (max - min) * tick / 3; return <g key={tick}><line x1={left} x2={right} y1={y(value)} y2={y(value)} className="step-chart-grid" /><text x={left - 8} y={y(value) + 3} textAnchor="end">{value.toFixed(2)}</text></g>; })}<polyline points={evaluation.map((item) => `${x(item.step)},${y(item.loss)}`).join(" ")} className="step-chart-eval" /><polyline points={history.map((item) => `${x(item.step)},${y(item.trainLoss)}`).join(" ")} className="step-chart-train" />{evaluation.map((item) => <g key={`eval-${item.step}`}><circle cx={x(item.step)} cy={y(item.loss)} r={item.step === trace.step.index ? 5 : 3} className="step-chart-eval-point"><title>实验步 {item.step} · eval 损失 {item.loss}</title></circle><text x={x(item.step)} y={bottom + 19} textAnchor="middle">{item.step}</text></g>)}{history.map((item) => <circle key={item.step} cx={x(item.step)} cy={y(item.trainLoss)} r={item.step === trace.step.index ? 4 : 3} className="step-chart-train-point"><title>实验步 {item.step} · train 损失 {item.trainLoss}</title></circle>)}<text x={right} y={205} textAnchor="end">实验训练步数</text></svg>
    <div className="step-history-buttons" aria-label="选择回看的实验训练步骤">{history.map((item) => <button type="button" key={item.step} disabled={disabled || item.step === trace.step.index} aria-pressed={item.step === trace.step.index} onClick={() => onInspectStep(item.step)}><span>第 {item.step} 步</span><strong>{item.trainLoss.toFixed(4)}</strong><small>{item.step === trace.step.index ? "当前查看" : "回看本步"}</small></button>)}</div>
    <div className="step-eval-comparison"><div><span>当前第 {trace.step.index} 步 · 更新前 eval 损失</span><strong>{trace.step.loss.evalBefore.toFixed(6)}</strong></div><ArrowRight size={18} /><div><span>更新后 eval 损失</span><strong>{trace.step.loss.evalAfter.toFixed(6)}</strong></div><div><span>本步变化 · after − before</span><strong className={trace.step.loss.evalAfter <= trace.step.loss.evalBefore ? "is-decrease" : "is-increase"}>{trace.step.loss.evalAfter > trace.step.loss.evalBefore ? "+" : ""}{(trace.step.loss.evalAfter - trace.step.loss.evalBefore).toFixed(6)}</strong></div></div>
    <p className="trace-note">eval 比较使用同一条样本、关闭 dropout，方便观察权重更新的影响；它不是独立验证集。训练损失包含 dropout 随机性，两者不必相等，损失也不保证每步下降。单条样本拟合不能说明通用对话能力提高。</p>
    <details className="trace-details"><summary>展开每一步的完整记录</summary><div className="step-table-scroll" tabIndex={0} role="region" aria-label="每一步训练和评估损失及更新统计"><table className="step-table"><thead><tr><th>实验步</th><th>train 损失</th><th>eval 更新前</th><th>eval 更新后</th><th>梯度范数 前 / 后</th><th>更新 L₂ 范数</th><th>max |Δθ|</th></tr></thead><tbody>{history.map((item) => <tr key={item.step} className={item.step === trace.step.index ? "is-selected" : ""}><td>{item.step}</td><td>{item.trainLoss.toFixed(6)}</td><td>{item.evalLossBefore.toFixed(6)}</td><td>{item.evalLossAfter.toFixed(6)}</td><td>{item.gradNormBefore.toExponential(4)} / {item.gradNormAfter.toExponential(4)}</td><td>{item.updateNorm.toExponential(4)}</td><td>{item.weightDeltaMax.toExponential(4)}</td></tr>)}</tbody></table></div></details>
  </section>;
}

function TrainingProvenance({ trace }: { trace: TrainingTrace }) {
  const verification = trace.step.verification;
  return <section className="trace-card trace-provenance step-provenance"><div className="trace-section-title"><div><span className="trace-kicker">来源与数值核验</span><h3>这是模型副本的一次训练实验</h3><p>读取已登记检查点，在 CPU / Float32 中创建新 AdamW 优化器。修改发生在临时内存副本，未写回检查点。</p></div><span className="trace-source"><i />{trace.source === "live-training" ? "本次实时训练" : "已保存的真实训练记录"}</span></div><dl><div><dt>基础权重已完成的训练步</dt><dd>{trace.model.label} · {trace.model.baseStep.toLocaleString("zh-CN")} 步</dd></div><div><dt>这个独立实验的训练步</dt><dd>已执行 {trace.experiment.steps} 步 · 正在查看第 {trace.step.index} 步 · AdamW t = {trace.step.optimizer.step}</dd></div><div><dt>可复现设置</dt><dd>seed {trace.experiment.seed} · train 模式 · dropout {trace.experiment.dropout} · {trace.experiment.dtype}</dd></div><div><dt>采集时间</dt><dd>{new Date(trace.capturedAt).toLocaleString("zh-CN", { hour12: false })}</dd></div><div><dt>实验问题 / 参考答案</dt><dd>「{trace.example.question}」 / 「{trace.example.answer}」</dd></div><div><dt>原始权重文件</dt><dd>{verification.sourceUnchanged ? "SHA-256 核验相同，原文件保留" : "核验发现变化"}</dd></div></dl><details className="trace-details"><summary>查看来源路径、哈希与公式核验误差</summary><dl><div><dt>检查点路径</dt><dd>{trace.model.checkpoint}</dd></div><div><dt>SHA-256</dt><dd>{trace.model.checkpointSha256}</dd></div><div><dt>忽略位置的 Logits 梯度最大值</dt><dd>{traceNumber(verification.maskedLogitGradientMax)}</dd></div><div><dt>交叉熵梯度公式最大误差</dt><dd>{traceNumber(verification.logitGradientFormulaMaxError)}</dd></div><div><dt>裁剪公式最大误差</dt><dd>{traceNumber(verification.clipMaxError)}</dd></div><div><dt>AdamW 更新公式最大误差</dt><dd>{traceNumber(verification.adamwMaxError)}</dd></div><div><dt>Δθ = after − before 最大误差</dt><dd>{traceNumber(verification.parameterDeltaMaxError)}</dd></div><div><dt>相邻步的 eval after / before 连续性误差</dt><dd>{traceNumber(verification.historyContinuityMaxError)}</dd></div></dl>{trace.notes.length > 0 && <ul className="trace-note-list">{trace.notes.map((note) => <li key={note}>{note}</li>)}</ul>}</details></section>;
}

export default function TrainingStepExplorer() {
  const { data, loading, pending, error, request, run } = useTrainingTrace();
  const [modelId, setModelId] = useState(DEFAULT_TRAINING_TRACE_REQUEST.modelId);
  const [question, setQuestion] = useState(DEFAULT_TRAINING_TRACE_REQUEST.question);
  const [answer, setAnswer] = useState(DEFAULT_TRAINING_TRACE_REQUEST.answer);
  const [learningRate, setLearningRate] = useState(String(DEFAULT_TRAINING_TRACE_REQUEST.learningRate));
  const [weightDecay, setWeightDecay] = useState(String(DEFAULT_TRAINING_TRACE_REQUEST.weightDecay));
  const [clipNorm, setClipNorm] = useState(String(DEFAULT_TRAINING_TRACE_REQUEST.clipNorm));
  const [seed, setSeed] = useState(String(DEFAULT_TRAINING_TRACE_REQUEST.seed));
  const [panel, setPanel] = useState<Panel>("responses");
  const budget = data?.model.contextLength ?? 64;
  const sequenceLength = Array.from(question).length + Array.from(answer).length + 5;
  const numbers = { learningRate: Number(learningRate), weightDecay: Number(weightDecay), clipNorm: Number(clipNorm), seed: Number(seed) };
  const changed = data !== null && (modelId !== data.request.modelId || question !== data.request.question || answer !== data.request.answer || numbers.learningRate !== data.experiment.learningRate || numbers.weightDecay !== data.experiment.weightDecay || numbers.clipNorm !== data.experiment.clipNorm || numbers.seed !== data.experiment.seed);
  const validation = !question.trim() || !answer.trim() ? "问题与参考答案都需要填写。" : sequenceLength > budget ? `完整输入共 ${sequenceLength} 个 Token，超过模型的 ${budget} Token 上限；请缩短问题或答案。输入不会自动截断。` : !learningRate || !Number.isFinite(numbers.learningRate) || numbers.learningRate < .000001 || numbers.learningRate > .01 ? "学习率需要在 0.000001 到 0.01 之间。" : !weightDecay || !Number.isFinite(numbers.weightDecay) || numbers.weightDecay < 0 || numbers.weightDecay > .1 ? "权重衰减需要在 0 到 0.1 之间。" : !clipNorm || !Number.isFinite(numbers.clipNorm) || numbers.clipNorm < .1 || numbers.clipNorm > 10 ? "梯度裁剪阈值需要在 0.1 到 10 之间。" : !seed || !Number.isInteger(numbers.seed) || numbers.seed < 0 || numbers.seed > 2147483647 ? "随机种子需要是 0 到 2147483647 之间的整数。" : null;
  const inspectDisabled = pending || changed || data?.source === "recorded-snapshot";
  function start() {
    if (pending || validation) return;
    void run({ modelId, question, answer, ...numbers, steps: 1, inspectStep: null, parameterName: null, parameterRow: null, tokenIndex: null });
  }
  function inspectionRequest(): TrainingTraceRequest | null {
    if (!data) return null;
    return { ...data.request, steps: data.experiment.steps, inspectStep: data.step.index, parameterName: data.step.selectedParameter.name, parameterRow: data.step.selectedParameter.row, tokenIndex: data.example.selectedTokenIndex };
  }
  function inspect(overrides: Partial<TrainingTraceRequest>) {
    const current = inspectionRequest();
    if (!current || inspectDisabled) return;
    void run({ ...current, ...overrides });
  }
  function nextStep() {
    if (!data || data.experiment.steps >= 12) return;
    inspect({ steps: data.experiment.steps + 1, inspectStep: null });
  }
  const selectedPosition = data?.example.positions[data.example.selectedTokenIndex];
  return <section id="training-step" className="model-trace training-step" aria-labelledby="training-step-heading">
    <div className="trace-page-heading"><div><span className="trace-kicker">从误差，到权重与回答的真实变化</span><h2 id="training-step-heading">亲手走完一次训练步</h2><p>参考答案 → 损失与反向传播 → AdamW 更新 → 再回答同一个问题。对比训练前及每一步后的真实回答与 Token 概率。</p></div><span className="trace-scope"><FlaskConical size={15} />可连续查看 1–12 步</span></div>
    <form className="step-form" onSubmit={(event) => { event.preventDefault(); start(); }}><div className="step-form__top"><label htmlFor="step-model">从哪份权重开始<select id="step-model" value={modelId} disabled={pending} onChange={(event) => setModelId(event.target.value)}>{models.map((model) => <option key={model.id} value={model.id}>{model.label}</option>)}</select></label><div className="step-form__scope"><FlaskConical size={17} /><p>从检查点副本开始，使用全新的 AdamW。实验第 1 步与基础模型已训练的步数分开记录。</p></div></div><div className="step-form__texts"><label htmlFor="step-question">问题<textarea id="step-question" rows={2} value={question} disabled={pending} onChange={(event) => setQuestion(event.target.value)} /></label><label htmlFor="step-answer">希望模型学会的参考答案<textarea id="step-answer" rows={2} value={answer} disabled={pending} onChange={(event) => setAnswer(event.target.value)} /></label></div><div className="step-form__numbers"><label htmlFor="step-learning-rate">学习率 η<input id="step-learning-rate" type="number" step="any" min={.000001} max={.01} value={learningRate} disabled={pending} onChange={(event) => setLearningRate(event.target.value)} /></label><label htmlFor="step-weight-decay">权重衰减 λ<input id="step-weight-decay" type="number" step="any" min={0} max={.1} value={weightDecay} disabled={pending} onChange={(event) => setWeightDecay(event.target.value)} /></label><label htmlFor="step-clip-norm">梯度范数上限<input id="step-clip-norm" type="number" step="any" min={.1} max={10} value={clipNorm} disabled={pending} onChange={(event) => setClipNorm(event.target.value)} /></label><label htmlFor="step-seed">随机种子<input id="step-seed" type="number" min={0} max={2147483647} value={seed} disabled={pending} onChange={(event) => setSeed(event.target.value)} /></label></div><div className="step-form__submit"><p>{sequenceLength} / {budget} 个输入 Token · 问题 {Array.from(question).length} + 答案 {Array.from(answer).length} + 模板 5<small>字符分词器 · 答案后另接真实 EOS 目标 · 只有答案和 EOS 作为目标时计入损失</small></p><button type="submit" disabled={pending || validation !== null}>{pending ? <LoaderCircle size={15} className="trace-spin" /> : <Play size={14} />}{pending ? "正在执行真实训练" : changed || !data ? "从新设置开始 · 第 1 步" : "重新从第 1 步训练"}</button></div>{validation && <p className="step-form-error" role="alert">{validation}</p>}</form>
    <p className="trace-scope-note">本实验只拟合一条短问答。每步重新前向、反向并更新临时权重，原模型文件保留。可通过阶段按钮逐项阅读已完成的同一步结果。</p>
    {error && <div className="trace-error" role="alert"><div><strong>这次训练或捕获没有完成</strong><p>{error} 表单与上次成功结果已保留。</p></div><button type="button" disabled={pending} onClick={() => { if (request) void run(request); else start(); }}><RefreshCw size={14} />重试本次请求</button></div>}
    {loading && !data && <div className="trace-loading" role="status"><LoaderCircle size={24} className="trace-spin" /><strong>正在执行第 1 步训练并捕获损失、梯度与权重</strong><p>CPU / Float32 · 真实 autograd 与 AdamW 计算</p></div>}
    {data && <>
      <div className={`trace-result-status ${changed || pending ? "trace-result-status--previous" : ""}`} role="status"><span className="trace-source"><i />{data.source === "live-training" ? "实时训练副本" : "离线真实记录"}</span><p>{pending ? `正在重放 ${request?.steps ?? 1} 步并采集第 ${request?.inspectStep ?? request?.steps ?? 1} 步；下方仍为上次成功结果。` : changed ? "表单设置已修改。下方仍是上次实验；点击「从新设置开始」后才会使用新设置。" : `「${data.example.question}」→「${data.example.answer}」 · ${data.model.label} · 实验第 ${data.step.index} / ${data.experiment.steps} 步 · 位置 ${data.example.selectedTokenIndex}「${visibleToken(selectedPosition?.inputToken ?? "")}」`}</p>{!pending && !changed && <Check size={16} />}</div>
      {data.source === "recorded-snapshot" && <div className="trace-snapshot-note">本地服务暂不可用，正在显示已捕获的默认第 1 步真实训练记录。可查看已捕获的向量、参数更新及训练前后的回答与概率；继续训练或重新采集其他 Token、参数、矩阵行需要本地服务。点击「重新从第 1 步训练」可尝试重新连接。</div>}
      <TrainingHistory trace={data} disabled={inspectDisabled} onInspectStep={(step) => inspect({ inspectStep: step })} onNextStep={nextStep} />
      <div className="step-token-picker"><div><h4>选择贯穿损失与反向传播的 Token 位置</h4><p>{inspectDisabled ? changed ? "请先使用新设置开始实验。" : pending ? "本次计算完成后可选择位置。" : "离线记录保留了当前位置，可查看已捕获的向量。" : "重新采集同一实验，训练步数保持不变。"}</p></div><div className="step-token-picker__buttons">{data.example.positions.map((item) => <button type="button" key={item.index} disabled={inspectDisabled || item.index === data.example.selectedTokenIndex} aria-pressed={item.index === data.example.selectedTokenIndex} onClick={() => inspect({ tokenIndex: item.index })} title={`位置 ${item.index}，ID ${item.inputId}，${item.supervised ? "监督" : "忽略"}`}><small>{item.index}</small><strong>{visibleToken(item.inputToken)}</strong><span className={item.supervised ? "is-supervised" : ""}>{item.supervised ? "监督" : "忽略"}</span></button>)}</div></div>
      <nav className="step-panel-tabs" aria-label="选择查看训练步的哪个阶段">{panels.map((item, index) => <button type="button" key={item.id} aria-pressed={panel === item.id} onClick={() => setPanel(item.id)}><span>{String(index + 1).padStart(2, "0")}</span><div><strong>{item.title}</strong><small>{item.description}</small></div><ChevronRight size={15} /></button>)}</nav>
      <p className="step-stage-note">当前四个阶段均已在实验第 {data.step.index} 步实际执行；切换只展开已捕获的结果。回答对比还保留第 0 步和全部已完成步骤。</p>
      {panel === "loss" && <TrainingLossPanel key={`${data.step.index}-${data.example.selectedTokenIndex}`} trace={data} disabled={inspectDisabled} onSelectToken={(tokenIndex) => inspect({ tokenIndex })} />}
      {panel === "backward" && <TrainingGradientPanel key={`${data.step.index}-${data.example.selectedTokenIndex}`} trace={data} />}
      {panel === "update" && <TrainingUpdatePanel key={`${data.step.index}-${data.step.selectedParameter.name}-${data.step.selectedParameter.row}`} trace={data} disabled={inspectDisabled} onSelectParameter={(parameterName, parameterRow) => inspect({ parameterName, parameterRow })} />}
      {panel === "responses" && <TrainingResponsesPanel key={`${data.model.id}-${data.example.question}-${data.example.answer}-${data.step.index}`} trace={data} />}
      <TrainingProvenance trace={data} />
    </>}
    {!data && !loading && !error && <div className="trace-loading"><FlaskConical size={24} /><strong>填写问题与参考答案，查看真实的一次权重更新</strong></div>}
  </section>;
}
