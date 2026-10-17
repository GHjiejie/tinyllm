import { useId, useState } from "react";
import { ArrowRight, MessageSquareText } from "lucide-react";
import type { TrainingOutcomeSnapshot, TrainingTokenPrediction, TrainingTrace } from "../lib/training-trace-types";
import { traceNumber, visibleToken } from "./TraceVectorInspector";
import { generationPrefixIds, referenceTopRank, responseBody } from "./training-response-utils";
import "./TrainingResponsesPanel.css";

function probabilityPercent(value: number) { return `${(value * 100).toPrecision(6)}%`; }
function stepLabel(step: number) { return step === 0 ? "训练前 · 第 0 步" : `第 ${step} 步更新后`; }
function stopLabel(snapshot: TrainingOutcomeSnapshot) {
  return snapshot.generation.stopReason === "eos" ? "生成 EOS，已停止" : "达到 24 个新 Token 上限";
}
function tokenColor(probability: number) { return `rgba(116, 156, 82, ${.07 + .45 * probability})`; }
function referenceRank(reference: TrainingOutcomeSnapshot["reference"][number]) {
  const rank = referenceTopRank(reference);
  return rank === null ? "前 5 以外" : `第 ${rank} 名`;
}

function ProbabilityCell({ value }: { value: number }) {
  return <span className="step-response-probability"><i style={{ width: `${value * 100}%` }} /><code>{traceNumber(value)}</code><small>{probabilityPercent(value)}</small></span>;
}

function TopTokens({ tokens, vocabularySize, selectedId, label }: { tokens: TrainingTokenPrediction[]; vocabularySize: number; selectedId: number; label: string }) {
  const remaining = Math.max(0, 1 - tokens.reduce((sum, token) => sum + token.probability, 0));
  return <div className="step-response-top"><h4>{label}</h4><p>前 5 类保留原始概率，没有重新归一化。</p><div className="step-response-candidates">{tokens.map((token, index) => <div key={token.id} className={token.id === selectedId ? "is-target" : ""}><span className="step-response-rank">{index + 1}</span><strong>{visibleToken(token.token)}</strong><small>ID {token.id}</small><ProbabilityCell value={token.probability} /></div>)}</div><span className="step-response-remaining">其余 {vocabularySize - tokens.length} 类合计 p = {traceNumber(remaining)}</span></div>;
}

function GenerationCard({ snapshot, trace, label }: { snapshot: TrainingOutcomeSnapshot; trace: TrainingTrace; label: string }) {
  const [selectedToken, setSelectedToken] = useState(0);
  const tokenIndex = Math.min(selectedToken, Math.max(0, snapshot.generation.tokens.length - 1));
  const token = snapshot.generation.tokens[tokenIndex];
  const promptLength = Array.from(trace.example.prompt).length;
  const promptIds = trace.example.inputIds.slice(0, promptLength);
  const prefixIds = generationPrefixIds(promptIds, snapshot.generation, tokenIndex);
  const body = responseBody(snapshot.generation);
  const directEos = !body && snapshot.generation.stopReason === "eos";
  return <article className="step-response-generation"><div className="step-response-generation__heading"><div><span>{label}</span><h4>{stepLabel(snapshot.step)}</h4></div><span className={`step-response-stop ${snapshot.generation.stopReason === "eos" ? "is-eos" : ""}`}>{stopLabel(snapshot)}</span></div>
    <pre className={`step-response-answer ${!body ? "is-empty" : ""}`}>{body || (directEos ? "（未生成正文，直接输出 EOS）" : "（未生成可见正文）")}</pre>
    <p className="step-response-answer-note">{snapshot.generation.tokens.length} 个生成 Token{snapshot.generation.stopReason === "eos" ? "，含最后的 EOS；正文只隐藏该结束符" : "，未生成 EOS"} · eval 损失 {snapshot.evalLoss.toFixed(6)}</p>
    <div className="step-response-generated-tokens" aria-label={`${stepLabel(snapshot.step)}的每个生成 Token 与原始概率`}>{snapshot.generation.tokens.map((item) => <button type="button" key={item.index} aria-pressed={item.index === tokenIndex} aria-label={`生成位置 ${item.index}，${visibleToken(item.token)}，ID ${item.id}，模型概率 ${traceNumber(item.probability)}`} style={{ backgroundColor: tokenColor(item.probability) }} onClick={() => setSelectedToken(item.index)}><small>生成位置 {item.index}</small><strong>{visibleToken(item.token)}</strong><code>p {traceNumber(item.probability)}</code><span>ID {item.id}</span></button>)}</div>
    {token && <div className="step-response-generated-detail"><h4>生成位置 {token.index}「{visibleToken(token.token)}」</h4><dl className="step-response-token-facts"><div><dt>全词表 Softmax 原始 p</dt><dd>{traceNumber(token.probability)}<small>{probabilityPercent(token.probability)}</small></dd></div><div><dt>原始 log p</dt><dd>{traceNumber(token.logProbability)}</dd></div><div><dt>本次实际上下文长度</dt><dd>{token.contextLength} Token</dd></div><div><dt>滑窗丢弃的最早前缀</dt><dd>{token.droppedContextTokens} Token</dd></div></dl><div className="step-response-prefix"><span>预测它时，实际保留的输入 Token 前缀</span><pre>{prefixIds.map((id) => trace.example.vocabulary[id] ?? "").join("")}</pre><small>角色模板 + 本版本此前自己生成的 Token{token.droppedContextTokens > 0 ? `；已从左侧移出 ${token.droppedContextTokens} 个 Token` : "；尚未触发滑窗"}。当前选中的 Token 尚未放入此前缀。</small><details><summary>核对实际前缀 ID 序列</summary><code>[{prefixIds.join(", ")}]</code></details></div><TopTokens tokens={token.topTokens} vocabularySize={trace.model.vocabSize} selectedId={token.id} label="在这个前缀下，模型最倾向的 5 个 Token" /></div>}
  </article>;
}

function ReferenceProbabilityHistory({ snapshots, referenceIndex, beforeStep, afterStep }: { snapshots: TrainingOutcomeSnapshot[]; referenceIndex: number; beforeStep: number; afterStep: number }) {
  const history = snapshots.map((snapshot) => ({ step: snapshot.step, reference: snapshot.reference[referenceIndex] })).filter((item): item is { step: number; reference: TrainingOutcomeSnapshot["reference"][number] } => item.reference !== undefined);
  const count = Math.max(1, (snapshots.at(-1)?.step ?? 1));
  const x = (step: number) => 49 + step / count * 638;
  const y = (probability: number) => 174 - probability * 148;
  const target = history[0]?.reference;
  if (!target) return null;
  return <section className="step-response-probability-history" aria-labelledby="step-response-history-heading"><div className="trace-section-title"><div><h4 id="step-response-history-heading">同一个参考前缀下，「{visibleToken(target.targetToken)}」的概率怎样变化？</h4><p>参考 Token {referenceIndex} · ID {target.targetId} · 纵轴固定 0–100%，步骤 0 为训练前。每个点都使用相同目标与相同输入前缀。</p></div></div>
    <div className="step-response-chart-scroll" tabIndex={0} role="region" aria-label="参考 Token 跨训练步骤概率曲线，可横向滚动"><svg viewBox="0 0 720 211" className="step-response-probability-chart" role="img" aria-label={`参考 Token ${visibleToken(target.targetToken)} 在实验 0 到 ${count} 步的同前缀条件概率。完整数值在下方表格。`}><title>固定参考前缀概率曲线，纵轴为同一绝对概率尺度</title>{[0, .25, .5, .75, 1].map((value) => <g key={value}><line x1={49} x2={687} y1={y(value)} y2={y(value)} className="step-response-chart-grid" /><text x={40} y={y(value) + 3} textAnchor="end">{Math.round(value * 100)}%</text></g>)}<polyline points={history.map((item) => `${x(item.step)},${y(item.reference.probability)}`).join(" ")} className="step-response-chart-line" />{history.map((item) => <g key={item.step}><circle cx={x(item.step)} cy={y(item.reference.probability)} r={item.step === afterStep || item.step === beforeStep ? 5 : 3.5} className={item.step === afterStep ? "step-response-chart-after" : item.step === beforeStep ? "step-response-chart-before" : "step-response-chart-point"}><title>第 {item.step} 步，p = {traceNumber(item.reference.probability)}</title></circle><text x={x(item.step)} y={195} textAnchor="middle">{item.step}</text></g>)}<text x={687} y={210} textAnchor="end">实验训练步数</text></svg></div>
    <div className="step-response-chart-legend"><span><i />选中的对比起点 · 第 {beforeStep} 步</span><span><i />选中的更新后 · 第 {afterStep} 步</span></div>
    <details className="trace-details"><summary>展开这个参考 Token 在每一步的完整概率</summary><div className="step-table-scroll" tabIndex={0} role="region" aria-label="所选参考 Token 每一步的概率与NLL"><table className="step-table"><thead><tr><th>实验步</th><th>同一目标的 p</th><th>NLL = −ln p</th><th>在前 5 中的排名</th></tr></thead><tbody>{history.map((item) => <tr key={item.step} className={item.step === afterStep ? "is-selected" : ""}><td>{item.step}</td><td>{traceNumber(item.reference.probability)}</td><td>{traceNumber(item.reference.nll)}</td><td>{referenceRank(item.reference)}</td></tr>)}</tbody></table></div></details>
  </section>;
}

function ReferenceComparison({ trace, before, after, selectedReference, onSelectReference }: { trace: TrainingTrace; before: TrainingOutcomeSnapshot; after: TrainingOutcomeSnapshot; selectedReference: number; onSelectReference: (index: number) => void }) {
  const selectorId = useId();
  const selectedAfter = after.reference[selectedReference];
  const selectedBefore = before.reference[selectedReference];
  if (!selectedBefore || !selectedAfter) return null;
  const prefixIds = trace.example.inputIds.slice(0, selectedAfter.position + 1);
  return <section className="step-response-reference" aria-labelledby="step-response-reference-heading"><div className="trace-section-title"><div><span className="trace-kicker">固定参考前缀 / TEACHER FORCING</span><h3 id="step-response-reference-heading">要准确比较概率，先把每个 Token 的上下文固定</h3><p>每一步都输入同样的问题和参考答案的前缀，测量下一个参考 Token 的原始概率。它与上面由模型自己接着写的自由生成是两种观察方式。</p></div><label className="step-response-reference-select" htmlFor={selectorId}>选择参考目标 Token<select id={selectorId} value={selectedReference} onChange={(event) => onSelectReference(Number(event.target.value))}>{after.reference.map((item) => <option key={item.index} value={item.index}>目标 {item.index} · {visibleToken(item.targetToken)} · ID {item.targetId}</option>)}</select></label></div>
    <div className="step-response-reference-legend"><span>每格绿色浓度表示原始 p · 同一 0–1 尺度</span><i /><span>0</span><b /><span>1</span><small>变化 = 更新后 p − 对比起点 p，单位为百分点</small></div>
    <div className="step-table-scroll step-response-reference-table" tabIndex={0} role="region" aria-label="相同参考前缀下每个目标Token的训练前后概率"><table className="step-table"><thead><tr><th>参考位置 / Token</th><th>目标 ID</th><th>第 {before.step} 步 · p</th><th>第 {after.step} 步 · p</th><th>变化 · 百分点</th><th>前 5 内排名 · 前 → 后</th><th>NLL · 前 → 后</th></tr></thead><tbody>{after.reference.map((item) => { const previous = before.reference[item.index]; if (!previous) return null; const delta = item.probability - previous.probability; return <tr key={item.index} className={item.index === selectedReference ? "is-selected" : ""}><td><button type="button" aria-pressed={item.index === selectedReference} onClick={() => onSelectReference(item.index)}><small>目标 {item.index} · Logits 位置 {item.position}</small><strong>{visibleToken(item.targetToken)}</strong>{item.targetToken === "<eos>" && <span>结束符</span>}</button></td><td>{item.targetId}</td><td style={{ backgroundColor: tokenColor(previous.probability) }}><ProbabilityCell value={previous.probability} /></td><td style={{ backgroundColor: tokenColor(item.probability) }}><ProbabilityCell value={item.probability} /></td><td className={delta > 0 ? "is-probability-up" : delta < 0 ? "is-probability-down" : ""}>{delta > 0 ? "+" : ""}{traceNumber(delta * 100)}</td><td>{referenceRank(previous)} → {referenceRank(item)}</td><td>{traceNumber(previous.nll)}<br />→ {traceNumber(item.nll)}</td></tr>; })}</tbody></table></div>
    <p className="trace-note">「前 5 以外」表示目标未出现在捕获的前 5 类中，未推断它在完整词表中的名次。表中的目标答案参与了训练；概率升高反映对这条样本的拟合，不代表回答其他问题更准确。</p>
    <div className="step-response-fixed-prefix"><span>目标 {selectedAfter.index}「{visibleToken(selectedAfter.targetToken)}」· 两版权重共用的实际输入前缀</span><pre>{prefixIds.map((id) => trace.example.vocabulary[id] ?? "").join("")}</pre><code>前缀 IDs [{prefixIds.join(", ")}]</code><small>输入截至 Logits 位置 {selectedAfter.position}；目标 Token 本身尚未放入这个前缀。此前的参考答案 Token 由数据提供，模型不必先自行生成它们。</small></div>
    <ReferenceProbabilityHistory snapshots={trace.outcomes.snapshots} referenceIndex={selectedReference} beforeStep={before.step} afterStep={after.step} />
    <details className="trace-details step-response-reference-top"><summary>查看同一参考前缀在两版权重下的前 5 类原始概率</summary><div><TopTokens tokens={selectedBefore.topTokens} vocabularySize={trace.model.vocabSize} selectedId={selectedBefore.targetId} label={`第 ${before.step} 步 · 参考目标「${visibleToken(selectedBefore.targetToken)}」`} /><TopTokens tokens={selectedAfter.topTokens} vocabularySize={trace.model.vocabSize} selectedId={selectedAfter.targetId} label={`第 ${after.step} 步 · 参考目标「${visibleToken(selectedAfter.targetToken)}」`} /></div></details>
  </section>;
}

export default function TrainingResponsesPanel({ trace }: { trace: TrainingTrace }) {
  const snapshots = trace.outcomes.snapshots;
  const [selectedStep, setSelectedStep] = useState(trace.step.index);
  const [baseline, setBaseline] = useState(false);
  const [selectedReference, setSelectedReference] = useState(0);
  const stepId = useId();
  const comparisonId = useId();
  const after = snapshots.find((snapshot) => snapshot.step === selectedStep) ?? snapshots.at(-1);
  const beforeStep = baseline ? 0 : Math.max(0, (after?.step ?? 1) - 1);
  const before = snapshots.find((snapshot) => snapshot.step === beforeStep) ?? snapshots[0];
  if (!before || !after) return null;
  const referenceIndex = Math.min(selectedReference, Math.max(0, after.reference.length - 1));
  return <section className="trace-card step-responses" aria-labelledby="step-responses-heading"><div className="trace-section-title"><div><span className="trace-kicker">04 / ANSWERS + TOKEN PROBABILITIES</span><h3 id="step-responses-heading">权重更新以后，这个问题会怎样回答？</h3><p>训练前及每步更新后，用各自当时的真实权重重新回答同一个问题，并另外测量固定参考前缀下的 Token 概率。</p></div><MessageSquareText size={22} /></div>
    <div className="step-response-question"><div><span>同一个问题</span><pre>{trace.example.question}</pre></div><ArrowRight size={16} /><div><span>参与训练的参考答案</span><pre>{trace.example.answer}<mark>〈EOS〉</mark></pre><small>这是训练目标，不是模型已经答对的证据。</small></div></div>
    <div className="step-response-settings"><span>CPU / Float32 · dropout 关闭</span><span>Greedy · 最多 {trace.outcomes.settings.maxNewTokens} 个新 Token</span><span>temperature = 1 · 无 top-k / top-p 截断</span><span>滑动上下文 · 不使用 KV cache</span></div>
    <div className="step-response-timeline-heading"><h4>从训练前到每一步的真实回答</h4><p>本面板的步骤选择只浏览已捕获结果，不提交请求，不增加训练步数。</p></div>
    <div className="step-response-timeline" aria-label="选择查看训练前或各步更新后的回答">{snapshots.map((snapshot) => { const body = responseBody(snapshot.generation); return <button type="button" key={snapshot.step} aria-pressed={snapshot.step === after.step} onClick={() => setSelectedStep(snapshot.step)}><span>{snapshot.step === 0 ? "训练前 · 第 0 步" : `第 ${snapshot.step} 步更新后`}</span><span className={`step-response-timeline__answer ${!body ? "is-empty" : ""}`}>{body || (snapshot.generation.stopReason === "eos" ? "（直接 EOS）" : "（空正文）")}</span><small>{snapshot.generation.stopReason === "eos" ? "EOS 停止" : "达到 Token 上限"} · {snapshot.generation.tokens.length} Token</small></button>; })}</div>
    <div className="step-response-compare-controls"><label htmlFor={stepId}>查看更新后的实验步<select id={stepId} value={after.step} onChange={(event) => setSelectedStep(Number(event.target.value))}>{snapshots.map((snapshot) => <option key={snapshot.step} value={snapshot.step}>{stepLabel(snapshot.step)}</option>)}</select></label><fieldset><legend>与哪版权重对比</legend><label><input type="radio" name={comparisonId} checked={!baseline} onChange={() => setBaseline(false)} />前一步 · 第 {Math.max(0, after.step - 1)} 步</label><label><input type="radio" name={comparisonId} checked={baseline} onChange={() => setBaseline(true)} />训练前 · 第 0 步</label></fieldset></div>
    {after.step === 0 && <p className="step-response-baseline-note" role="status">当前选择训练前的第 0 步。两侧都是同一个未更新的基线，概率差为 0；选择第 1 步或后续步骤可查看更新后的变化。</p>}
    <section className="step-response-free" aria-labelledby="step-response-free-heading"><div className="trace-section-title"><div><span className="trace-kicker">自由生成 / AUTOREGRESSIVE GENERATION</span><h3 id="step-response-free-heading">先看模型自己会写什么，再看每个 Token 的概率</h3><p>每次都从同一个问题模板出发，之后把本版本刚生成的 Token 接回前缀。正文按原输出保留特殊 Token，只把终止 EOS 单独标出。</p></div></div><div className="step-response-color-legend"><span>Token 背景越深，模型原始 p 越大</span><i /><span>0</span><b /><span>1</span></div>
      <div className="step-response-generation-grid"><GenerationCard key={`before-${before.step}`} snapshot={before} trace={trace} label="对比起点" /><GenerationCard key={`after-${after.step}`} snapshot={after} trace={trace} label="选中步骤" /></div>
      <p className="step-response-conditioning-note">这里的 p 是模型在该 Token 自己的输入前缀下、全词表 Softmax 的原始值。Greedy 确定性地选择概率最大的类别，不按 p 随机抽样；两侧一旦写出不同前缀，后续 p 的条件也不同，不能把它们直接相减解释成同条件概率变化。下方固定参考前缀用于准确对齐比较。</p>
    </section>
    <ReferenceComparison trace={trace} before={before} after={after} selectedReference={referenceIndex} onSelectReference={setSelectedReference} />
  </section>;
}
