import { useId, useState } from "react";
import { ArrowRight, SlidersHorizontal } from "lucide-react";
import type { TrainingTrace } from "../lib/training-trace-types";
import TraceVectorInspector, { traceNumber } from "./TraceVectorInspector";

interface TrainingUpdatePanelProps {
  trace: TrainingTrace;
  disabled: boolean;
  onSelectParameter: (name: string, row: number | null) => void;
}

const vectorChoices = [
  { id: "before", label: "更新前 θ" },
  { id: "gradRaw", label: "原始梯度 g" },
  { id: "gradClipped", label: "裁剪后 g′" },
  { id: "delta", label: "真实变化 Δθ" },
  { id: "after", label: "更新后 θ′" },
] as const;
type VectorChoice = typeof vectorChoices[number]["id"];

export default function TrainingUpdatePanel({ trace, disabled, onSelectParameter }: TrainingUpdatePanelProps) {
  const parameter = trace.step.selectedParameter;
  const optimizer = trace.step.optimizer;
  const [rowText, setRowText] = useState(String(parameter.row ?? 0));
  const [dimension, setDimension] = useState(0);
  const [vector, setVector] = useState<VectorChoice>("delta");
  const selectorId = useId();
  const rowId = useId();
  const dimensionId = useId();
  const index = Math.min(parameter.before.length - 1, Math.max(0, dimension));
  const value = (values: number[]) => traceNumber(values[index] ?? 0);
  const rowCount = parameter.shape.length > 1 ? parameter.shape[0] ?? 1 : 1;
  const requestedRow = Number(rowText);
  const rowValid = rowText.trim() !== "" && Number.isInteger(requestedRow) && requestedRow >= 0 && requestedRow < rowCount;
  const currentSummary = trace.step.parameters.find((item) => item.name === parameter.name);
  const rowLabel = parameter.row === null ? "完整一维参数" : `第 ${parameter.row} 行`;
  const selectedVector = vectorChoices.find((item) => item.id === vector) ?? vectorChoices[3];
  function selectParameter(name: string) {
    const next = trace.step.parameters.find((item) => item.name === name);
    if (next) onSelectParameter(name, next.shape.length > 1 ? 0 : null);
  }
  function selectDimension(text: string) {
    const parsed = Number(text);
    if (Number.isInteger(parsed)) setDimension(Math.min(parameter.before.length - 1, Math.max(0, parsed)));
  }
  return <section className="trace-card step-update" aria-labelledby="step-update-heading">
    <div className="trace-section-title"><div><span className="trace-kicker">03 / CLIP GRADIENTS + ADAMW</span><h3 id="step-update-heading">先裁剪参数梯度，再由 AdamW 更新权重</h3><p>本步 backward() 为所有可训练参数生成梯度。全局范数裁剪统一缩放这些 .grad，随后 AdamW 使用一、二阶矩以及权重衰减计算更新。</p></div><SlidersHorizontal size={22} /></div>
    <div className="step-clip-flow"><div><span>裁剪前全局梯度 L₂ 范数</span><strong>{optimizer.globalNormBefore.toFixed(6)}</strong></div><ArrowRight size={18} /><div><span>实际统一缩放系数</span><strong>{traceNumber(optimizer.clipFactor)}</strong><small>阈值 {optimizer.clipNorm} · 不超过 1</small></div><ArrowRight size={18} /><div><span>裁剪后全局梯度 L₂ 范数</span><strong>{optimizer.globalNormAfter.toFixed(6)}</strong></div></div>
    <p className="trace-note">裁剪作用于所有参数梯度的合并范数，所选 Token 的激活梯度保持为裁剪前值。AdamW 会根据历史矩估计重新缩放，因此权重变化幅度并不与裁剪系数成正比。</p>
    <div className="step-parameter-controls"><label htmlFor={selectorId}>选择真实模型参数<select id={selectorId} value={parameter.name} disabled={disabled} onChange={(event) => selectParameter(event.target.value)}>{trace.step.parameters.map((item) => <option key={item.name} value={item.name}>{item.name} [{item.shape.join(", ")}]</option>)}</select></label><form onSubmit={(event) => { event.preventDefault(); if (!disabled && rowValid && parameter.row !== null) onSelectParameter(parameter.name, requestedRow); }}><label htmlFor={rowId}>矩阵行索引<input id={rowId} type="number" min={0} max={rowCount - 1} value={rowText} disabled={disabled || parameter.row === null} aria-invalid={!rowValid} onChange={(event) => setRowText(event.target.value)} /></label><button type="submit" disabled={disabled || parameter.row === null || !rowValid || requestedRow === parameter.row}>查看这一行</button></form></div>
    <div className="step-parameter-identity"><code>{parameter.name}</code><span>[{parameter.shape.join(", ")}] · {rowLabel} · 本行 {parameter.before.length} 个元素</span><span>本参数 weight_decay = {parameter.weightDecay}{parameter.shape.length === 1 ? " · 一维参数使用 no_decay 组" : parameter.weightDecay === 0 ? " · 本实验衰减设为 0" : ""}</span></div>
    {trace.model.tiedEmbeddings && (parameter.name.includes("token_embedding") || parameter.name.includes("token_embed")) && <p className="step-info-note">此矩阵也作为输出头使用。它的参数梯度汇总输入查表和输出分类的贡献；并非只有输入中出现的 Token 行才会收到梯度。</p>}
    {currentSummary && <div className="step-metrics"><div><span>整项参数的原始 / 裁剪后梯度范数</span><strong className="step-compact-number">{currentSummary.gradNormRaw.toExponential(4)} / {currentSummary.gradNormClipped.toExponential(4)}</strong><small>覆盖该参数全部元素</small></div><div><span>真实权重变化 Δθ 的 L₂ 范数</span><strong>{currentSummary.deltaNorm.toExponential(5)}</strong><small>max |Δθ| = {currentSummary.maxAbsDelta.toExponential(4)}</small></div><div><span>Float32 实际发生变化的元素</span><strong className="step-compact-number">{currentSummary.changedElements.toLocaleString("zh-CN")} / {currentSummary.elements.toLocaleString("zh-CN")}</strong><small>以更新前后的实际值逐项比较</small></div></div>}
    <div className="step-vector-tabs" aria-label="选择查看参数行的向量">{vectorChoices.map((item) => <button key={item.id} type="button" aria-pressed={vector === item.id} onClick={() => setVector(item.id)}>{item.label}</button>)}</div>
    <TraceVectorInspector key={`${parameter.name}-${parameter.row}-${vector}`} values={parameter[vector]} label={`${parameter.name} · ${rowLabel} · ${selectedVector.label}`} formula={vector === "delta" ? "Δθ = θ_after − θ_before" : `${vector}[${parameter.row === null ? ":" : `${parameter.row}, :`}]`} description="每一格是真实参数行中的一个维度，完整数值可展开；选择参数或行会重放同一个实验，只改变捕获对象，不增加训练步数。" />
    <section className="step-adamw" aria-labelledby="step-adamw-heading"><div className="trace-section-title"><div><h4 id="step-adamw-heading">把一个权重的 AdamW 更新逐项展开</h4><p>优化器已累计到实验第 {optimizer.step} 步。矩估计跨实验内的连续步骤保留；原检查点中的历史优化器状态不参与这次实验。</p></div><span className="trace-shape">{rowLabel}</span></div>
      <div className="step-dimension-control"><label htmlFor={dimensionId}>权重维度<input id={dimensionId} type="number" min={0} max={parameter.before.length - 1} value={index} onChange={(event) => selectDimension(event.target.value)} /></label><input type="range" min={0} max={parameter.before.length - 1} value={index} aria-label="选择 AdamW 核对的权重维度" onChange={(event) => selectDimension(event.target.value)} /><code>{parameter.name}{parameter.row === null ? `[${index}]` : `[${parameter.row}, ${index}]`}</code></div>
      <div className="step-adamw-settings"><span>η = {optimizer.learningRate}</span><span>β₁ = {optimizer.beta1}</span><span>β₂ = {optimizer.beta2}</span><span>ε = {optimizer.epsilon}</span><span>λ = {parameter.weightDecay}</span><span>t = {optimizer.step}</span></div>
      <ol className="step-adamw-steps"><li><div><span>① 梯度裁剪</span><code>g′ = g × clip_factor</code></div><dl><div><dt>原始 g</dt><dd>{value(parameter.gradRaw)}</dd></div><div><dt>实际裁剪后 g′</dt><dd>{value(parameter.gradClipped)}</dd></div></dl></li><li><div><span>② 更新一阶与二阶矩</span><code>mₜ = β₁mₜ₋₁ + (1−β₁)g′</code><code>vₜ = β₂vₜ₋₁ + (1−β₂)(g′)²</code></div><dl><div><dt>之前 mₜ₋₁ / vₜ₋₁</dt><dd>{value(parameter.moment1Before)}<br />{value(parameter.moment2Before)}</dd></div><div><dt>之后 mₜ / vₜ</dt><dd>{value(parameter.moment1After)}<br />{value(parameter.moment2After)}</dd></div></dl></li><li><div><span>③ 偏差修正</span><code>m̂ₜ = mₜ / (1−β₁ᵗ)</code><code>v̂ₜ = vₜ / (1−β₂ᵗ)</code></div><dl><div><dt>m̂ₜ</dt><dd>{value(parameter.biasCorrectedMoment1)}</dd></div><div><dt>v̂ₜ</dt><dd>{value(parameter.biasCorrectedMoment2)}</dd></div></dl></li><li><div><span>④ 分开计算两项变化</span><code>Δ_decay = −ηλθ_before</code><code>Δ_adaptive = −ηm̂ₜ / (√v̂ₜ + ε)</code></div><dl><div><dt>解耦权重衰减 Δ_decay</dt><dd>{value(parameter.decayDelta)}</dd></div><div><dt>自适应梯度更新 Δ_adaptive</dt><dd>{value(parameter.adaptiveDelta)}</dd></div></dl></li><li><div><span>⑤ 得到新权重</span><code>θ_after = θ_before + Δ_decay + Δ_adaptive</code></div><dl><div><dt>更新前 θ_before</dt><dd>{value(parameter.before)}</dd></div><div><dt>公式重建 θ_after</dt><dd>{value(parameter.reconstructedAfter)}</dd></div><div><dt>实际新权重 θ_after</dt><dd>{value(parameter.after)}</dd></div><div><dt>实际变化 Δθ</dt><dd>{value(parameter.delta)}</dd></div></dl></li></ol>
      <p className="trace-note">使用 CPU / Float32 实际执行 torch.optim.AdamW；浮点运算次序会产生微小舍入差异。整项参数的更新公式重建最大误差为 {traceNumber(trace.step.verification.adamwMaxError)}。</p>
    </section>
    <details className="trace-details step-parameter-table"><summary>展开全部 {trace.step.parameters.length} 项参数的梯度和权重变化</summary><p className="trace-note">点击名称可选择该项并查看完整行；统计覆盖整个参数张量，矩阵默认从第 0 行开始。</p><div className="step-table-scroll" tabIndex={0} role="region" aria-label="模型全部参数更新统计"><table className="step-table"><thead><tr><th>参数 / 形状</th><th>原始梯度范数</th><th>裁剪后范数</th><th>Δθ 范数</th><th>变化元素 / 总数</th><th>衰减 λ</th></tr></thead><tbody>{trace.step.parameters.map((item) => <tr key={item.name} className={item.name === parameter.name ? "is-selected" : ""}><td><button type="button" disabled={disabled} onClick={() => selectParameter(item.name)}><code>{item.name}</code><small>[{item.shape.join(", ")}]</small></button></td><td>{item.gradNormRaw.toExponential(4)}</td><td>{item.gradNormClipped.toExponential(4)}</td><td>{item.deltaNorm.toExponential(4)}</td><td>{item.changedElements.toLocaleString("zh-CN")} / {item.elements.toLocaleString("zh-CN")}</td><td>{item.weightDecay}</td></tr>)}</tbody></table></div></details>
  </section>;
}
