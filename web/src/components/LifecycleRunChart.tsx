import { useState } from "react";
import type { LifecycleRun } from "../lib/lifecycle-types";

const formatLoss = (value: number | null) => value === null ? "未记录" : value.toFixed(4);

export default function LifecycleRunChart({ run }: { run: LifecycleRun }) {
  const [metric, setMetric] = useState<"validation" | "training">("validation");
  const [inspectedStep, setInspectedStep] = useState<number | null>(null);
  const points: { step: number; loss: number }[] = metric === "validation" ? run.validation : run.training;
  const width = 720;
  const height = 240;
  const padding = { left: 48, right: 22, top: 23, bottom: 32 };
  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;
  const maxStep = Math.max(run.maxSteps, run.step, ...points.map((point) => point.step), 1);
  const maxLoss = Math.max(...points.map((point) => point.loss), 0.1) * 1.12;
  const x = (step: number) => padding.left + (step / maxStep) * plotWidth;
  const y = (loss: number) => padding.top + plotHeight * (1 - loss / maxLoss);
  const path = points.map((point, index) => `${index === 0 ? "M" : "L"}${x(point.step).toFixed(2)},${y(point.loss).toFixed(2)}`).join(" ");
  const preferredStep = inspectedStep ?? run.bestStep ?? run.step;
  const selected = points.reduce<(typeof points)[number] | undefined>((closest, point) =>
    !closest || Math.abs(point.step - preferredStep) < Math.abs(closest.step - preferredStep) ? point : closest, undefined);

  return <div className="lifecycle-chart">
    <div className="lifecycle-chart__toolbar">
      <div className="lifecycle-segmented" aria-label="曲线指标">
        <button type="button" aria-pressed={metric === "validation"} onClick={() => { setMetric("validation"); setInspectedStep(null); }}>开发验证 Loss</button>
        <button type="button" aria-pressed={metric === "training"} onClick={() => { setMetric("training"); setInspectedStep(null); }}>训练批次 Loss</button>
      </div>
      <span>{run.weighting === "example" ? "每条回答均权" : run.kind === "sft" ? "回答 token 均权" : "文本 token 均权"} · 越低越好</span>
    </div>
    {points.length > 0 ? <>
      <svg className="lifecycle-chart__svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${run.title}的${metric === "validation" ? "开发验证" : "训练批次"}损失曲线，共 ${points.length} 个记录点`}
        onPointerMove={(event) => {
          const rect = event.currentTarget.getBoundingClientRect();
          const position = ((event.clientX - rect.left) / rect.width) * width;
          setInspectedStep(Math.max(0, Math.min(maxStep, ((position - padding.left) / plotWidth) * maxStep)));
        }}>
        {[0, 0.25, 0.5, 0.75, 1].map((fraction) => <g key={fraction}>
          <line x1={padding.left} x2={width - padding.right} y1={y(maxLoss * fraction)} y2={y(maxLoss * fraction)} className="lifecycle-chart__grid" />
          <text x={padding.left - 9} y={y(maxLoss * fraction) + 4} textAnchor="end">{(maxLoss * fraction).toFixed(2)}</text>
        </g>)}
        {[0, 0.25, 0.5, 0.75, 1].map((fraction) => <text key={fraction} x={x(maxStep * fraction)} y={height - 9} textAnchor="middle">{Math.round(maxStep * fraction).toLocaleString("zh-CN")}</text>)}
        {run.bestStep !== null && <line x1={x(run.bestStep)} x2={x(run.bestStep)} y1={padding.top} y2={height - padding.bottom} className="lifecycle-chart__best" />}
        <path d={path} fill="none" className={`lifecycle-chart__line lifecycle-chart__line--${metric}`} />
        {points.length <= 25 && points.map((point) => <circle key={point.step} cx={x(point.step)} cy={y(point.loss)} r={3} className="lifecycle-chart__point" />)}
        {selected && <g>
          <line x1={x(selected.step)} x2={x(selected.step)} y1={padding.top} y2={height - padding.bottom} className="lifecycle-chart__cursor" />
          <circle cx={x(selected.step)} cy={y(selected.loss)} r={5} className="lifecycle-chart__selected" />
        </g>}
      </svg>
      <div className="lifecycle-chart__readout" aria-live="polite">
        <span>第 <strong>{selected?.step.toLocaleString("zh-CN")}</strong> 步</span>
        <span>Loss <strong>{formatLoss(selected?.loss ?? null)}</strong></span>
        {selected?.step === run.bestStep && <span className="lifecycle-tag">best · 验证集选出</span>}
        {selected?.step === run.step && <span className="lifecycle-tag lifecycle-tag--neutral">最后记录</span>}
      </div>
      <label className="lifecycle-chart__range">逐点查看曲线
        <input type="range" min={0} max={Math.max(points.length - 1, 0)} step={1}
          value={selected ? points.indexOf(selected) : 0} disabled={points.length < 2}
          aria-label={`${run.title}曲线记录点`} aria-valuetext={selected ? `第 ${selected.step} 步，Loss ${formatLoss(selected.loss)}` : "无记录"}
          onChange={(event) => setInspectedStep(points[Number(event.target.value)]?.step ?? null)} />
      </label>
    </> : <div className="lifecycle-empty">此轮没有可读取的{metric === "validation" ? "验证" : "训练"}曲线记录。</div>}
    <p className="lifecycle-footnote">横轴为本轮训练步数；虚线标记验证集选出的 best。训练曲线是批次损失，验证曲线来自开发集；两者分开查看。不同轮次的数据和损失权重可能不同，不能直接以数值比较能力。</p>
  </div>;
}
