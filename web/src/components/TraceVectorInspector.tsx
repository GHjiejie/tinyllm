import { useId, useState } from "react";

export function traceNumber(value: number) {
  return value.toPrecision(9);
}

export function visibleToken(token: string) {
  if (token === "\n") return "↵";
  if (token === " ") return "␠";
  if (token === "\t") return "⇥";
  return token;
}

export default function TraceVectorInspector({ values, label, formula, description }: { values: number[]; label: string; formula: string; description?: string }) {
  const [selectedDimension, setSelectedDimension] = useState(0);
  const dimensionId = useId();
  const dimension = Math.min(selectedDimension, Math.max(0, values.length - 1));
  const magnitude = Math.max(...values.map(Math.abs), 0.00000001);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  function selectDimension(value: string) {
    const parsed = Number(value);
    if (Number.isInteger(parsed)) setSelectedDimension(Math.min(values.length - 1, Math.max(0, parsed)));
  }
  return <div className="trace-vector">
    <div className="trace-vector__heading"><div><strong>{label}</strong><code>{formula}</code></div><span className="trace-shape">[{values.length}]</span></div>
    {description && <p className="trace-note">{description}</p>}
    <div className="trace-vector__heatmap" aria-label={`${label}的全部 ${values.length} 维，负值橙色，正值绿色`} role="img">{values.map((value, index) => <span key={index} className={index === dimension ? "is-selected" : ""} style={{ backgroundColor: value < 0 ? `rgba(192, 128, 69, ${0.12 + Math.abs(value) / magnitude * 0.8})` : `rgba(93, 145, 87, ${0.12 + value / magnitude * 0.8})` }} title={`维度 ${index}：${traceNumber(value)}`} />)}</div>
    <div className="trace-vector__legend"><span><i />负值</span><span><i />正值</span><small>颜色按当前向量最大绝对值缩放 · 每格一维</small></div>
    <div className="trace-vector__dimension"><label htmlFor={dimensionId}>查看维度</label><input id={dimensionId} type="number" min={0} max={values.length - 1} value={dimension} onChange={(event) => selectDimension(event.target.value)} /><input aria-label="选择向量维度" type="range" min={0} max={values.length - 1} value={dimension} onChange={(event) => selectDimension(event.target.value)} /><output aria-live="polite"><span>[{dimension}]</span> {traceNumber(values[dimension] ?? 0)}</output></div>
    <div className="trace-vector__statistics"><span>最小值 <b>{min.toFixed(5)}</b></span><span>均值 <b>{mean.toFixed(5)}</b></span><span>最大值 <b>{max.toFixed(5)}</b></span></div>
    <details className="trace-details"><summary>展开全部 {values.length} 维数值</summary><p className="trace-note">维度从 0 开始；显示 9 位有效数字，可还原 Float32 值。</p><div className="trace-vector__values">{values.map((value, index) => <div key={index}><span>[{index}]</span><code>{traceNumber(value)}</code></div>)}</div></details>
  </div>;
}
