import { useId, useState } from "react";
import { ArrowDown, GitBranch } from "lucide-react";
import type { TrainingTrace } from "../lib/training-trace-types";
import TraceVectorInspector, { traceNumber, visibleToken } from "./TraceVectorInspector";

interface TrainingGradientPanelProps { trace: TrainingTrace }

function GradientVector({ values, label, formula, description }: { values: number[]; label: string; formula: string; description: string }) {
  const [expanded, setExpanded] = useState(false);
  const [dimension, setDimension] = useState(0);
  const inputId = useId();
  const selected = Math.min(dimension, values.length - 1);
  if (values.length <= 600) return <TraceVectorInspector values={values} label={label} formula={formula} description={description} />;
  return <div className="step-large-vector"><h4>{label} <span className="trace-shape">[{values.length}]</span></h4><code>{formula}</code><p className="trace-note">{description}</p><div className="step-class-control"><label htmlFor={inputId}>选择维度<input id={inputId} type="number" value={selected} min={0} max={values.length - 1} onChange={(event) => { const next = Number(event.target.value); if (Number.isInteger(next)) setDimension(Math.min(values.length - 1, Math.max(0, next))); }} /></label><output>{traceNumber(values[selected] ?? 0)}</output></div><details className="trace-details" onToggle={(event) => setExpanded(event.currentTarget.open)}><summary>展开完整 {values.length} 维向量</summary>{expanded && <TraceVectorInspector values={values} label={label} formula={formula} />}</details></div>;
}

export default function TrainingGradientPanel({ trace }: TrainingGradientPanelProps) {
  const nodes = [...trace.step.gradients].reverse();
  const [selectedId, setSelectedId] = useState("final-norm");
  const selected = nodes.find((node) => node.id === selectedId) ?? nodes[0];
  const selectedPosition = trace.example.positions[trace.example.selectedTokenIndex];
  const selectorId = useId();
  const layers = Array.from({ length: trace.model.nLayers }, (_, index) => trace.model.nLayers - index - 1);
  const groups = [
    { id: "output", title: "Logits → 最终 LayerNorm", nodes: nodes.filter((node) => node.id === "logits" || node.id === "final-norm") },
    ...layers.map((layer) => ({ id: `block-${layer}`, title: `第 ${layer + 1} 层 Transformer`, nodes: nodes.filter((node) => node.layer === layer) })),
    { id: "embedding", title: "Embedding 的两条输入分支", nodes: nodes.filter((node) => node.id.startsWith("embedding.")) },
  ];
  if (!selected) return null;
  return <section className="trace-card step-gradient" aria-labelledby="step-gradient-heading">
    <div className="trace-section-title"><div><span className="trace-kicker">02 / AUTOGRAD BACKWARD</span><h3 id="step-gradient-heading">误差沿计算图返回，在分支交汇处相加</h3><p>对本步训练损失执行 backward()。下面是所选 Token 位置经过各模块时的真实激活值与 ∂L/∂激活值；参数梯度汇总整条样本。</p></div><GitBranch size={22} /></div>
    <div className="step-backward-start"><span>L = {trace.step.loss.train.toFixed(6)}</span><code>∂L/∂L = 1</code><ArrowDown size={17} /><span>Softmax + 交叉熵</span><code>∂L/∂Logits = mask × (p − one_hot(y)) / K</code></div>
    <div className="step-gradient-flow" aria-label="反向传播捕获点，按前向顺序反向排列">{groups.map((group, index) => <div className="step-gradient-group" key={group.id}><div className="step-gradient-group__title"><span>{index === 0 ? "输出端" : group.id === "embedding" ? "输入端" : `反传 ${index}`}</span><h4>{group.title}</h4><small>{group.nodes.length} 个真实捕获点</small></div><div className="step-gradient-nodes">{group.nodes.map((node) => <button type="button" key={node.id} aria-pressed={node.id === selected.id} onClick={() => setSelectedId(node.id)}><span>{node.label}</span><code>‖g‖ {node.selectedNorm.toExponential(3)}</code></button>)}</div>{index < groups.length - 1 && <ArrowDown className="step-gradient-arrow" size={15} />}</div>)}</div>
    <p className="trace-note">以上按前向计算的反向顺序列出观察点，分支并非一条线串联。梯度范数不必逐层减小；LayerNorm、注意力与前馈也可以放大某些方向。当前数值来自裁剪前的计算图，之后的梯度裁剪只修改参数的 .grad。</p>
    <div className="step-residual"><div><h4>一层内部有两次残差相加</h4><code>u = x + Attention(LN₁(x))</code><code>y = u + MLP(LN₂(u))</code></div><ArrowDown size={18} /><div><h4>反向传播时，两条路径的贡献相加</h4><code>gᵤ = gᵧ + J<sub>MLP∘LN₂</sub>ᵀ gᵧ</code><code>gₓ = gᵤ + J<sub>Attention∘LN₁</sub>ᵀ gᵤ</code></div><p>J 表示对应分支的 Jacobian。这里展示的是结构公式；下方捕获的 input / output 梯度已经包含自动求导汇总的真实分支贡献。</p></div>
    <div className="step-gradient-detail"><div className="trace-section-title"><div><span className="trace-kicker">选中位置 {trace.example.selectedTokenIndex} ·「{visibleToken(selectedPosition?.inputToken ?? "") }」</span><h4>逐维查看激活和它收到的梯度</h4></div><label className="step-node-select" htmlFor={selectorId}>捕获点<select id={selectorId} value={selected.id} onChange={(event) => setSelectedId(event.target.value)}>{nodes.map((node) => <option key={node.id} value={node.id}>{node.label}</option>)}</select></label></div>
      <div className="step-metrics"><div><span>这个位置的梯度 L₂ 范数</span><strong>{selected.selectedNorm.toExponential(5)}</strong><small>‖∂L/∂h[position, :]‖₂</small></div><div><span>整个激活张量的梯度 L₂ 范数</span><strong>{selected.globalNorm.toExponential(5)}</strong><small>包含全部 Token 位置</small></div><div><span>原始激活张量形状</span><strong className="step-shape-value">[{selected.shape.join(", ")}]</strong><small>下方展示位置 {trace.example.selectedTokenIndex} 的一行</small></div></div>
      <div className="step-gradient-vectors"><GradientVector key={`${selected.id}-activation`} values={selected.activation} label={`${selected.label} · 激活值`} formula={`h[${trace.example.selectedTokenIndex}, :]`} description="前向计算时的真实值。dropout 处于训练模式，随机掩码由本实验的固定种子和步骤决定。" /><GradientVector key={`${selected.id}-gradient`} values={selected.gradient} label={`${selected.label} · 激活梯度`} formula={`∂L / ∂h[${trace.example.selectedTokenIndex}, :]`} description="autograd 在本步 backward() 后捕获的梯度；正负号表示这个方向的局部损失变化趋势，尚未做参数梯度裁剪。" /></div>
    </div>
    <div className="step-gradient-mask"><h4>对比监督掩码与上下文的间接作用</h4><div><span>当前 Token 位置 {trace.example.selectedTokenIndex}</span><span>{selectedPosition?.supervised ? "答案 / EOS 的预测位置 · 计入损失" : "问题 / 模板位置 · 直接损失被忽略"}</span></div><dl className="step-value-list"><div><dt>该位置 ∂L/∂Logits 范数</dt><dd>{traceNumber(selectedPosition?.logitGradNorm ?? 0)}</dd></div><div><dt>该位置 ∂L/∂输入激活 范数</dt><dd>{traceNumber(selectedPosition?.embeddingGradNorm ?? 0)}</dd></div></dl><p className="trace-note">输入激活是 Token 与位置向量的相加结果，区别于 Embedding 参数。问题位置没有直接的交叉熵损失，但答案位置可以通过因果注意力读取它，因此问题的表示仍能收到梯度。{trace.model.tiedEmbeddings ? "本模型共享 Token Embedding 与输出头权重，参数更新还汇总输入查表与输出分类两条路径。" : "参数梯度会汇总同一参数在计算图中的所有使用路径。"}</p></div>
  </section>;
}
