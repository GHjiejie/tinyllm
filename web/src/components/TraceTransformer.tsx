import { useState } from "react";
import { ArrowDown, CornerDownRight, Layers3 } from "lucide-react";
import type { ModelTrace } from "../lib/model-trace-types";
import TraceVectorInspector, { traceNumber, visibleToken } from "./TraceVectorInspector";

type TraceLayer = ModelTrace["layers"][number];
type VectorKey = "input" | "attentionNorm" | "query" | "key" | "value" | "attentionContext" | "attentionOutput" | "afterAttention" | "mlpNorm" | "mlpUp" | "mlpActivated" | "mlpOutput" | "output";
const vectorSteps: { key: VectorKey; label: string; formula: string; description: string }[] = [
  { key: "input", label: "层输入", formula: "x", description: "第 1 层读取词向量与位置向量之和；后续层读取上一层输出。" },
  { key: "attentionNorm", label: "注意力前 LayerNorm", formula: "z = LN₁(x)", description: "当前模型使用 Pre-norm：先归一化，再进入注意力子层。" },
  { key: "query", label: "Query", formula: "q = z · Wqᵀ + bq", description: "当前选中位置的 Query；按 head 拆分后，与各位置的 Key 计算相似度。" },
  { key: "key", label: "Key", formula: "k = z · Wkᵀ + bk", description: "当前选中位置的 Key；这里展示该位置完整投影，注意力表使用所有位置的 Key。" },
  { key: "value", label: "Value", formula: "v = z · Wvᵀ + bv", description: "当前选中位置的 Value；各位置的 Value 按注意力权重加权求和。" },
  { key: "attentionContext", label: "多头加权结果", formula: "c = concat(softmax(mask(qkᵀ / √dh)) · V)", description: "每个 head 独立进行加权，再按 head 顺序拼接。下表可逐一查看分数与权重。" },
  { key: "attentionOutput", label: "注意力输出投影", formula: "a = c · Woᵀ + bo", description: "拼接后的多头结果通过输出线性层，回到模型隐藏维度。" },
  { key: "afterAttention", label: "第一次残差相加", formula: "r = x + a", description: "将注意力输出与本层输入逐维相加；eval 模式不启用 dropout。" },
  { key: "mlpNorm", label: "前馈前 LayerNorm", formula: "u = LN₂(r)", description: "第二次归一化的输入是第一次残差相加后的结果。" },
  { key: "mlpUp", label: "FFN 升维", formula: "h = u · Wupᵀ + bup", description: "线性投影到前馈隐藏维度；这是每个位置独立进行的计算。" },
  { key: "mlpActivated", label: "GELU 激活", formula: "g = GELU(h)", description: "逐元素非线性激活，维度保持不变。" },
  { key: "mlpOutput", label: "FFN 降维", formula: "f = g · Wdownᵀ + bdown", description: "将前馈隐藏向量投影回模型维度。" },
  { key: "output", label: "第二次残差 / 层输出", formula: "y = r + f", description: "再次逐维相加，交给下一层；最后一层之后进入最终 LayerNorm。" },
];

function AttentionInspector({ trace, layer }: { trace: ModelTrace; layer: TraceLayer }) {
  const [selectedHead, setSelectedHead] = useState(0);
  const head = Math.min(selectedHead, trace.model.config.nHeads - 1);
  const selected = trace.input.selectedTokenIndex;
  const weights = layer.attentionWeights[head] ?? [];
  const scores = layer.attentionScores[head] ?? [];
  const sum = weights.reduce((total, weight) => total + weight, 0);
  return <div className="trace-attention">
    <div className="trace-section-title"><div><span className="trace-kicker">看清一次注意力计算</span><h4>位置 {selected} 对哪些位置分配权重？</h4></div><label>注意力头<select aria-label="注意力头" value={head} onChange={(event) => setSelectedHead(Number(event.target.value))}>{Array.from({ length: trace.model.config.nHeads }, (_, index) => <option key={index} value={index}>Head {index + 1} · {trace.model.config.headDim} 维</option>)}</select></label></div>
    <p className="trace-note">score = q · k / √{trace.model.config.headDim}，再施加因果 mask。实现将未来位置设为 Float32 最小值（约 −3.4 × 10³⁸），softmax 后权重为 0。这是数值关联，不等于模型理解了语义。</p>
    <div className="trace-attention__table"><table><thead><tr><th>Key 位置 / Token</th><th>缩放并遮蔽后 score</th><th>softmax 权重</th></tr></thead><tbody>{trace.input.tokens.map((token, index) => { const future = index > selected; const weight = weights[index] ?? 0; const score = scores[index]; return <tr key={token.position} className={future ? "is-masked" : index === selected ? "is-query" : ""}><td><span>{token.position}</span><b>{visibleToken(token.token)}</b>{future && <small>未来 · 遮蔽</small>}{index === selected && <small>当前 Query</small>}</td><td>{score === null || score === undefined ? "因果 mask" : traceNumber(score)}</td><td><div className="trace-attention__weight"><i style={{ width: `${Math.max(0, Math.min(100, weight * 100))}%` }} /><span>{(weight * 100).toFixed(4)}%</span></div><code className="trace-attention__raw">{traceNumber(weight)}</code></td></tr>; })}</tbody></table></div>
    <p className="trace-note">Head {head + 1} 权重和：<code>{traceNumber(sum)}</code> · 然后对各位置的 Value 加权求和。</p>
  </div>;
}

export default function TraceTransformer({ trace }: { trace: ModelTrace }) {
  const [selectedLayer, setSelectedLayer] = useState(0);
  const [selectedStep, setSelectedStep] = useState<VectorKey>("attentionNorm");
  const layer = trace.layers.find((item) => item.index === selectedLayer) ?? trace.layers[0];
  const step = vectorSteps.find((item) => item.key === selectedStep) ?? vectorSteps[0];
  if (!layer || !step) return <p className="trace-note">此记录没有 Transformer 层数据。</p>;
  return <section className="trace-card" aria-labelledby="trace-transformer-heading">
    <div className="trace-section-title"><div><span className="trace-kicker">03 / TRANSFORMER</span><h3 id="trace-transformer-heading">进入 {trace.model.config.nLayers} 个 Transformer 层</h3><p>始终追踪位置 {trace.input.selectedTokenIndex}，逐层查看真实中间向量。</p></div><span className="trace-shape">[1, {trace.input.ids.length}, {trace.model.config.dModel}]</span></div>
    <div className="trace-layer-tabs" aria-label="选择 Transformer 层">{trace.layers.map((item) => <button key={item.index} type="button" aria-pressed={item.index === layer.index} onClick={() => setSelectedLayer(item.index)}><Layers3 size={15} /><span>Transformer {item.index + 1}</span><small>{item.index === 0 ? "接收 Embedding" : `接收第 ${item.index} 层输出`}</small></button>)}</div>
    <div className="trace-transformer-flow" aria-label="当前层计算顺序"><span>层输入</span><ArrowDown size={13} /><span>LayerNorm ①</span><ArrowDown size={13} /><span>Q / K / V 投影</span><ArrowDown size={13} /><span>分头 → scaled dot-product → 因果 mask → softmax → 加权 V → 拼接</span><ArrowDown size={13} /><span>注意力输出投影</span><span className="trace-residual"><CornerDownRight size={14} />＋层输入 · 残差 ①</span><ArrowDown size={13} /><span>LayerNorm ②</span><ArrowDown size={13} /><span>FFN：{trace.model.config.dModel} → {trace.model.config.dFf} → GELU → {trace.model.config.dModel}</span><span className="trace-residual"><CornerDownRight size={14} />＋残差 ① · 残差 ②</span></div>
    <div className="trace-transformer-detail"><nav aria-label="选择本层中间向量" className="trace-node-list">{vectorSteps.map((item, index) => <button key={item.key} type="button" aria-pressed={step.key === item.key} onClick={() => setSelectedStep(item.key)}><span>{String(index + 1).padStart(2, "0")}</span>{item.label}<small>[{layer[item.key].length}]</small></button>)}</nav><div className="trace-transformer-vector"><span className="trace-kicker">第 {layer.index + 1} 层 · 位置 {trace.input.selectedTokenIndex}</span><TraceVectorInspector key={`${layer.index}-${step.key}-${trace.capturedAt}`} values={layer[step.key]} label={step.label} formula={step.formula} description={step.description} /></div></div>
    <AttentionInspector key={layer.index} trace={trace} layer={layer} />
  </section>;
}
