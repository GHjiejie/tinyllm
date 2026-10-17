import type { ModelTrace, TracePrediction } from "../lib/model-trace-types";
import TraceVectorInspector, { traceNumber, visibleToken } from "./TraceVectorInspector";

function PredictionTable({ predictions, title, description }: { predictions: TracePrediction[]; title: string; description: string }) {
  const covered = predictions.reduce((sum, item) => sum + item.probability, 0);
  return <article className="trace-predictions"><h4>{title}</h4><p className="trace-note">{description}</p><table><thead><tr><th>Token / ID</th><th>Logit</th><th>全词表概率</th></tr></thead><tbody>{predictions.map((prediction) => <tr key={prediction.id}><td><b>{visibleToken(prediction.token)}</b><span>{prediction.id}</span></td><td>{prediction.logit.toFixed(5)}</td><td><div className="trace-predictions__probability"><i style={{ width: `${prediction.probability * 100}%` }} /><span>{(prediction.probability * 100).toFixed(4)}%</span></div></td></tr>)}</tbody></table><p className="trace-note">Top {predictions.length} 合计 {(covered * 100).toFixed(4)}% · 其余词元 {((1 - covered) * 100).toFixed(4)}%。未对 Top {predictions.length} 重新归一化。</p></article>;
}

export default function TracePredictions({ trace }: { trace: ModelTrace }) {
  const selected = trace.input.selectedTokenIndex;
  const last = trace.input.ids.length - 1;
  return <section className="trace-card" aria-labelledby="trace-output-heading">
    <div className="trace-section-title"><div><span className="trace-kicker">04 / NEXT TOKEN</span><h3 id="trace-output-heading">从隐藏向量，到词表中每个词元的分数</h3><p>Final LayerNorm → LM Head → 全词表 softmax。这里显示预测分布，还没有生成完整回答。</p></div><span className="trace-shape">Logits [{trace.output.logitsShape.join(", ")}]</span></div>
    <div className="trace-output-formula"><code>h = LNfinal(y)</code><span>→</span><code>logits = h · Wlmᵀ</code><span>→</span><code>p = softmax(logits)</code></div>
    <p className="trace-note">LM Head 将 {trace.model.config.dModel} 维映射成 {trace.model.config.vocabSize.toLocaleString("zh-CN")} 个分数；{trace.model.config.tiedEmbeddings ? "输出权重与输入 Token Embedding 共享同一矩阵。" : "输出权重使用独立矩阵。"} 该层没有偏置。全词表概率和：{traceNumber(trace.output.probabilitySum)}（Float32 舍入下近似 1）。</p>
    <details className="trace-details trace-output-norm"><summary>查看位置 {selected} 的最终 LayerNorm 向量</summary><TraceVectorInspector key={trace.capturedAt} values={trace.output.finalNorm} label="最终 LayerNorm" formula="LNfinal(最后一个 Transformer 层输出)" /></details>
    <div className="trace-prediction-grid"><PredictionTable predictions={trace.output.selectedTopK} title={`选中位置 ${selected} 的下一词元预测`} description={`只使用位置 0…${selected} 的上下文，预测位置 ${selected + 1}。${selected < last ? `输入中该位置实际是「${visibleToken(trace.input.tokens[selected + 1]?.text ?? "")}」，但它对当前 Query 不可见。` : "这是当前完整输入之后的下一词元分布。"}`} /><PredictionTable predictions={trace.output.nextTopK} title={`整个输入之后 · 位置 ${last + 1}`} description={`使用最后位置 ${last} 的输出，才是接下来生成第一个新词元所依据的分布。${selected === last ? "当前选中最后位置，因此左右两组结果相同。" : "它与左侧选中位置的预测不同。"}`} /></div>
  </section>;
}
