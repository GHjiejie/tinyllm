import { useId, useState } from "react";
import { ArrowRight, Calculator } from "lucide-react";
import type { TrainingTrace } from "../lib/training-trace-types";
import { traceNumber, visibleToken } from "./TraceVectorInspector";

interface TrainingLossPanelProps {
  trace: TrainingTrace;
  disabled: boolean;
  onSelectToken: (index: number) => void;
}

export default function TrainingLossPanel({ trace, disabled, onSelectToken }: TrainingLossPanelProps) {
  const { loss } = trace.step;
  const position = trace.example.positions[trace.example.selectedTokenIndex];
  const [selectedClass, setSelectedClass] = useState(loss.selectedTargetId);
  const [showAllClasses, setShowAllClasses] = useState(false);
  const classId = Math.min(Math.max(0, selectedClass), trace.model.vocabSize - 1);
  const inputId = useId();
  const probability = loss.selectedProbabilities[classId] ?? 0;
  const gradient = loss.selectedLogitGradient[classId] ?? 0;
  const expected = loss.expectedLogitGradient[classId] ?? 0;
  const supervised = position?.supervised ?? false;
  const isTarget = classId === loss.selectedTargetId;
  const topClasses = loss.selectedProbabilities.map((value, index) => ({ index, probability: value }))
    .sort((left, right) => right.probability - left.probability).slice(0, 8);
  function setClass(value: string) {
    const number = Number(value);
    if (Number.isInteger(number)) setSelectedClass(Math.min(trace.model.vocabSize - 1, Math.max(0, number)));
  }
  return <section className="trace-card step-loss" aria-labelledby="step-loss-heading">
    <div className="trace-section-title"><div><span className="trace-kicker">01 / CROSS ENTROPY</span><h3 id="step-loss-heading">每个位置，预测它后面的一个 Token</h3><p>输入「問題 + 答案」经过同一轮前向计算。只有参考答案和结束符 EOS 对应的预测位置计入交叉熵；问题与角色模板的标签设为 −100。</p></div><Calculator size={22} /></div>
    <div className="step-metrics"><div><span>本步训练损失 · dropout 开启</span><strong>{loss.train.toFixed(6)}</strong><small>所有监督位置 NLL 的均值</small></div><div><span>计入损失的预测位置 K</span><strong>{loss.supervisedTokens}</strong><small>包含真实 EOS 目标</small></div><div><span>监督位置 NLL 总和</span><strong>{loss.sumNll.toFixed(6)}</strong><small>−Σ log p(正确 Token)</small></div></div>
    <div className="step-formula"><code>L = −Σ<sub>监督位置 i</sub> log p<sub>i</sub>(y<sub>i</sub>) / K</code><span>{loss.sumNll.toFixed(6)} ÷ {loss.supervisedTokens} = {loss.train.toFixed(6)}</span></div>
    <div className="step-shift"><div><span>实际输入 X · [{trace.example.inputIds.length}]</span><code>[{trace.example.inputIds.join(", ")}]</code></div><ArrowRight size={16} /><div><span>下一 Token 的 labels · 与输入错开一位 · −100 表示忽略</span><code>[{trace.example.labels.join(", ")}]</code></div></div>
    <p className="trace-note">例如位置 i 读到「{visibleToken(position?.inputToken ?? "")}」，预测的是位置 i + 1 的「{visibleToken(position?.targetToken ?? "")}」。点击表中位置，可同时查看它的概率梯度和反向传播向量。表中所有概率都来自本步开启 dropout 的训练前向计算。</p>
    <div className="step-table-scroll" tabIndex={0} role="region" aria-label="每个位置的目标、监督掩码和损失"><table className="step-table step-position-table"><thead><tr><th>输入位置 / Token / ID</th><th>下一 Token / 目标 ID</th><th>labels / 监督</th><th>正确目标的 p</th><th>NLL = −ln p</th><th>对均值 L 的贡献</th></tr></thead><tbody>{trace.example.positions.map((item) => <tr key={item.index} className={item.index === trace.example.selectedTokenIndex ? "is-selected" : ""}><td><button type="button" disabled={disabled} aria-pressed={item.index === trace.example.selectedTokenIndex} onClick={() => onSelectToken(item.index)}><small>位置 {item.index}</small><b>{visibleToken(item.inputToken)}</b><code>ID {item.inputId}</code></button></td><td><b>{visibleToken(item.targetToken)}</b><small>ID {item.targetId}</small></td><td><span className={`step-mask ${item.supervised ? "is-supervised" : ""}`}>{item.supervised ? "计入" : "忽略"}</span><code>{trace.example.labels[item.index]}</code></td><td>{traceNumber(item.trainProbability)}</td><td>{item.nll === null ? "—" : item.nll.toFixed(6)}</td><td>{traceNumber(item.lossContribution)}</td></tr>)}</tbody></table></div>
    <div className="step-selected-token"><span>当前追踪：位置 {trace.example.selectedTokenIndex}「{visibleToken(position?.inputToken ?? "")}」</span><span>输出 Logits 的梯度范数 <code>{traceNumber(position?.logitGradNorm ?? 0)}</code></span><span>输入激活梯度范数 <code>{traceNumber(position?.embeddingGradNorm ?? 0)}</code></span></div>
    <p className="trace-note">{supervised ? "这个位置参与损失，因此 Logits 的梯度按下方公式计算。" : "这个位置的直接 Logits 梯度是 0。它的 Embedding 仍可能影响后续答案位置，因而输入激活梯度可以非零。"} 输入激活指 Token 与位置向量相加后的值，区别于 Embedding 权重参数的梯度；参数梯度还会汇总所有位置和共享输出头的路径。</p>
    <div className="step-class-check"><div className="trace-section-title"><div><h4>核对任意一个输出类别的梯度</h4><p>Softmax 与交叉熵结合后：∂L/∂z<sub>i,c</sub> = mask<sub>i</sub> × (p<sub>i,c</sub> − 𝟙[c = y<sub>i</sub>]) / K。</p></div><span className="trace-shape">Logits [{loss.logitsShape.join(", ")}]</span></div>
      <div className="step-class-control"><label htmlFor={inputId}>词表类别 ID<input id={inputId} type="number" min={0} max={trace.model.vocabSize - 1} value={classId} onChange={(event) => setClass(event.target.value)} /></label><strong>「{visibleToken(trace.example.vocabulary[classId] ?? "")}」</strong><button type="button" onClick={() => setSelectedClass(loss.selectedTargetId)}>选择正确目标 ID {loss.selectedTargetId}</button></div>
      <dl className="step-value-list"><div><dt>Softmax 概率 p</dt><dd>{traceNumber(probability)}</dd></div><div><dt>是否正确目标 · 𝟙[c = y]</dt><dd>{isTarget ? "1" : "0"}</dd></div><div><dt>本位置监督 mask</dt><dd>{supervised ? "1" : "0"}</dd></div><div><dt>公式计算的梯度</dt><dd>{traceNumber(expected)}</dd></div><div><dt>autograd 捕获的梯度</dt><dd>{traceNumber(gradient)}</dd></div><div><dt>二者绝对误差</dt><dd>{traceNumber(Math.abs(gradient - expected))}</dd></div></dl>
      <div className="step-formula step-formula--small"><code>{supervised ? "1" : "0"} × ({traceNumber(probability)} − {isTarget ? "1" : "0"}) / {loss.supervisedTokens} = {traceNumber(expected)}</code><small>这里描述损失对该 Logit 的局部导数；实际参数更新由裁剪后的梯度和 AdamW 历史状态共同决定。</small></div>
      <div className="step-top-classes"><span>当前预测概率最高的类别</span>{topClasses.map((item) => <button type="button" key={item.index} aria-pressed={item.index === classId} onClick={() => setSelectedClass(item.index)}><b>{visibleToken(trace.example.vocabulary[item.index] ?? "")}</b><small>ID {item.index} · {(item.probability * 100).toFixed(2)}%</small></button>)}</div>
      <details className="trace-details" onToggle={(event) => setShowAllClasses(event.currentTarget.open)}><summary>查看全部 {trace.model.vocabSize} 个类别的概率与 Logits 梯度</summary><p className="trace-note">这是所选位置的完整输出向量；点击任意类别可在上方核对公式。数值保留 9 位有效数字。</p>{showAllClasses && <div className="step-table-scroll step-class-table" tabIndex={0} role="region" aria-label="完整词表概率和梯度"><table className="step-table"><thead><tr><th>类别 ID</th><th>Token</th><th>p</th><th>autograd ∂L/∂z</th><th>公式值</th></tr></thead><tbody>{loss.selectedProbabilities.map((value, index) => <tr key={index} className={index === classId ? "is-selected" : ""}><td><button type="button" onClick={() => setSelectedClass(index)}>{index}</button></td><td>{visibleToken(trace.example.vocabulary[index] ?? "")}</td><td>{traceNumber(value)}</td><td>{traceNumber(loss.selectedLogitGradient[index] ?? 0)}</td><td>{traceNumber(loss.expectedLogitGradient[index] ?? 0)}</td></tr>)}</tbody></table></div>}</details>
    </div>
  </section>;
}
