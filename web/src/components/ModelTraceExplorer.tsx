import { useState } from "react";
import { ArrowDown, ArrowRight, Binary, Check, Database, Layers3, LoaderCircle, Play, RefreshCw } from "lucide-react";
import useModelTrace from "../hooks/useModelTrace";
import type { ModelTrace, TraceMode, TraceRequest } from "../lib/model-trace-types";
import TraceVectorInspector, { traceNumber, visibleToken } from "./TraceVectorInspector";
import TraceTransformer from "./TraceTransformer";
import TracePredictions from "./TracePredictions";
import "./ModelTraceExplorer.css";

const models = [
  { id: "pretrain", label: "中文基础预训练" },
  { id: "sft-initial", label: "初版短问答" },
  { id: "sft-balanced", label: "对照问答与均衡损失" },
  { id: "sft-instructions", label: "自然指令与短答" },
];
const embeddingChoices = [
  { id: "tokenVectors", title: "Token 向量", description: "取 Embedding 权重矩阵的这一行。同一模型中，相同 Token ID 的查表结果完全相同。" },
  { id: "positionVectors", title: "位置向量", description: "根据位置索引查另一张可训练矩阵。相同字符出现在不同位置时，会获得不同的位置向量。" },
  { id: "combinedVectors", title: "相加后的层输入", description: "Token 向量与位置向量逐维相加。eval 模式关闭 dropout，这个和直接进入第 1 个 Transformer 层。" },
] as const;
type EmbeddingChoice = typeof embeddingChoices[number]["id"];

function TraceEmbedding({ trace }: { trace: ModelTrace }) {
  const [choice, setChoice] = useState<EmbeddingChoice>("tokenVectors");
  const tokenIndex = trace.input.selectedTokenIndex;
  const token = trace.input.tokens[tokenIndex];
  const embedding = embeddingChoices.find((item) => item.id === choice) ?? embeddingChoices[0];
  const vector = trace.embedding[choice][tokenIndex];
  if (!token || !vector) return null;
  const formula = choice === "tokenVectors" ? `E_token[${token.id}, :]` : choice === "positionVectors" ? `E_position[${tokenIndex}, :]` : `E_token[${token.id}, :] + E_position[${tokenIndex}, :]`;
  const dimension = Math.min(7, vector.length - 1);
  return <section className="trace-card" aria-labelledby="trace-embedding-heading">
    <div className="trace-section-title"><div><span className="trace-kicker">02 / EMBEDDING LOOKUP</span><h3 id="trace-embedding-heading">ID 是索引，向量保存在模型权重里</h3><p>词表将字符映射为整数 ID；Embedding 矩阵以这个 ID 作为行号，返回可训练的向量。</p></div><Database size={22} /></div>
    <div className="trace-lookup"><div><span>选中的位置 {tokenIndex}</span><strong>{visibleToken(token.text)}</strong><small>词表 Token：{visibleToken(token.token)}</small></div><ArrowRight size={18} /><div><span>词表映射</span><strong>ID {token.id}</strong><small>这是行索引，不是向量本身</small></div><ArrowRight size={18} /><div><span>Token Embedding 权重矩阵</span><strong>[{trace.embedding.tableShape.join(", ")}]</strong><small>行索引 {token.id}（从 0 开始）→ {trace.model.config.dModel} 维</small></div></div>
    <div className="trace-embedding-tabs" aria-label="选择查看的 Embedding 向量">{embeddingChoices.map((item, index) => <button type="button" key={item.id} aria-pressed={choice === item.id} onClick={() => setChoice(item.id)}><span>{index === 2 ? "=" : index === 1 ? "+" : "①"}</span>{item.title}<small>[{trace.model.config.dModel}]</small></button>)}</div>
    <TraceVectorInspector key={`${choice}-${trace.capturedAt}`} values={vector} label={`位置 ${tokenIndex} · ${embedding.title}`} formula={formula} description={embedding.description} />
    <div className="trace-equation"><span>一维实数核对 · 维度 {dimension}</span><code>{traceNumber(trace.embedding.tokenVectors[tokenIndex]?.[dimension] ?? 0)}<b> ＋ </b>{traceNumber(trace.embedding.positionVectors[tokenIndex]?.[dimension] ?? 0)}<b> ＝ </b>{traceNumber(trace.embedding.combinedVectors[tokenIndex]?.[dimension] ?? 0)}</code><small>按 Float32 精度相加与舍入 · 所有维度相加的最大误差：{traceNumber(trace.verification.embeddingSumMaxError)}</small></div>
    <p className="trace-note">输入总形状 [{trace.embedding.shape.join(", ")}] = [Batch, Token 位置, 向量维度]。上面显示的是选中位置的一行；其余位置也经历同样的查表与相加。</p>
  </section>;
}

function TraceProvenance({ trace }: { trace: ModelTrace }) {
  return <section className="trace-card trace-provenance"><div className="trace-section-title"><div><span className="trace-kicker">可核验的真实记录</span><h3>这些数字来自哪一次计算？</h3><p>直接读取所选检查点，在 CPU / Float32 / eval 模式运行。没有反向传播，也不更新权重。</p></div><span className="trace-source"><i />{trace.source === "live-checkpoint" ? "本次实时计算" : "已保存的示例计算"}</span></div><dl><div><dt>检查点</dt><dd>{trace.model.label} · 第 {trace.model.step.toLocaleString("zh-CN")} 步</dd></div><div><dt>采集时间</dt><dd>{new Date(trace.capturedAt).toLocaleString("zh-CN", { hour12: false })}</dd></div><div><dt>向量精度</dt><dd>{trace.model.device.toUpperCase()} / {trace.model.dtype} · eval · 无自动求导</dd></div><div><dt>追踪位置</dt><dd>{trace.input.selectedTokenIndex} / {trace.input.ids.length - 1}（从 0 开始）</dd></div></dl><details className="trace-details"><summary>查看权重来源与计算核验</summary><dl><div><dt>文件路径</dt><dd>{trace.model.checkpoint}</dd></div><div><dt>SHA-256</dt><dd>{trace.model.checkpointSha256}</dd></div><div><dt>Embedding 相加最大误差</dt><dd>{traceNumber(trace.verification.embeddingSumMaxError)}</dd></div><div><dt>注意力加权重建最大误差</dt><dd>{traceNumber(trace.verification.attentionReconstructionMaxError)}</dd></div><div><dt>残差相加最大误差</dt><dd>{traceNumber(trace.verification.blockResidualMaxError)}</dd></div><div><dt>追踪与原始前向 Logits 最大误差</dt><dd>{traceNumber(trace.verification.logitsMaxError)}</dd></div><div><dt>计算前后模型权重</dt><dd>{trace.verification.modelUnchanged ? "完全相同" : "核验发现变化"}</dd></div></dl>{trace.notes.length > 0 && <ul className="trace-note-list">{trace.notes.map((note) => <li key={note}>{note}</li>)}</ul>}</details></section>;
}

export default function ModelTraceExplorer() {
  const { data, loading, pending, error, request, run } = useModelTrace();
  const [modelId, setModelId] = useState("sft-instructions");
  const [text, setText] = useState("你好。");
  const [mode, setMode] = useState<TraceMode>("chat");
  const textLength = Array.from(text).length;
  const tooLong = textLength > 56;
  const changed = data !== null && (data.input.text !== text || data.input.mode !== mode || data.model.id !== modelId);
  const tokenPending = pending && request?.tokenIndex !== null && request?.tokenIndex !== undefined;
  const capturedToken = data?.input.tokens[data.input.selectedTokenIndex];
  function compute(tokenIndex: number | null = null) {
    const next: TraceRequest = { modelId, text, mode, tokenIndex };
    void run(next);
  }
  function selectToken(index: number) {
    if (!data || pending || changed || index === data.input.selectedTokenIndex || data.source === "recorded-snapshot") return;
    void run({ modelId: data.model.id, text: data.input.text, mode: data.input.mode, tokenIndex: index });
  }
  return <section id="model-trace" className="model-trace" aria-labelledby="model-trace-heading">
    <div className="trace-page-heading"><div><span className="trace-kicker">把模型的每一步展开</span><h2 id="model-trace-heading">从一句输入，走进 Transformer</h2><p>输入字符 → Token / ID → 向量查表 → 位置相加 → 每一层注意力与前馈 → 下一词元概率。</p></div><span className="trace-scope"><Binary size={15} />一次真实前向计算</span></div>
    <form className="trace-form" onSubmit={(event) => { event.preventDefault(); if (!pending && text.trim() && !tooLong) compute(); }}>
      <div className="trace-form__settings"><label htmlFor="trace-model">使用哪一版权重<select id="trace-model" aria-label="使用哪一版权重" value={modelId} onChange={(event) => setModelId(event.target.value)} disabled={pending}>{models.map((model) => <option key={model.id} value={model.id}>{model.label}</option>)}</select></label><fieldset><legend>怎样处理输入</legend><label><input type="radio" name="trace-mode" value="chat" checked={mode === "chat"} onChange={() => setMode("chat")} disabled={pending} />问答模板</label><label><input type="radio" name="trace-mode" value="text" checked={mode === "text"} onChange={() => setMode("text")} disabled={pending} />原始文本</label></fieldset></div>
      <div className="trace-form__input"><label htmlFor="trace-text">你的输入</label><textarea id="trace-text" rows={2} value={text} onChange={(event) => setText(event.target.value)} placeholder="例如：你好。" aria-invalid={tooLong} aria-describedby={tooLong ? "trace-length-error" : undefined} /><div><span>{textLength} / 56 个输入字符 · {mode === "chat" ? "加上「問：…↵答：」模板" : "不添加角色模板"}<small>按 Unicode 码点计数 · 不自动添加 BOS / EOS · 不截断输入</small></span><button type="submit" disabled={pending || !text.trim() || tooLong}>{pending ? <LoaderCircle size={15} className="trace-spin" /> : <Play size={14} />}{pending ? "正在采集真实向量" : "计算并展开"}</button></div>{tooLong && <p id="trace-length-error" className="trace-unknown-note" role="alert">本次追踪最多接收 56 个输入字符，当前超出 {textLength - 56} 个。请缩短后再计算，完整输入会保持原样。</p>}</div>
    </form>
    <p className="trace-scope-note">这是推理时的一次前向过程。训练也会经过这些模块，随后继续计算损失、反向传播并更新权重；可在<a href="#training-step">「损失、反传与更新」</a>中实际执行并逐项查看。</p>
    {error && <div className="trace-error" role="alert"><div><strong>这次计算没有完成</strong><p>{error} 输入与上次结果已保留。</p></div><button type="button" disabled={pending || !text.trim() || tooLong} onClick={() => compute()}><RefreshCw size={14} />重试当前输入</button></div>}
    {loading && !data && <div className="trace-loading" role="status"><LoaderCircle size={24} className="trace-spin" /><strong>正在读取模型并采集每层向量</strong><p>展示实际检查点的数值，不使用随机示意向量。</p></div>}
    {data && <>
      <div className={`trace-result-status ${changed || pending ? "trace-result-status--previous" : ""}`} role="status"><span className="trace-source"><i />{data.source === "live-checkpoint" ? "实时检查点计算" : "离线示例快照"}</span><p>{pending ? tokenPending ? `正在重新计算位置 ${request?.tokenIndex}；下方仍显示上次位置 ${data.input.selectedTokenIndex} 的结果。` : "正在计算新输入；下方仍显示上次成功结果。" : changed ? "输入或模型已修改。下方是上次计算，点击「计算并展开」后更新。" : `当前查看「${data.input.text}」 · ${data.model.label} · 位置 ${data.input.selectedTokenIndex}「${visibleToken(capturedToken?.text ?? "")}」`}</p>{!pending && !changed && <Check size={16} />}</div>
      {data.source === "recorded-snapshot" && <div className="trace-snapshot-note">本地服务暂不可用，正在展示已保存的「{data.input.text}」计算记录。可浏览这一次的所有层与维度；切换输入、模型或追踪位置需要连接本地服务。</div>}
      <nav className="trace-flow-nav" aria-label="前向计算流程"><a href="#trace-token-heading"><span>01</span>文本 → Token ID</a><ArrowRight size={16} /><a href="#trace-embedding-heading"><span>02</span>Embedding + 位置</a><ArrowRight size={16} /><a href="#trace-transformer-heading"><span>03</span>{data.model.config.nLayers} 层 Transformer</a><ArrowRight size={16} /><a href="#trace-output-heading"><span>04</span>Logits → 概率</a></nav>
      <section className="trace-card" aria-labelledby="trace-token-heading"><div className="trace-section-title"><div><span className="trace-kicker">01 / CHARACTER TOKENIZER</span><h3 id="trace-token-heading">先按字符切分，再映射到词表 ID</h3><p>这个模型使用字符分词器：每个 Unicode 字符（码点）对应一个 Token。Token ID 是词表中的整数编号，不表达大小或语义距离。</p></div><span className="trace-shape">input_ids [1, {data.input.ids.length}]</span></div>
        <div className="trace-text-encoding"><div><span>用户原文</span><pre>{data.input.text}</pre></div><ArrowDown size={16} /><div><span>实际送入分词器的文本 · {data.input.mode === "chat" ? "含问答模板" : "原文输入"}</span><pre>{data.input.tokens.map((token) => <mark key={token.position} className={token.source === "template" ? "is-template" : ""} title={token.source === "template" ? "问答模板添加" : "用户输入"}>{token.text}</mark>)}</pre><small><i />绿色：用户输入 <i className="is-template" />灰色：角色模板 · ↵ 表示换行</small></div></div>
        <p className="trace-note">点击一个 Token，重新采集它经过每层后的真实向量。位置从 0 开始；默认追踪最后一个 Token。{changed ? "当前表单已修改，请先重新计算再选择位置。" : ""}</p>
        <div className="trace-token-list" aria-label="选择追踪的 Token">{data.input.tokens.map((token) => <button key={token.position} type="button" aria-pressed={token.position === data.input.selectedTokenIndex} aria-label={`位置 ${token.position}，${visibleToken(token.text)}，词表 ID ${token.id}${token.unknown ? "，未登录字符" : ""}`} disabled={pending || changed || (data.source === "recorded-snapshot" && token.position !== data.input.selectedTokenIndex)} onClick={() => selectToken(token.position)} className={`${token.source === "template" ? "is-template" : ""} ${token.unknown ? "is-unknown" : ""}`}><span>位置 {token.position}</span><strong>{visibleToken(token.text)}</strong><code>ID {token.id}</code><small>{token.unknown ? "UNK" : token.source === "template" ? "模板" : "用户"}</small></button>)}</div>
        <div className="trace-id-sequence"><span>编码后的整数序列</span><code>[{data.input.ids.join(", ")}]</code></div>
        {data.input.tokens.some((token) => token.unknown) && <p className="trace-unknown-note">输入含词表外字符，已按分词器规则映射为 &lt;unk&gt;。选中该字符后，查到的是 &lt;unk&gt; 的共享向量。</p>}
      </section>
      <TraceEmbedding trace={data} />
      <TraceTransformer trace={data} />
      <TracePredictions trace={data} />
      <TraceProvenance trace={data} />
    </>}
    {!data && !loading && !error && <div className="trace-loading"><Layers3 size={24} /><strong>输入一句短文本，开始查看真实前向过程</strong></div>}
  </section>;
}
