import { useEffect, useRef, useState } from "react";
import { ArrowRight, BookOpen, Check, ChevronRight, Database, FlaskConical, GitBranch, Layers3, LoaderCircle, MessageSquare, RefreshCw, Send, Workflow } from "lucide-react";
import { useLifecycle } from "../hooks/useLifecycle";
import type { LifecycleChatResult, LifecycleData, LifecycleDataset, LifecycleRun, LifecycleStatus } from "../lib/lifecycle-types";
import LifecycleRunChart from "./LifecycleRunChart";
import LifecycleEvaluationPanel from "./LifecycleEvaluationPanel";
import "./LifecycleDashboard.css";

const statusLabels: Record<LifecycleStatus, string> = { complete: "已有记录", running: "进行中", missing: "待补充", failed: "失败" };
const purposeLabels: Record<LifecycleDataset["purpose"], string> = { pretraining: "预训练语料", sft: "对话训练集", development: "开发验证集", test: "独立测试集" };
const datasetCategoryLabels: Record<string, string> = { arithmetic: "算术", conversation: "对话", copy: "抄写", extract: "提取", facts: "常识", logic: "逻辑", negation: "否定", words: "词义" };
const formatNumber = (value: number | null) => value === null ? "未记录" : value.toLocaleString("zh-CN");
const formatLoss = (value: number | null) => value === null ? "未记录" : value.toFixed(4);
const stageIcons = [Database, Layers3, BookOpen, MessageSquare, FlaskConical, GitBranch, Check, RefreshCw];

function readableFact(value: string) {
  if (value === "True") return "是";
  if (value === "False") return "否";
  if (/^\d+$/.test(value)) return Number(value).toLocaleString("zh-CN");
  if (/^\d+\.\d+$/.test(value)) return Number(value).toFixed(4);
  if (value.startsWith("Remove Gutenberg header/footer")) return "移除页眉页脚与分隔线，合并硬换行，保留段落和章回标题。";
  if (value.startsWith("https://www.gutenberg.org/")) return `Project Gutenberg · ${value.split("/").at(-1)}`;
  return value;
}

function SupervisionExample({ datasets }: { datasets: LifecycleDataset[] }) {
  const example = datasets.find((dataset) => dataset.purpose === "sft")?.examples.find((item) => item.output !== null);
  return <div className="lifecycle-supervision">
    <div className="lifecycle-section-title"><div><h3>一条问答，怎样变成训练目标？</h3><p>当前采用字符词表，文本按字符编码；回答结束使用单独的 EOS 词元。</p></div></div>
    {example ? <><div className="lifecycle-supervision__template"><div><span>提供上下文 · 不计算回答损失</span><pre>{`問：${example.input}\n答：`}</pre></div><ArrowRight size={18} /><div><span>需要模型学会生成 · 参与损失</span><pre>{example.output}<b>&lt;eos&gt;</b></pre></div></div><p className="lifecycle-footnote">这是训练集中的真实样例。角色前缀帮助模型区分问与答；仅对助手回答和 EOS 计算损失，让它同时学会回答内容与何时结束。</p></> : <div className="lifecycle-empty">尚无可展示的对话样例；导入对话训练数据后可在此查看监督范围。</div>}
  </div>;
}

function DatasetExplorer({ datasets, development = false }: { datasets: LifecycleDataset[]; development?: boolean }) {
  const [selection, setSelection] = useState("");
  const dataset = datasets.find((item) => item.id === selection) ?? (development ? datasets.find((item) => item.purpose === "development") : datasets[0]);
  if (!dataset) return <div className="lifecycle-empty">尚未找到可读取的数据集记录。</div>;
  return <div>
    <div className="lifecycle-split-guide">
      <article><span>01 / TRAIN</span><h4>训练集：用来学习</h4><p>模型反复读取并更新权重。训练损失下降，说明它更能拟合这些数据。</p></article>
      <article><span>02 / DEV</span><h4>开发集：用来选择</h4><p>不更新权重，用来调整数据与参数、选择 best。迭代后不再是独立盲测。</p></article>
      <article><span>03 / TEST</span><h4>测试集：最后检验</h4><p>在训练与选模之外冻结新题。看过测试结果后，下一轮需要重新准备独立题目。</p></article>
    </div>
    <div className="lifecycle-section-title"><h3>看看模型实际读了什么</h3><label><span className="visually-hidden">选择数据集</span><select aria-label="选择数据集" value={dataset.id} onChange={(event) => setSelection(event.target.value)}>{datasets.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label></div>
    <div className="lifecycle-dataset">
      <div className="lifecycle-dataset__facts"><span className="lifecycle-tag">{purposeLabels[dataset.purpose]}</span><strong>{formatNumber(dataset.count)}<small>{dataset.countUnit === "characters" ? "字符" : "条问答"}</small></strong><p>{dataset.note}</p><dl><div><dt>最长样本</dt><dd>{dataset.maxLength === null ? "未记录" : `${dataset.maxLength} 词元`}</dd></div><div><dt>未登录词元</dt><dd>{formatNumber(dataset.unknownTokens)}</dd></div></dl></div>
      <div className="lifecycle-dataset__examples">{dataset.examples.length > 0 ? dataset.examples.slice(0, 3).map((example, index) => <article key={example.id}><span>真实样例 {index + 1}</span><p>{example.input}</p>{example.output !== null && <div><span>助手</span><p>{example.output}</p></div>}</article>) : <div className="lifecycle-empty">此数据集未附带可显示的样例。</div>}</div>
    </div>
    {dataset.categories.length > 0 && <div className="lifecycle-category-chips" aria-label="数据类别分布">{dataset.categories.map((category) => <span key={category.name}>{datasetCategoryLabels[category.name] ?? category.name}<strong>{formatNumber(category.count)}</strong></span>)}</div>}
    <details className="lifecycle-details"><summary>查看数据来源与指纹</summary><dl><div><dt>源文件</dt><dd>{dataset.sourcePath}</dd></div><div><dt>数据指纹</dt><dd>{dataset.fingerprint ?? "未记录"}</dd></div><div><dt>使用此数据的训练</dt><dd>{dataset.usedBy.join("、") || "未记录"}</dd></div></dl></details>
  </div>;
}

function RunExplorer({ runs, initialKind, selection = false, recorded }: { runs: LifecycleRun[]; initialKind: "pretrain" | "sft"; selection?: boolean; recorded: boolean }) {
  const [selectedId, setSelectedId] = useState("");
  const selectionExample = selection ? runs.find((item) => item.kind === "sft" && item.bestStep !== null && item.bestStep !== item.step) : undefined;
  const run = runs.find((item) => item.id === selectedId) ?? selectionExample ?? (initialKind === "sft" ? runs.filter((item) => item.kind === "sft").at(-1) : runs.find((item) => item.kind === "pretrain")) ?? runs[0];
  if (!run) return <div className="lifecycle-empty">尚未找到可读取的训练记录。</div>;
  return <div>
    <div className="lifecycle-section-title"><div><h3>{selection ? "为什么保留这个检查点？" : "同一个小模型，逐轮学会短回答"}</h3><p>{selection ? "best 由开发验证损失选出；latest 是训练结束时的权重，两者可能不同。" : "每张卡片是一轮真实训练；箭头说明它从哪一版权重继续学习。"}</p></div></div>
    <div className="lifecycle-lineage" aria-label="模型训练谱系">{runs.map((item) => <button type="button" key={item.id} aria-pressed={item.id === run.id} onClick={() => setSelectedId(item.id)}>
      <span>{item.kind === "pretrain" ? "基础语言能力" : "短问答适配"}<span className={`lifecycle-status lifecycle-status--${item.status}`}>{statusLabels[item.status]}</span></span><strong>{item.title}</strong><small>{item.parentId ? `接续 ${runs.find((parent) => parent.id === item.parentId)?.title ?? item.parentId}` : item.kind === "pretrain" ? "从基础预训练开始" : "来源权重未记录"}</small><b>{formatNumber(item.step)}<span> / {formatNumber(item.maxSteps)} 步</span></b>{item.bestStep !== null && <small className="lifecycle-lineage__best">best 第 {formatNumber(item.bestStep)} 步</small>}<ChevronRight size={16} /></button>)}</div>
    <article className="lifecycle-run">
      <div className="lifecycle-run__heading"><div><span className="lifecycle-kicker">当前查看</span><h4>{run.title}</h4></div><span className="lifecycle-tag">{run.kind === "sft" ? "只学习助手回答与 EOS" : "学习文本的下一个词元"}</span></div>
      <p className="lifecycle-run__note">{run.note}</p>
      <div className="lifecycle-run__metrics"><div><span>本轮训练进度</span><strong>{formatNumber(run.step)}<small> / {formatNumber(run.maxSteps)} 步</small></strong></div><div><span>验证集选出的 best</span><strong>{run.bestStep === null ? "未记录" : `第 ${formatNumber(run.bestStep)} 步`}</strong></div><div><span>最佳开发 Loss</span><strong>{formatLoss(run.bestValidationLoss)}</strong></div><div><span>最后开发 Loss</span><strong>{formatLoss(run.finalValidationLoss)}</strong></div></div>
      {run.bestStep !== null && run.bestStep !== run.step && <div className="lifecycle-callout"><GitBranch size={18} /><p>本轮训练到第 <strong>{formatNumber(run.step)}</strong> 步，但验证集在第 <strong>{formatNumber(run.bestStep)}</strong> 步表现最好。继续训练降低训练损失，并不保证新问题表现更好。</p></div>}
      <LifecycleRunChart key={run.id} run={run} />
      <div className="lifecycle-checkpoints">{run.checkpoints.map((checkpoint) => <article key={checkpoint.kind}><span>{checkpoint.kind}</span><strong>{checkpoint.kind === "best" ? "按开发验证选出的权重" : "最后保存的训练权重"}</strong><small>第 {formatNumber(checkpoint.step)} 步 · {recorded ? checkpoint.available ? "快照记录：当时已保存" : "快照未包含可用记录" : checkpoint.available ? "本地文件可用" : "此环境未提供权重"}</small></article>)}</div>
      <details className="lifecycle-details"><summary>查看模型配置与训练来源</summary><dl><div><dt>参数量</dt><dd>{formatNumber(run.parameters)}</dd></div><div><dt>上下文</dt><dd>{formatNumber(run.contextLength)} 词元</dd></div><div><dt>词表</dt><dd>{formatNumber(run.vocabSize)} 词元</dd></div><div><dt>Batch size</dt><dd>{formatNumber(run.batchSize)}</dd></div><div><dt>学习率</dt><dd>{run.learningRate ?? "未记录"}</dd></div><div><dt>训练设备</dt><dd>{run.device ?? "未记录"}</dd></div><div><dt>原始记录</dt><dd>{run.sourcePath}</dd></div>{run.checkpoints.map((checkpoint) => <div key={checkpoint.kind}><dt>{checkpoint.kind} 检查点</dt><dd>{checkpoint.path}</dd></div>)}</dl></details>
    </article>
  </div>;
}

function IterationView({ data }: { data: LifecycleData }) {
  const zeroMatchCategories = data.evaluation?.categories.filter((item) => item.optimizedMatches === 0) ?? [];
  const latest = data.runs.filter((run) => run.kind === "sft").at(-1);
  return <div className="lifecycle-iteration">
    <div className="lifecycle-iteration__loop"><span>看开发错误</span><ArrowRight size={16} /><span>调整数据与训练</span><ArrowRight size={16} /><span>开发集选模</span><ArrowRight size={16} /><span>冻结新题再测</span></div>
    <div className="lifecycle-iteration__cards"><article><span className="lifecycle-kicker">本轮改了什么</span><h3>从学会短答，到让问题和回答对应</h3><p>{sftIterationDescription(data.runs)}具体训练条件与结果可回到微调阶段查看。</p><strong>{latest?.title ?? "尚无对话训练"}</strong><p>{latest?.note ?? "尚无迭代记录。"}</p></article><article><span className="lifecycle-kicker">错误告诉我们什么</span><h3>低 Loss 仍然可能答非所问</h3><p>{zeroMatchCategories.length ? `${zeroMatchCategories.map((item) => item.name).join("、")}在本批新题中仍无参考匹配。` : "结合每个类别的真实输出，检查指令、关系和组合运算的薄弱点。"} 未匹配输出也需要人工复核，避免把措辞不同直接当作知识错误。</p><p>{latest?.parameters !== null && latest?.parameters !== undefined && latest?.contextLength !== null ? `当前约 ${(latest.parameters / 10000).toFixed(0)} 万参数、${latest.contextLength} 词元上下文，能力仍受基础语料、词表与容量限制。` : "模型参数量与上下文配置尚未完整记录。"}</p></article></div>
    <div className="lifecycle-callout"><RefreshCw size={19} /><p>这批测试题已经被观察，接下来可用于错误分析。继续优化后，需要重新冻结另一批新题，才能再次检验独立泛化。</p></div>
  </div>;
}

function sftIterationDescription(runs: LifecycleRun[]) {
  const optimized = runs.filter((run) => run.kind === "sft" && run.weighting === "example");
  return optimized.length ? "后续记录采用每条回答均权，让短答案也获得完整的样本权重。" : "尚无按样本均权的对话优化记录。";
}

function CheckpointChat({ models, connected, chat }: { models: LifecycleData["chatModels"]; connected: boolean; chat: (modelId: string, prompt: string, maxNewTokens: number) => Promise<LifecycleChatResult> }) {
  const [selectedModel, setSelectedModel] = useState("");
  const [prompt, setPrompt] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<LifecycleChatResult | null>(null);
  const requestId = useRef(0);
  const submitting = useRef(false);
  const modelId = models.find((model) => model.id === selectedModel)?.id ?? models.filter((model) => model.available).at(-1)?.id ?? models[0]?.id ?? "";
  const available = connected && models.some((model) => model.id === modelId && model.available);
  useEffect(() => {
    requestId.current += 1;
    submitting.current = false;
    setPending(false);
    setResponse(null);
    setError(null);
    return () => { requestId.current += 1; };
  }, [modelId, available]);

  async function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!available || submitting.current || !prompt.trim()) return;
    const currentRequest = ++requestId.current;
    submitting.current = true;
    setPending(true);
    setError(null);
    setResponse(null);
    try {
      const result = await chat(modelId, prompt.trim(), 32);
      if (currentRequest === requestId.current) setResponse(result);
    } catch (cause) {
      if (currentRequest === requestId.current) setError(cause instanceof Error ? cause.message : "生成失败，请稍后重试。");
    } finally {
      if (currentRequest === requestId.current) { submitting.current = false; setPending(false); }
    }
  }

  return <section className="lifecycle-chat" aria-labelledby="lifecycle-chat-heading">
    <div className="lifecycle-section-title"><div><span className="lifecycle-kicker">亲自验证</span><h3 id="lifecycle-chat-heading">用已有检查点试一句短问答</h3><p>每次单独提问，直接读取所选模型的真实回答。</p></div><span className={`lifecycle-source ${available ? "lifecycle-source--live" : ""}`}><i />{available ? "本地模型可用" : "当前仅查看实验记录"}</span></div>
    {!available && <div className="lifecycle-callout"><MessageSquare size={18} /><p>{!connected ? "当前未连接本地训练服务。连接服务并提供检查点后，可在此生成真实回答。" : "当前所选检查点未在本机提供。请选择可用模型，或先完成相应训练。"}</p></div>}
    <form onSubmit={(event) => void submit(event)}>
      <div className="lifecycle-chat__model"><label htmlFor="lifecycle-chat-model">使用哪一版模型</label><select id="lifecycle-chat-model" value={modelId} onChange={(event) => setSelectedModel(event.target.value)} disabled={!models.length}>{models.length ? models.map((model) => <option key={model.id} value={model.id}>{model.label}{model.available ? "" : " · 权重不可用"}</option>) : <option value="">暂无模型</option>}</select><p>上下文很短，请从一句简短的问题开始。原词表以繁体小说为主。</p></div>
      <div className="lifecycle-chat__input"><label htmlFor="lifecycle-chat-prompt">你的问题</label><textarea id="lifecycle-chat-prompt" rows={3} maxLength={80} value={prompt} onChange={(event) => setPrompt(event.target.value)} placeholder="例如：和大意思相反的字是什麼？" disabled={!available} /><div><span>单轮 · 最多生成 32 个新词元</span><button type="submit" disabled={!available || pending || !prompt.trim()}>{pending ? <LoaderCircle size={15} className="lifecycle-spin" /> : <Send size={15} />}{pending ? "模型正在回答" : "生成真实回答"}</button></div></div>
    </form>
    {error && <p className="lifecycle-error" role="alert">{error} 输入已保留，可以修改后重试。</p>}
    <div className="lifecycle-chat__result" aria-live="polite">{response ? <><span>模型真实回答 · 第 {formatNumber(response.step)} 步检查点</span><p className="lifecycle-chat__question">你：{response.question}</p><p className="lifecycle-chat__answer">{response.answer || "（模型返回空回答）"}</p><small>{response.stopped ? "EOS 正常结束" : "到达生成上限，未正常结束"} · 生成 {response.generatedTokens} 个词元</small></> : <p>{pending ? "正在使用所选检查点推理，请稍候。" : "生成后，真实回答会显示在这里。也可以用同一句问题比较不同版本。"}</p>}</div>
  </section>;
}

export default function LifecycleDashboard({ onOpenTraining }: { onOpenTraining: () => void }) {
  const { data, loading, refreshing, error, backendConnected, refresh, chat } = useLifecycle();
  const [selectedStage, setSelectedStage] = useState("");
  const stages = data ? [...data.stages].sort((left, right) => left.order - right.order) : [];
  const stage = stages.find((item) => item.id === selectedStage) ?? stages[0];
  const detailType = stage?.id ?? "corpus";
  const isData = detailType === "corpus" || detailType === "tokenize";
  const isRun = detailType === "pretrain" || detailType === "sft" || detailType === "selection";
  const completed = stages.filter((item) => item.status === "complete").length;
  const sftRuns = data?.runs.filter((run) => run.kind === "sft") ?? [];
  const recordName = (id: string) => data?.datasets.find((dataset) => dataset.id === id)?.name ?? data?.runs.find((run) => run.id === id)?.title ?? (id === "independent-evaluation" ? "独立新题测试报告" : id);

  return <section id="lifecycle" className="lifecycle-dashboard" aria-labelledby="lifecycle-heading">
    <div className="lifecycle-heading"><div><span className="lifecycle-kicker">从语料到真实回答</span><h2 id="lifecycle-heading">完整训练周期</h2><p>跟着这个小模型，看看数据如何变成权重，验证如何决定下一轮。</p></div><div className="lifecycle-heading__actions"><button className="lifecycle-button lifecycle-button--quiet" type="button" onClick={refresh} disabled={loading || refreshing}><RefreshCw size={15} className={refreshing ? "lifecycle-spin" : ""} />{refreshing ? "更新中" : "刷新记录"}</button><button className="lifecycle-button" type="button" onClick={onOpenTraining}>预训练工作台<ArrowRight size={15} /></button></div></div>
    {loading && !data && <div className="lifecycle-loading" role="status"><LoaderCircle size={24} className="lifecycle-spin" /><strong>正在读取完整训练记录</strong><span>整理数据、模型版本与独立新题结果。</span></div>}
    {error && <div className="lifecycle-error" role="alert"><span>{error}</span><button type="button" onClick={refresh} disabled={refreshing}>重新读取</button></div>}
    {!loading && !data && !error && <div className="lifecycle-empty">还没有可显示的训练周期记录。可以刷新，或进入预训练工作台开始实验。</div>}
    {data && <>
      <div className="lifecycle-overview"><div><Workflow size={20} /><p><strong>{stages.length} 个阶段</strong><span>{completed} 个阶段已有记录 · 点击阶段查看细节</span></p></div><div><GitBranch size={20} /><p><strong>{data.runs.length} 轮真实训练</strong><span>基础预训练 → {sftRuns.length} 轮对话微调</span></p></div><div><FlaskConical size={20} /><p><strong>{data.evaluation ? `${data.evaluation.previousMatches} → ${data.evaluation.optimizedMatches} / ${data.evaluation.total}` : "尚无独立测试"}</strong><span>新题参考答案匹配，不是通用准确率</span></p></div></div>
      <div className="lifecycle-source-line"><span className={`lifecycle-source ${data.source === "local-artifacts" ? "lifecycle-source--live" : ""}`}><i />{data.source === "local-artifacts" ? "本地真实训练产物" : "已保存的真实实验快照"}</span><span>记录更新于 {new Date(data.generatedAt).toLocaleString("zh-CN", { timeZone: "Asia/Shanghai", hour12: false })}（北京时间）</span></div>
      <div className="lifecycle-stage-strip" aria-label="训练周期阶段">{stages.map((item, index) => {
        const Icon = stageIcons[index] ?? Workflow;
        return <button key={item.id} type="button" aria-pressed={stage?.id === item.id} aria-controls="lifecycle-stage-detail" className={stage?.id === item.id ? "is-selected" : ""} onClick={() => setSelectedStage(item.id)}><span className="lifecycle-stage-strip__number">{String(item.order).padStart(2, "0")}<Icon size={15} /></span><strong>{item.title}</strong><span className={`lifecycle-status lifecycle-status--${item.status}`}>{statusLabels[item.status]}</span></button>;
      })}</div>
      {stage && <div id="lifecycle-stage-detail" className="lifecycle-stage-detail" key={stage.id}>
        <header className="lifecycle-stage-heading"><div><span className="lifecycle-kicker">阶段 {String(stage.order).padStart(2, "0")}</span><h3>{stage.title}</h3><p>{stage.description}</p></div><span className={`lifecycle-status lifecycle-status--${stage.status}`}>{statusLabels[stage.status]}</span></header>
        <div className="lifecycle-stage-facts">{stage.facts.map((fact) => <div key={fact.label}><span>{fact.label}</span><strong className={readableFact(fact.value).length > 28 ? "lifecycle-stage-facts__text" : ""}>{readableFact(fact.value)}</strong></div>)}</div>
        <div className="lifecycle-stage-io"><div><span>输入</span><p>{stage.inputs.map(recordName).join(" · ") || "尚无记录"}</p></div><ArrowRight size={18} /><div><span>产出</span><p>{stage.outputs.map(recordName).join(" · ") || "尚无记录"}</p></div></div>
        {detailType === "tokenize" && <><SupervisionExample datasets={data.datasets} /><div className="lifecycle-callout"><Layers3 size={18} /><p>想追踪一个字符进入模型之后发生什么，可以<a className="lifecycle-button lifecycle-button--quiet" href="#model-trace">逐 Token 查看模型计算 <ArrowRight size={14} /></a>：从词表 ID、向量查表，到每层 Transformer 和下一词元概率。</p></div></>}
        {isData && <DatasetExplorer datasets={data.datasets} />}
        {isRun && <RunExplorer key={stage.id} runs={data.runs} initialKind={detailType === "pretrain" ? "pretrain" : "sft"} selection={detailType === "selection"} recorded={data.source === "recorded-snapshot"} />}
        {detailType === "validation" && <><DatasetExplorer datasets={data.datasets} development /><div className="lifecycle-stage-separator" /><RunExplorer runs={data.runs} initialKind="sft" recorded={data.source === "recorded-snapshot"} /></>}
        {detailType === "evaluation" && (data.evaluation ? <LifecycleEvaluationPanel evaluation={data.evaluation} /> : <div className="lifecycle-empty">独立测试结果尚未生成。完成训练并在开发集选模后，再用冻结的新题检验。</div>)}
        {detailType === "iteration" && <IterationView data={data} />}
        {stage.facts.some((fact) => fact.value.startsWith("https://") || fact.value.startsWith("Remove Gutenberg")) && <details className="lifecycle-details"><summary>查看原始来源说明</summary><dl>{stage.facts.filter((fact) => fact.value.startsWith("https://") || fact.value.startsWith("Remove Gutenberg")).map((fact) => <div key={fact.label}><dt>{fact.label}</dt><dd>{fact.value.startsWith("https://") ? <a href={fact.value} target="_blank" rel="noreferrer">{fact.value}</a> : fact.value}</dd></div>)}</dl></details>}
      </div>}
      {data.warnings.length > 0 && <details className="lifecycle-details lifecycle-warnings"><summary>数据读取说明（{data.warnings.length}）</summary>{data.warnings.map((warning) => <p key={warning}>{warning}</p>)}</details>}
      <CheckpointChat models={data.chatModels} connected={backendConnected} chat={chat} />
    </>}
  </section>;
}
