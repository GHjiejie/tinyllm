import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { FormEvent, ReactNode } from "react";
import { ChevronDown, GitCompareArrows, RefreshCw, Sparkles } from "lucide-react";
import TrainingChart from "./TrainingChart";
import type { ChartRun, Metric } from "./TrainingChart";
import { readTrainingEvents } from "../hooks/useLiveTraining";
import useRunComparison, { comparisonStats } from "../hooks/useRunComparison";
import { generateText } from "../lib/live-api";
import type { GenerateRequest, GenerationResponse, RunStatus } from "../lib/live-api";
import "./LiveRunComparison.css";

type ComparisonOutput = {
  phase: "queued" | "generating" | "done" | "failed";
  result?: GenerationResponse;
  request?: GenerateRequest;
  error?: string;
};

const statusLabels: Record<RunStatus, string> = {
  preparing: "准备中", running: "训练中", stopping: "停止中",
  completed: "已完成", stopped: "已停止", failed: "失败",
};

const metrics: { key: Metric; label: string }[] = [
  { key: "loss", label: "Loss" }, { key: "perplexity", label: "困惑度" },
  { key: "throughput", label: "训练速度" }, { key: "learningRate", label: "学习率" },
  { key: "gradientNorm", label: "梯度范数" }, { key: "memory", label: "内存" },
];

function format(value: number | null | undefined, digits = 0): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toLocaleString("zh-CN", { maximumFractionDigits: digits }) : "—";
}

export default function LiveRunComparison({ renderCommonEvaluation }: {
  renderCommonEvaluation?: (runIds: [string, string]) => ReactNode;
}) {
  const comparison = useRunComparison();
  const id = useId();
  const [metric, setMetric] = useState<Metric>("loss");
  const [prompt, setPrompt] = useState("清晨，");
  const [maxTokens, setMaxTokens] = useState("80");
  const [seed, setSeed] = useState("1337");
  const [temperature, setTemperature] = useState("0.8");
  const [topK, setTopK] = useState("20");
  const [topP, setTopP] = useState("0.95");
  const [checkpoint, setCheckpoint] = useState<"latest" | "best">("latest");
  const [outputs, setOutputs] = useState<Record<string, ComparisonOutput>>({});
  const [generationError, setGenerationError] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);
  const generationController = useRef<AbortController | null>(null);
  const [leftId, rightId] = comparison.pair;

  useEffect(() => {
    generationController.current?.abort();
    generationController.current = null;
    setOutputs({});
    setGenerating(false);
    setGenerationError(null);
    return () => generationController.current?.abort();
  }, [leftId, rightId]);

  const snapshotViews = useMemo(() => [leftId, rightId].map((runId) => {
    const snapshot = comparison.snapshots[runId];
    return snapshot ? { snapshot, view: readTrainingEvents(snapshot.events), stats: comparisonStats(snapshot) } : null;
  }), [leftId, rightId, comparison.snapshots]);
  const snapshots = snapshotViews.map((item) => item?.snapshot);
  const chartRuns: ChartRun[] = snapshotViews.flatMap((item) => {
    if (!item) return [];
    const { snapshot, view } = item;
    return [{ id: snapshot.run.id, name: snapshot.run.name, training: view.training, validation: view.validation }];
  });
  const hasChart = chartRuns.some((run) => run.training.length > 0 || run.validation.length > 0);
  const chartMaxSteps = Math.max(1, ...snapshots.map((snapshot) => snapshot?.run.maxSteps ?? 0));
  const currentStep = Math.max(0, ...snapshots.map((snapshot) => snapshot?.run.step ?? 0));
  const canGenerate = snapshots.length === 2 && snapshots.every((snapshot) => snapshot?.run.hasCheckpoint)
    && Boolean(leftId) && Boolean(rightId) && leftId !== rightId;

  async function generateComparison(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (generationController.current || !canGenerate) return;
    setGenerationError(null);
    const request: GenerateRequest = {
      prompt, maxNewTokens: Number(maxTokens), temperature: Number(temperature),
      topK: topK.trim() === "" ? null : Number(topK), topP: Number(topP), seed: Number(seed), checkpoint,
    };
    if (!prompt.trim()) return setGenerationError("请输入用于两组模型的同一段提示词。");
    if (!Number.isInteger(request.maxNewTokens) || request.maxNewTokens < 1
      || !Number.isFinite(request.temperature) || request.temperature <= 0
      || !Number.isFinite(request.topP) || request.topP <= 0 || request.topP > 1
      || (request.topK !== null && (!Number.isInteger(request.topK) || request.topK < 1))
      || !Number.isInteger(request.seed) || request.seed < 0) {
      return setGenerationError("请检查生成长度、随机种子和采样参数。");
    }
    const controller = new AbortController();
    generationController.current = controller;
    setGenerating(true);
    const ids = [leftId, rightId];
    setOutputs((current) => Object.fromEntries(ids.map((runId) => [runId, {
      ...current[runId], phase: "queued", error: undefined,
    }])));
    // The local backend permits one inference worker. Both requests share the
    // exact same request snapshot and run sequentially, independent of edits.
    try {
      for (const runId of ids) {
        if (controller.signal.aborted) break;
        setOutputs((current) => ({ ...current, [runId]: { ...current[runId], phase: "generating", error: undefined } }));
        try {
          const result = await generateText(runId, request, controller.signal);
          if (controller.signal.aborted) break;
          setOutputs((current) => ({ ...current, [runId]: { phase: "done", result, request } }));
        } catch (error) {
          if (controller.signal.aborted) break;
          setOutputs((current) => ({ ...current, [runId]: {
            ...current[runId], phase: "failed",
            error: error instanceof Error ? error.message : "生成失败，请重试。",
          } }));
        }
      }
    } finally {
      if (generationController.current === controller) generationController.current = null;
      if (!controller.signal.aborted) setGenerating(false);
    }
  }

  function cancelGeneration() {
    generationController.current?.abort();
    generationController.current = null;
    setGenerating(false);
    setOutputs((current) => Object.fromEntries(Object.entries(current).map(([runId, output]) => [
      runId, output.phase === "queued" || output.phase === "generating"
        ? { ...output, phase: "failed", error: "已取消本次生成请求，保留上次结果。" } : output,
    ])));
  }

  return (
    <section className="live-comparison" id="live-comparison" aria-labelledby={`${id}-title`}>
      <header className="live-comparison__heading">
        <div><p className="live-comparison__eyebrow">REAL RUN COMPARISON</p>
          <h2 id={`${id}-title`}>两份真实训练，放在一起看。</h2>
          <p>并排查看本机保存的真实任务，用相同提示词与采样参数比较续写。</p>
        </div>
        <button type="button" className="live-comparison__refresh" onClick={comparison.refresh} disabled={comparison.listLoading}>
          <RefreshCw size={13} /> 刷新任务
        </button>
      </header>

      {comparison.listError && <p className="live-comparison__error" role="alert">读取本地任务失败：{comparison.listError}。请确认本地训练服务已启动后重试。</p>}

      <div className="live-comparison__selectors">
        {([0, 1] as const).map((side) => (
          <label key={side} htmlFor={`${id}-run-${side}`}>
            <span><i className={`live-comparison__dot live-comparison__dot--${side}`} />实验 {side === 0 ? "A" : "B"}</span>
            <select id={`${id}-run-${side}`} value={comparison.pair[side]}
              onChange={(event) => comparison.selectRun(side, event.target.value)}
              disabled={comparison.runs.length === 0}>
              <option value="">{comparison.listLoading ? "正在读取任务…" : "选择一个真实训练任务"}</option>
              {comparison.runs.map((run) => <option key={run.id} value={run.id} disabled={comparison.pair[side === 0 ? 1 : 0] === run.id}>
                {run.name} · {statusLabels[run.status]}
              </option>)}
            </select>
          </label>
        ))}
      </div>

      <div className="live-comparison__run-grid">
        {comparison.pair.map((runId, side) => {
          const snapshotView = snapshotViews[side];
          if (!snapshotView) return <div className="live-comparison__run-empty" key={side} role="status">
            <GitCompareArrows size={22} /><p>{runId ? "正在读取真实训练记录…" : "选择任务后展示模型、语料与训练预算。"}</p>
            {comparison.errors[runId] && <p className="live-comparison__error" role="alert">{comparison.errors[runId]}</p>}
          </div>;
          const { snapshot, stats, view } = snapshotView;
          return <article className={`live-comparison__run live-comparison__run--${side}`} key={runId}>
            <div className="live-comparison__run-heading"><strong><i className={`live-comparison__dot live-comparison__dot--${side}`} />{snapshot.run.name}</strong><span>{statusLabels[snapshot.run.status]}</span></div>
            <p className="live-comparison__architecture">{snapshot.run.config.nLayers} 层 × {snapshot.run.config.dModel} 维 · {snapshot.run.device?.toUpperCase() ?? "设备待定"} · Seed {snapshot.run.config.seed}</p>
            <dl className="live-comparison__stats">
              <div><dt>参数量</dt><dd>{format(stats.parameters)}</dd></div>
              <div><dt>实际词表</dt><dd>{format(stats.vocabulary)}</dd></div>
              <div><dt>语料字符</dt><dd>{format(stats.characters)}</dd></div>
              <div><dt>训练 / 验证 tokens</dt><dd>{format(stats.trainTokens)} / {format(stats.validationTokens)}</dd></div>
              <div><dt>实际 / 目标步数</dt><dd>{format(snapshot.run.step)} / {format(snapshot.run.maxSteps)}</dd></div>
              <div><dt>已处理 tokens</dt><dd>{format(stats.tokensSeen)}</dd></div>
              <div><dt>最近训练 Loss</dt><dd>{format(view.training.at(-1)?.loss, 4)}</dd></div>
              <div><dt>最近验证 Loss</dt><dd>{format(view.validation.at(-1)?.loss, 4)}</dd></div>
            </dl>
            {snapshot.run.config.corpusSource && <p className="live-comparison__source">语料来源：{snapshot.run.config.corpusSource}</p>}
            {snapshot.run.config.tokenizerCorpusText && <p className="live-comparison__shared-vocab">使用独立参考文本拟合字符词表</p>}
            {(comparison.errors[runId] || snapshot.run.error) && <p className="live-comparison__error" role="alert">{comparison.errors[runId] ?? snapshot.run.error}</p>}
          </article>;
        })}
      </div>

      <div className="live-comparison__chart-heading"><h3>训练与验证曲线</h3>
        <span role="status">{comparison.refreshing ? "正在同步真实指标…" : "运行中任务每 3 秒刷新"}</span>
      </div>
      <div className="live-comparison__metrics" role="group" aria-label="真实任务对比指标">
        {metrics.map((item) => <button type="button" key={item.key} aria-pressed={metric === item.key} onClick={() => setMetric(item.key)}>{item.label}</button>)}
      </div>
      {hasChart ? <TrainingChart runs={chartRuns} selectedRunId={leftId || rightId} metric={metric} step={currentStep} maxSteps={chartMaxSteps} compare />
        : <div className="live-comparison__chart-empty"><GitCompareArrows size={26} /><p>所选任务有真实训练指标后，曲线会显示在这里。</p></div>}
      <p className="live-comparison__caution">曲线用于观察各自的学习过程。语料或词表不同，验证 Loss 与困惑度不可直接排名；即使共享词表，不同验证文本也代表不同的预测任务。训练中的验证最多读取各自验证集前 5 个 batch；共同评测另行计算，覆盖范围见下方。</p>
      {renderCommonEvaluation?.(comparison.pair)}

      <div className="live-comparison__generation-heading"><div><Sparkles size={15} /><h3>同一段提示，两份模型的回答</h3></div><span>按顺序读取保存的检查点 · CPU 推理</span></div>
      <form className="live-comparison__generation-form" onSubmit={(event) => void generateComparison(event)}>
        <label className="live-comparison__prompt-field" htmlFor={`${id}-prompt`}><span>相同提示词</span><textarea id={`${id}-prompt`} value={prompt} required rows={2} onChange={(event) => setPrompt(event.target.value)} /></label>
        <div className="live-comparison__quick-prompts" role="group" aria-label="对比提示词预设"><span>试试：</span>{["清晨，", "寶玉道：“"].map((value) => <button type="button" key={value} onClick={() => setPrompt(value)}>{value}</button>)}</div>
        <div className="live-comparison__generation-controls">
          <label htmlFor={`${id}-checkpoint`}><span>检查点</span><select id={`${id}-checkpoint`} value={checkpoint} onChange={(event) => setCheckpoint(event.target.value === "best" ? "best" : "latest")}><option value="best">最佳验证 · best</option><option value="latest">最近保存 · latest</option></select></label>
          <label htmlFor={`${id}-tokens`}><span>生成 tokens</span><input id={`${id}-tokens`} value={maxTokens} type="number" min={1} step={1} required onChange={(event) => setMaxTokens(event.target.value)} /></label>
          <label htmlFor={`${id}-seed`}><span>相同随机种子</span><input id={`${id}-seed`} value={seed} type="number" min={0} step={1} required onChange={(event) => setSeed(event.target.value)} /></label>
          <button type="submit" className="live-comparison__generate-button" disabled={!canGenerate || generating}><Sparkles size={13} />{generating ? "正在依次生成…" : "生成并比较"}</button>
          {generating && <button type="button" className="live-comparison__cancel" onClick={cancelGeneration}>取消请求</button>}
        </div>
        <details className="live-comparison__sampling"><summary>共享采样参数 <ChevronDown size={12} /></summary><div>
          <label htmlFor={`${id}-temperature`}><span>温度</span><input id={`${id}-temperature`} value={temperature} type="number" min={0.000001} step="any" required onChange={(event) => setTemperature(event.target.value)} /></label>
          <label htmlFor={`${id}-top-k`}><span>Top-k · 空为不限</span><input id={`${id}-top-k`} value={topK} type="number" min={1} step={1} onChange={(event) => setTopK(event.target.value)} /></label>
          <label htmlFor={`${id}-top-p`}><span>Top-p</span><input id={`${id}-top-p`} value={topP} type="number" min={0.000001} max={1} step="any" required onChange={(event) => setTopP(event.target.value)} /></label>
        </div></details>
      </form>
      {!canGenerate && <p className="live-comparison__generation-note">请选择两份已保存检查点的任务，再生成同一提示词的对照结果。</p>}
      {generationError && <p className="live-comparison__error" role="alert">{generationError}</p>}
      <div className="live-comparison__outputs">
        {comparison.pair.map((runId, side) => {
          const snapshot = comparison.snapshots[runId];
          const output = outputs[runId];
          const preview = snapshotViews[side]?.view.sample;
          return <article className={`live-comparison__output live-comparison__output--${side}`} key={runId || side}>
            <div className="live-comparison__output-heading"><strong><i className={`live-comparison__dot live-comparison__dot--${side}`} />{snapshot?.run.name ?? `实验 ${side === 0 ? "A" : "B"}`}</strong>
              <span role="status">{output?.phase === "queued" ? "排队等待" : output?.phase === "generating" ? "正在生成完整文本…" : output?.result ? `实际 ${output.result.checkpoint} · 第 ${output.result.step} 步` : preview ? `${snapshot?.run.status === "completed" ? "训练结束预览" : "验证节点预览"} · 第 ${preview.step} 步` : "等待生成"}</span>
            </div>
            {output?.error && <p className="live-comparison__error" role="alert">{output.error}</p>}
            {output?.result ? <>
              <p className="live-comparison__recorded-prompt"><span>提示词</span>{output.result.prompt}</p>
              <p className="live-comparison__generated-text" tabIndex={0} aria-label={`实验${side === 0 ? "A" : "B"}真实生成全文`}>{output.result.result.new_text || "（模型没有新增文本）"}</p>
              <div className="live-comparison__output-meta"><span>{output.result.result.new_token_ids.length} tokens · Seed {output.request?.seed}</span><span>温度 {output.request?.temperature} · Top-k {output.request?.topK ?? "不限"} · Top-p {output.request?.topP}</span></div>
              {(output.phase === "queued" || output.phase === "generating" || output.phase === "failed") && <p className="live-comparison__generation-note">上方保留的是上一次成功生成的结果。</p>}
            </> : preview ? <>
              <p className="live-comparison__recorded-prompt"><span>提示词</span>{preview.prompt}</p>
              <p className="live-comparison__generated-text" tabIndex={0} aria-label={`实验${side === 0 ? "A" : "B"}训练预览全文`}>{preview.newText || "（模型没有新增文本）"}</p>
              <div className="live-comparison__output-meta"><span>{preview.newTokenCount === null ? "已保存完整样例" : `${preview.newTokenCount} tokens`} · Seed {snapshot?.run.config.seed}</span><span>温度 0.8 · Top-k {Math.min(20, snapshotViews[side]?.stats.vocabulary ?? 20)} · Top-p 0.95</span></div>
              <p className="live-comparison__generation-note">来自该任务最后一次保存的真实 sample 事件。</p>
            </> : <p className="live-comparison__output-placeholder">生成后展示模型的真实续写全文，不预置示例内容。</p>}
          </article>;
        })}
      </div>
    </section>
  );
}
