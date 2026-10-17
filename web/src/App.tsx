import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, ReactNode } from "react";
import {
  Activity,
  ArrowDownToLine,
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Box,
  Braces,
  Check,
  ChevronRight,
  CircleHelp,
  Cpu,
  Database,
  FileJson,
  FlaskConical,
  GitCompareArrows,
  Layers3,
  LayoutDashboard,
  LoaderCircle,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Terminal,
  TrendingDown,
  Upload,
  Waves,
  X,
} from "lucide-react";
import TrainingChart from "./components/TrainingChart";
import type { Metric } from "./components/TrainingChart";
import GenerationLab from "./components/GenerationLab";
import LiveTrainingPanel from "./components/LiveTrainingPanel";
import LiveRunComparison from "./components/LiveRunComparison";
import CommonEvaluation from "./components/CommonEvaluation";
import LifecycleDashboard from "./components/LifecycleDashboard";
import ModelTraceExplorer from "./components/ModelTraceExplorer";
import TrainingStepExplorer from "./components/TrainingStepExplorer";
import { usePlayback } from "./hooks/usePlayback";
import {
  compact,
  count,
  latestRecordedPoint,
  parseExperimentData,
} from "./lib/data";
import type { ExperimentData, ExperimentRun } from "./lib/types";

const metrics: { id: Metric; name: string }[] = [
  { id: "loss", name: "损失 Loss" },
  { id: "perplexity", name: "困惑度" },
  { id: "throughput", name: "训练吞吐" },
  { id: "learningRate", name: "学习率" },
  { id: "gradientNorm", name: "梯度范数" },
  { id: "memory", name: "设备内存" },
];

function currentSection() {
  const anchor = window.location.hash.slice(1);
  if (anchor.startsWith("step-")) return "training-step";
  return anchor.startsWith("trace-") ? "model-trace" : anchor || "lifecycle";
}

function downloadData(data: ExperimentData) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = "tinyllm-experiments.json";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function App() {
  const [data, setData] = useState<ExperimentData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [importing, setImporting] = useState(false);
  const [dataVersion, setDataVersion] = useState(0);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const controller = new AbortController();
    setError(null);
    fetch(`${import.meta.env.BASE_URL}data/experiments.json`, {
      signal: controller.signal,
    })
      .then((response) => {
        if (!response.ok)
          throw new Error(`数据加载失败（HTTP ${response.status}）`);
        return response.json() as Promise<unknown>;
      })
      .then((value) => setData(parseExperimentData(value)))
      .catch((cause: unknown) => {
        if (!controller.signal.aborted)
          setError(
            cause instanceof Error ? cause.message : "训练数据加载失败。",
          );
      });
    return () => controller.abort();
  }, [retry]);

  async function importData(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setImporting(true);
    try {
      if (file.size > 10 * 1024 * 1024)
        throw new Error("文件超过 10 MB，请导入精简的实验快照。");
      const imported: unknown = JSON.parse(await file.text());
      setData(parseExperimentData(imported));
      setDataVersion((version) => version + 1);
      setError(null);
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : "导入失败，请检查 JSON 文件。",
      );
    } finally {
      setImporting(false);
      event.target.value = "";
    }
  }

  if (!data)
    return (
      <main className="initial-state">
        <div className="brand-mark">
          <Waves size={25} />
        </div>
        <h1>TinyLLM 实验室</h1>
        {error ? (
          <>
            <p role="alert">{error}</p>
            <button
              className="button primary"
              onClick={() => setRetry((value) => value + 1)}
            >
              <RefreshCw size={16} />
              重新加载
            </button>
          </>
        ) : (
          <>
            <LoaderCircle className="loading-spinner" size={22} />
            <p>正在读取真实训练记录…</p>
          </>
        )}
      </main>
    );

  return (
    <>
      <input
        ref={fileInput}
        className="visually-hidden"
        type="file"
        accept=".json,application/json"
        aria-label="导入实验快照"
        onChange={(event) => void importData(event)}
        disabled={importing}
      />
      <Dashboard
        key={dataVersion}
        data={data}
        onExport={() => downloadData(data)}
        onImport={() => fileInput.current?.click()}
        importing={importing}
        error={error}
        onDismissError={() => setError(null)}
      />
    </>
  );
}

function Dashboard({
  data,
  onExport,
  onImport,
  importing,
  error,
  onDismissError,
}: {
  data: ExperimentData;
  onExport: () => void;
  onImport: () => void;
  importing: boolean;
  error: string | null;
  onDismissError: () => void;
}) {
  const [selectedRunId, setSelectedRunId] = useState(
    data.runs.find((run) => run.id === "expanded")?.id ??
      data.runs[0]?.id ??
      "",
  );
  const [metric, setMetric] = useState<Metric>("loss");
  const [compare, setCompare] = useState(false);
  const [section, setSection] = useState(currentSection);
  useEffect(() => {
    const updateSection = () => setSection(currentSection());
    window.addEventListener("hashchange", updateSection);
    return () => window.removeEventListener("hashchange", updateSection);
  }, []);
  const [corpusTab, setCorpusTab] = useState<"train" | "validation">("train");
  const selectedRun =
    data.runs.find((run) => run.id === selectedRunId) ?? data.runs[0];
  const maxStep = Math.max(
    ...data.runs.map((run) => run.trainingConfig.max_steps),
  );
  const playback = usePlayback(maxStep);
  if (!selectedRun)
    return <main className="initial-state">没有可展示的实验。</main>;
  const current = latestRecordedPoint(selectedRun.training, playback.step);
  const currentValidation = latestRecordedPoint(
    selectedRun.validation,
    playback.step,
  );
  const recordedValidation = selectedRun.validation.filter(
    (point) => point.step <= playback.step,
  );
  const bestSoFar = recordedValidation.reduce<number | undefined>(
    (best, point) =>
      best === undefined ? point.loss : Math.min(best, point.loss),
    undefined,
  );
  const baseline = data.runs[0];
  const parameterRatio = baseline
    ? selectedRun.parameters / baseline.parameters
    : 1;
  const dtype =
    selectedRun.dtype === "torch.float32"
      ? "FP32"
      : selectedRun.dtype.replace("torch.", "").toUpperCase();
  const capacities = data.runs.map((run) => run.parameters);
  const corpusCharacters = Array.from(data.corpus.text).length;
  const trainPercentage = Math.round(
    (Array.from(data.corpus.trainText).length / corpusCharacters) * 100,
  );
  const generationCount = selectedRun.samples.find(
    (sample) => sample.checkpoint === "latest",
  )?.newTokenCount;
  const completed = playback.step === maxStep;
  const sameData = data.runs.every(
    (run) =>
      run.dataFingerprint === selectedRun.dataFingerprint &&
      run.tokenizerFingerprint === selectedRun.tokenizerFingerprint,
  );
  const navigation = [
    { id: "lifecycle", label: "完整训练周期", icon: Layers3 },
    { id: "model-trace", label: "Token 与模型内部", icon: Braces },
    { id: "training-step", label: "损失、反传与更新", icon: TrendingDown },
    { id: "overview", label: "实验概览", icon: LayoutDashboard },
    { id: "live-training", label: "训练工作台", icon: FlaskConical },
    { id: "live-generation", label: "文本生成", icon: Sparkles },
    { id: "live-comparison", label: "中文语料对比", icon: GitCompareArrows },
    { id: "training", label: "历史训练", icon: Activity },
    { id: "data", label: "数据与架构", icon: Database },
    { id: "comparison", label: "历史实验对比", icon: GitCompareArrows },
  ];

  return (
    <div className="workspace">
      <aside className="sidebar">
        <a href="#lifecycle" className="brand" aria-label="TinyLLM 完整训练周期">
          <span className="brand-mark">
            <Waves size={22} strokeWidth={2.5} />
          </span>
          <span>
            TinyLLM<span className="brand-subtitle">训练实验室</span>
          </span>
          <span className="version">v0.3</span>
        </a>
        <div className="workspace-switch">
          <span className="project-icon">
            <Box size={17} />
          </span>
          <div>
            <strong>TinyLLM 项目</strong>
            <small>本地实验工作空间</small>
          </div>
          <ChevronRight size={14} />
        </div>
        <div className="nav-label">工作空间</div>
        <nav aria-label="主要导航">
          {navigation.map(({ id, label, icon: Icon }) => (
            <a
              key={id}
              href={`#${id}`}
              className={`nav-link ${section === id ? "active" : ""}`}
              onClick={() => setSection(id)}
              aria-current={section === id ? "location" : undefined}
            >
              <Icon size={18} />
              <span>{label}</span>
              {id === "overview" && (
                <span className="nav-count">{data.runs.length}</span>
              )}
            </a>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="local-note">
            <span className="status-dot" />
            <span>全部数据保存在本地</span>
          </div>
          <div className="sidebar-guide">
            <BookOpen size={19} />
            <strong>让每一步学习都可见</strong>
            <p>从语料准备到独立测试，追踪每轮训练的真实结果。</p>
            <a href="#data" onClick={() => setSection("data")}>
              了解实验数据 <ArrowUpRight size={13} />
            </a>
          </div>
          <div className="sidebar-footer">
            <span className="avatar">T</span>
            <span>
              TinyLLM Workspace<small>PyTorch · React</small>
            </span>
          </div>
        </div>
      </aside>

      <div className="main-shell">
        <header className="topbar">
          <div className="breadcrumb">
            <span>工作空间</span>
            <ChevronRight size={13} />
            <span>TinyLLM</span>
            <ChevronRight size={13} />
            <strong>{navigation.find((item) => item.id === section)?.label ?? "完整训练周期"}</strong>
          </div>
          <div className="topbar-actions">
            <span className="hardware-chip">
              <span className="status-dot" />
              本地 PyTorch
              <span className="chip-divider" />
              训练实验室
            </span>
            <details className="help-menu">
              <summary aria-label="数据说明">
                <CircleHelp size={18} />
              </summary>
              <div>
                <strong>关于这些数据</strong>
                <p>
                  训练工作台连接本地 PyTorch 后端，可配置和启动真实训练。
                  完整训练周期读取本地训练产物，后端离线时展示记录快照。
                  下方的历史回放只改变记录的展示进度。
                </p>
              </div>
            </details>
          </div>
        </header>

        <main className="main-content">
          {error && (
            <div className="error-banner" role="alert">
              <span>{error}</span>
              <button
                className="icon-button"
                onClick={onDismissError}
                aria-label="关闭错误提示"
              >
                <X size={16} />
              </button>
            </div>
          )}
          <LifecycleDashboard
            onOpenTraining={() => {
              setSection("live-training");
              window.location.hash = "live-training";
              document.getElementById("live-training")?.scrollIntoView({
                behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
                  ? "instant"
                  : "smooth",
                block: "start",
              });
            }}
          />

          <ModelTraceExplorer />
          <TrainingStepExplorer />

          <section className="page-heading" id="overview">
            <div>
              <div className="eyebrow">
                <span className="eyebrow-line" />
                TRAINING OBSERVATORY
              </div>
              <h1>
                看见模型如何学习<span className="heading-dot">.</span>
              </h1>
              <p>配置模型、启动真实训练，在每一步更新中观察模型如何学习。</p>
            </div>
            <div className="heading-actions">
              <button
                className="button secondary"
                onClick={onImport}
                disabled={importing}
              >
                {importing ? (
                  <LoaderCircle className="loading-spinner" size={15} />
                ) : (
                  <Upload size={15} />
                )}
                导入记录
              </button>
              <button className="button primary" onClick={onExport}>
                <ArrowDownToLine size={15} />
                导出数据
              </button>
            </div>
          </section>

          <LiveTrainingPanel corpusText={data.corpus.text} />
          <LiveRunComparison renderCommonEvaluation={(runIds) => <CommonEvaluation runIds={runIds} />} />

          <div className="section-heading historical-heading">
            <div>
              <div className="eyebrow">RECORDED EXPERIMENTS</div>
              <h2>历史实验对照</h2>
            </div>
            <span className="muted-text">
              {compact(Math.min(...capacities))} /{" "}
              {compact(Math.max(...capacities))} · 保留原始训练记录
            </span>
          </div>
          <div className="experiment-toolbar">
            <div className="experiment-tabs" role="group" aria-label="选择实验">
              {data.runs.map((run) => (
                <button
                  key={run.id}
                  className={`experiment-tab ${selectedRun.id === run.id ? "selected" : ""}`}
                  onClick={() => setSelectedRunId(run.id)}
                  aria-pressed={selectedRun.id === run.id}
                >
                  <span
                    className={`model-dot ${run.id === "expanded" ? "green" : ""}`}
                  />
                  {run.shortName}
                  <span>{compact(run.parameters)}</span>
                </button>
              ))}
            </div>
            <span className="recorded-status">
              <Check size={13} />{" "}
              {playback.playing
                ? "历史记录回放中"
                : completed
                  ? "训练已完成"
                  : "历史记录"}
              <span className="subtle-dot">·</span> Seed{" "}
              {selectedRun.trainingConfig.seed}
            </span>
          </div>

          <section className="metrics-grid" aria-label="当前训练指标">
            <MetricCard
              label="模型参数量"
              icon={<Box size={17} />}
              value={compact(selectedRun.parameters)}
              suffix="params"
              detail={`${selectedRun.model.n_layers} 层 Transformer · ${selectedRun.model.d_model} 维隐藏层`}
              badge={
                parameterRatio > 1
                  ? `↑ ${parameterRatio.toFixed(1)}× 容量`
                  : "基础模型"
              }
              tone="green"
            >
              <Layers3 className="capacity-icon" size={25} strokeWidth={1.3} />
            </MetricCard>
            <MetricCard
              label="训练损失"
              icon={<TrendingDown size={17} />}
              value={current?.loss.toFixed(4) ?? "—"}
              detail={`交叉熵 · 已记录 Step ${current?.step ?? "—"}`}
              badge={
                current
                  ? `↓ ${((1 - current.loss / selectedRun.training[0].loss) * 100).toFixed(1)}%`
                  : "等待记录"
              }
              tone="green"
            >
              <MiniSparkline
                values={selectedRun.training
                  .filter((point) => point.step <= playback.step)
                  .map((point) => point.loss)}
              />
            </MetricCard>
            <MetricCard
              label="验证损失"
              icon={<Activity size={17} />}
              value={currentValidation?.loss.toFixed(4) ?? "—"}
              detail={`当前已见最低 ${bestSoFar?.toFixed(4) ?? "—"}`}
              badge={
                currentValidation &&
                bestSoFar !== undefined &&
                currentValidation.loss > bestSoFar + 0.1
                  ? "关注过拟合"
                  : "观察泛化"
              }
              tone="orange"
            >
              <MiniSparkline
                values={recordedValidation.map((point) => point.loss)}
                color="#e3a06a"
              />
            </MetricCard>
            <MetricCard
              label="训练 Token 数"
              icon={<Braces size={17} />}
              value={
                current ? `${(current.tokensSeen / 1000).toFixed(1)}K` : "—"
              }
              detail={`${count(data.corpus.trainTokens)} 语料 tokens · Batch ${selectedRun.trainingConfig.batch_size}`}
              badge={`${selectedRun.durationSeconds.toFixed(2)}s 总耗时`}
              tone="neutral"
            >
              <MiniSparkline
                values={selectedRun.training
                  .filter((point) => point.step <= playback.step)
                  .map((point) => point.tokensSeen)}
                color="#8f9eb1"
              />
            </MetricCard>
          </section>

          <div className="training-layout" id="training">
            <section className="panel training-panel">
              <div className="panel-heading">
                <div>
                  <div className="eyebrow">TRAINING METRICS</div>
                  <h2>
                    学习曲线{" "}
                    <span className="tiny-label">
                      {selectedRun.training.length} 个训练记录点
                    </span>
                  </h2>
                </div>
                <label className="compare-switch">
                  <input
                    type="checkbox"
                    checked={compare}
                    onChange={(event) => setCompare(event.target.checked)}
                  />
                  <span className="switch-track" />
                  对比模型
                </label>
              </div>
              <div
                className="metric-tabs"
                role="group"
                aria-label="选择训练指标"
              >
                {metrics.map((item) => (
                  <button
                    key={item.id}
                    className={metric === item.id ? "active" : ""}
                    aria-pressed={metric === item.id}
                    onClick={() => setMetric(item.id)}
                  >
                    {item.name}
                  </button>
                ))}
              </div>
              <TrainingChart
                runs={data.runs}
                selectedRunId={selectedRun.id}
                metric={metric}
                step={playback.step}
                compare={compare}
              />
              <div className="chart-caption">
                <span>
                  <span className="mini-dot" />
                  源于实际训练日志，无平滑处理
                </span>
                <span>横轴：训练步数 · 悬停或用方向键查看</span>
              </div>
            </section>

            <aside className="panel run-panel">
              <div className="panel-heading">
                <div>
                  <div className="eyebrow">EXPERIMENT</div>
                  <h2>本次实验</h2>
                </div>
                <span className="square-icon">
                  <FlaskConical size={18} />
                </span>
              </div>
              <div className="run-identity">
                <span className="model-illustration">
                  <Layers3 size={30} strokeWidth={1.5} />
                </span>
                <div>
                  <h3>{selectedRun.shortName}</h3>
                  <p>Decoder-only Transformer</p>
                </div>
              </div>
              <dl className="run-details">
                <div>
                  <dt>模型结构</dt>
                  <dd>
                    {selectedRun.model.n_layers} 层 /{" "}
                    {selectedRun.model.n_heads} 注意力头
                  </dd>
                </div>
                <div>
                  <dt>隐藏维度 / FFN</dt>
                  <dd>
                    {selectedRun.model.d_model} / {selectedRun.model.d_ff}
                  </dd>
                </div>
                <div>
                  <dt>上下文长度</dt>
                  <dd>{selectedRun.model.context_length} tokens</dd>
                </div>
                <div>
                  <dt>优化器</dt>
                  <dd>AdamW</dd>
                </div>
                <div>
                  <dt>学习率</dt>
                  <dd>{current?.learningRate.toExponential(1) ?? "—"}</dd>
                </div>
                <div>
                  <dt>累计训练步数</dt>
                  <dd>
                    {playback.step} <span>/ {maxStep}</span>
                  </dd>
                </div>
              </dl>
              <div className="checkpoint-note">
                <span className="checkmark">
                  <Check size={13} />
                </span>
                <div>
                  <strong>最佳检查点 · Step {selectedRun.bestStep}</strong>
                  <p>验证 Loss {selectedRun.bestValidationLoss.toFixed(4)}</p>
                </div>
              </div>
              <div className="run-footer">
                <Cpu size={14} />
                {selectedRun.device.toUpperCase()} 加速<span>{dtype}</span>
                <span>可复现 Seed {selectedRun.trainingConfig.seed}</span>
              </div>
            </aside>
          </div>

          <section className="playback-panel" aria-label="训练回放">
            <div className="playback-title">
              <span className="playback-icon">
                <Activity size={19} />
              </span>
              <div>
                <strong>训练回放</strong>
                <small>
                  {completed
                    ? "全部记录已呈现"
                    : `最近训练记录：Step ${current?.step ?? "—"}`}
                </small>
              </div>
            </div>
            <div className="playback-buttons">
              <button
                className="icon-button"
                onClick={() => playback.seek(1)}
                aria-label="回到第 1 步"
              >
                <RotateCcw size={16} />
              </button>
              <button
                className="play-button"
                onClick={playback.toggle}
                aria-label={
                  playback.reducedMotion
                    ? "查看下一记录步"
                    : playback.playing
                      ? "暂停回放"
                      : "播放训练回放"
                }
              >
                {playback.playing ? (
                  <Pause size={16} fill="currentColor" />
                ) : (
                  <Play size={16} fill="currentColor" />
                )}
              </button>
            </div>
            <div className="playback-timeline">
              <label className="visually-hidden" htmlFor="training-playback-step">
                训练步数
              </label>
              <input
                id="training-playback-step"
                type="range"
                min={1}
                max={maxStep}
                value={playback.step}
                onChange={(event) => playback.seek(Number(event.target.value))}
              />
              <div className="timeline-ticks">
                <span>Step 1</span>
                <span>100</span>
                <span>200</span>
                <span>300</span>
                <span>400</span>
                <span>{maxStep}</span>
              </div>
            </div>
            <label className="speed-control">
              <span className="visually-hidden">回放速度</span>
              <select
                value={playback.speed}
                onChange={(event) =>
                  playback.setSpeed(Number(event.target.value))
                }
                disabled={playback.reducedMotion}
              >
                <option value={1}>1×</option>
                <option value={2}>2×</option>
                <option value={4}>4×</option>
              </select>
            </label>
            <span className="step-display">
              {String(playback.step).padStart(3, "0")}
              <span> / {maxStep}</span>
            </span>
          </section>

          <section className="pipeline-section">
            <div className="section-heading">
              <div>
                <div className="eyebrow">THE COMPLETE JOURNEY</div>
                <h2>一条完整的训练链路</h2>
              </div>
              <span className="muted-text">每一个阶段，都有真实数据</span>
            </div>
            <div className="pipeline">
              {[
                {
                  icon: FileJson,
                  name: "原始语料",
                  value: `${count(corpusCharacters)} 字符`,
                  note: "UTF-8 中文文本",
                },
                {
                  icon: Braces,
                  name: "字符分词",
                  value: `${data.corpus.vocabSize} 词表`,
                  note: "仅在训练集拟合",
                },
                {
                  icon: Database,
                  name: "构建 Batch",
                  value: `${selectedRun.trainingConfig.batch_size} × ${selectedRun.model.context_length}`,
                  note: "输入与标签错开一位",
                },
                {
                  icon: Cpu,
                  name: "模型训练",
                  value: `${selectedRun.trainingConfig.max_steps} steps`,
                  note: "反向传播 + AdamW",
                },
                {
                  icon: Layers3,
                  name: "验证与保存",
                  value: `最佳 Step ${selectedRun.bestStep}`,
                  note: "best.pt / latest.pt",
                },
                {
                  icon: Sparkles,
                  name: "文本生成",
                  value:
                    generationCount === undefined
                      ? "暂无记录"
                      : `${generationCount} tokens`,
                  note: "自回归 + KV Cache",
                },
              ].map(({ icon: Icon, name, value, note }, index) => (
                <div className="pipeline-step" key={name}>
                  <div className="pipeline-top">
                    <span className="pipeline-icon">
                      <Icon size={18} />
                    </span>
                    {index < 5 && (
                      <span className="pipeline-connector">
                        <ArrowRight size={13} />
                      </span>
                    )}
                  </div>
                  <span className="pipeline-number">0{index + 1}</span>
                  <h3>{name}</h3>
                  <strong>{value}</strong>
                  <p>{note}</p>
                </div>
              ))}
            </div>
          </section>

          <GenerationLab runs={data.runs} selectedRunId={selectedRun.id} />

          <section className="data-layout" id="data">
            <div className="panel corpus-panel">
              <div className="panel-heading">
                <div>
                  <div className="eyebrow">DATASET</div>
                  <h2>模型读过的文字</h2>
                </div>
                <span className="subtle-badge">sample.txt</span>
              </div>
              <div className="split-label">
                <span>
                  <span className="mini-dot" />
                  训练集{" "}
                  <strong>{count(data.corpus.trainTokens)} tokens</strong>
                </span>
                <span>
                  <span className="mini-dot orange" />
                  验证集 <strong>{data.corpus.validationTokens} tokens</strong>
                </span>
              </div>
              <div className="split-bar">
                <span style={{ flex: data.corpus.trainTokens }} />
                <span style={{ flex: data.corpus.validationTokens }} />
              </div>
              <div className="corpus-tabs">
                <button
                  className={corpusTab === "train" ? "active" : ""}
                  onClick={() => setCorpusTab("train")}
                  aria-pressed={corpusTab === "train"}
                >
                  训练文本
                </button>
                <button
                  className={corpusTab === "validation" ? "active" : ""}
                  onClick={() => setCorpusTab("validation")}
                  aria-pressed={corpusTab === "validation"}
                >
                  验证文本
                </button>
                <span>
                  按原文 {trainPercentage}% / {100 - trainPercentage}% 切分
                </span>
              </div>
              <div
                className="corpus-text"
                tabIndex={0}
                aria-label={
                  corpusTab === "train" ? "训练文本内容" : "验证文本内容"
                }
              >
                {corpusTab === "train"
                  ? data.corpus.trainText
                  : data.corpus.validationText}
              </div>
              <p className="data-footnote">
                Token 数包含 EOS。验证实际评估 {data.corpus.validationTargets}{" "}
                个预测标签，未使用训练文本拟合验证词表。
              </p>
            </div>
            <Architecture run={selectedRun} />
          </section>

          <section className="panel comparison-panel" id="comparison">
            <div className="panel-heading">
              <div>
                <div className="eyebrow">SIDE BY SIDE</div>
                <h2>模型变大，发生了什么？</h2>
              </div>
              <span className="subtle-badge">
                <GitCompareArrows size={13} />
                {sameData ? "相同语料 · 相同词表" : "数据身份不同，请谨慎比较"}
              </span>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th scope="col">实验</th>
                    <th scope="col">参数量</th>
                    <th scope="col">最终训练 Loss</th>
                    <th scope="col">最佳验证 Loss</th>
                    <th scope="col">最终验证 Loss</th>
                    <th scope="col">训练耗时</th>
                  </tr>
                </thead>
                <tbody>
                  {data.runs.map((run) => (
                    <tr
                      key={run.id}
                      className={
                        run.id === selectedRun.id ? "selected-row" : ""
                      }
                    >
                      <th scope="row">
                        <span
                          className={`model-dot ${run.id === "expanded" ? "green" : ""}`}
                        />
                        {run.shortName}
                        <small>
                          {run.model.n_layers} layers · {run.model.d_model} dim
                        </small>
                      </th>
                      <td>{count(run.parameters)}</td>
                      <td className="train-value">
                        {run.training.at(-1)?.loss.toFixed(4) ?? "—"}
                      </td>
                      <td>
                        {run.bestValidationLoss.toFixed(4)}
                        <small>Step {run.bestStep}</small>
                      </td>
                      <td>{run.finalValidationLoss.toFixed(4)}</td>
                      <td>{run.durationSeconds.toFixed(2)}s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="insight-note">
              <span className="insight-icon">
                <FlaskConical size={18} />
              </span>
              <div>
                <strong>更低的训练损失，是否意味着更好的模型？</strong>
                <p>
                  这份语料很小，扩大模型后更容易记住原文。结合验证损失与生成文本重合情况，才能区分记忆与泛化；单个随机种子的结果仅代表本次实验。
                </p>
              </div>
            </div>
          </section>

          <footer className="page-footer">
            <span>
              <span className="status-dot" />
              本地 PyTorch · 实时训练与历史记录
            </span>
            <span>
              TinyLLM <span className="footer-separator">/</span> Built to
              understand, step by step.
            </span>
          </footer>
        </main>
      </div>
    </div>
  );
}

function MetricCard({
  label,
  icon,
  value,
  suffix,
  detail,
  badge,
  tone,
  children,
}: {
  label: string;
  icon: ReactNode;
  value: string;
  suffix?: string;
  detail: string;
  badge: string;
  tone: "green" | "orange" | "neutral";
  children: ReactNode;
}) {
  return (
    <article className="metric-card">
      <div className="metric-card-label">
        {label}
        <span>{icon}</span>
      </div>
      <div className="metric-card-value">
        {value}
        {suffix && <span>{suffix}</span>}
      </div>
      <div className="metric-card-bottom">
        <span className={`metric-badge ${tone}`}>{badge}</span>
        {children}
      </div>
      <p>{detail}</p>
    </article>
  );
}

function MiniSparkline({
  values,
  color = "#159d80",
}: {
  values: number[];
  color?: string;
}) {
  if (values.length < 2) return <span className="sparkline-placeholder" />;
  const min = Math.min(...values);
  const span = Math.max(...values) - min || 1;
  const points = values
    .map(
      (value, index) =>
        `${(index / (values.length - 1)) * 64},${22 - ((value - min) / span) * 18}`,
    )
    .join(" ");
  return (
    <svg className="mini-sparkline" viewBox="0 0 66 26" aria-hidden="true">
      <polyline
        points={points}
        fill="none"
        stroke={color}
        strokeWidth="1.7"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function Architecture({ run }: { run: ExperimentRun }) {
  const names: Record<string, string> = {
    token_embedding: "Token Embedding",
    position_embedding: "Position Embedding",
    blocks: "Transformer Blocks",
    final_norm: "Final LayerNorm",
  };
  const groups = Object.entries(run.parameterGroups).sort(
    (a, b) => b[1] - a[1],
  );
  return (
    <div className="panel architecture-panel">
      <div className="panel-heading">
        <div>
          <div className="eyebrow">ARCHITECTURE</div>
          <h2>参数去了哪里？</h2>
        </div>
        <span className="square-icon">
          <Layers3 size={18} />
        </span>
      </div>
      <div className="architecture-flow">
        <span>Token + Position Embedding</span>
        <ArrowRight size={14} />
        <strong>
          Transformer Block <b>× {run.model.n_layers}</b>
        </strong>
        <ArrowRight size={14} />
        <span>Norm → LM Head</span>
      </div>
      <div className="parameter-total">
        <strong>{count(run.parameters)}</strong>
        <span>个可训练参数</span>
      </div>
      <div className="parameter-groups">
        {groups.map(([name, value], index) => (
          <div className={`parameter-group group-${index}`} key={name}>
            <div>
              <span>
                <span className="group-dot" />
                {names[name] ?? name}
              </span>
              <strong>
                {count(value)}{" "}
                <small>{((value / run.parameters) * 100).toFixed(1)}%</small>
              </strong>
            </div>
            <div className="parameter-bar">
              <span
                style={{
                  width: `${Math.max(0.4, (value / run.parameters) * 100)}%`,
                }}
              />
            </div>
          </div>
        ))}
      </div>
      <details className="optimization-details">
        <summary>
          训练配置 <ChevronRight size={13} />
        </summary>
        <dl>
          <div>
            <dt>初始 / 最低学习率</dt>
            <dd>
              {run.trainingConfig.learning_rate.toExponential(1)} /{" "}
              {run.trainingConfig.min_learning_rate.toExponential(1)}
            </dd>
          </div>
          <div>
            <dt>预热步数</dt>
            <dd>{run.trainingConfig.warmup_steps}</dd>
          </div>
          <div>
            <dt>梯度裁剪</dt>
            <dd>{run.trainingConfig.gradient_clip ?? "关闭"}</dd>
          </div>
          <div>
            <dt>权重衰减</dt>
            <dd>{run.trainingConfig.weight_decay}</dd>
          </div>
          <div>
            <dt>注意力头 / 隐藏维度</dt>
            <dd>
              {run.model.n_heads} / {run.model.d_model}
            </dd>
          </div>
          <div>
            <dt>前馈网络维度</dt>
            <dd>{run.model.d_ff}</dd>
          </div>
        </dl>
      </details>
      <div className="architecture-note">
        <Terminal size={14} />
        输入 Embedding 与输出 LM Head 共享权重
      </div>
    </div>
  );
}

export default App;
