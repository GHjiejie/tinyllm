import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  Activity,
  ChevronDown,
  Cpu,
  Play,
  RefreshCw,
  Sparkles,
  Square,
  Wifi,
  WifiOff,
} from "lucide-react";
import TrainingChart from "./TrainingChart";
import type { ChartRun, Metric } from "./TrainingChart";
import useLiveTraining from "../hooks/useLiveTraining";
import { isActiveRun } from "../lib/live-api";
import type { GenerateRequest, RunStatus, TrainRequest } from "../lib/live-api";
import "./LiveTrainingPanel.css";

type NumericKey = {
  [Key in keyof TrainRequest]-?: TrainRequest[Key] extends number ? Key : never;
}[keyof TrainRequest];
type TrainForm = Omit<TrainRequest, NumericKey> & Record<NumericKey, string>;

const numericKeys: NumericKey[] = [
  "nLayers",
  "dModel",
  "nHeads",
  "dFf",
  "contextLength",
  "batchSize",
  "maxSteps",
  "learningRate",
  "minLearningRate",
  "dropout",
  "weightDecay",
  "gradientClip",
  "warmupSteps",
  "evalInterval",
  "seed",
  "previewTokens",
];

const statusLabels: Record<RunStatus, string> = {
  preparing: "准备数据与模型",
  running: "正在训练",
  stopping: "正在停止",
  completed: "训练完成",
  stopped: "已停止",
  failed: "训练失败",
};

const metrics: { key: Metric; label: string }[] = [
  { key: "loss", label: "Loss" },
  { key: "perplexity", label: "困惑度" },
  { key: "throughput", label: "训练速度" },
  { key: "learningRate", label: "学习率" },
  { key: "gradientNorm", label: "梯度范数" },
  { key: "memory", label: "内存" },
];

function defaultForm(corpusText: string): TrainForm {
  return {
    name: "网页训练",
    corpusText,
    nLayers: "2",
    dModel: "64",
    nHeads: "4",
    dFf: "256",
    contextLength: "64",
    batchSize: "8",
    maxSteps: "500",
    learningRate: "0.001",
    minLearningRate: "0.0001",
    dropout: "0",
    weightDecay: "0.1",
    gradientClip: "1",
    warmupSteps: "20",
    evalInterval: "50",
    seed: "1337",
    device: "auto",
    previewPrompt: "研究员",
    previewTokens: "24",
  };
}

export function trainingFormFromRequest(request: TrainRequest): TrainForm {
  return {
    ...request,
    nLayers: String(request.nLayers), dModel: String(request.dModel),
    nHeads: String(request.nHeads), dFf: String(request.dFf),
    contextLength: String(request.contextLength), batchSize: String(request.batchSize),
    maxSteps: String(request.maxSteps), learningRate: String(request.learningRate),
    minLearningRate: String(request.minLearningRate), dropout: String(request.dropout),
    weightDecay: String(request.weightDecay), gradientClip: String(request.gradientClip),
    warmupSteps: String(request.warmupSteps), evalInterval: String(request.evalInterval),
    seed: String(request.seed), previewTokens: String(request.previewTokens),
  };
}

export function requestFromForm(form: TrainForm): TrainRequest {
  const numbers = Object.fromEntries(
    numericKeys.map((key) => [key, Number(form[key])] as const),
  );
  if (
    numericKeys.some(
      (key) => form[key].trim() === "" || !Number.isFinite(numbers[key]),
    )
  ) {
    throw new Error("请为所有数值参数填写有效数字。");
  }
  if (!form.name.trim()) throw new Error("请填写实验名称。");
  if (!form.corpusText.trim()) throw new Error("训练语料不能为空。");
  if (Array.from(form.corpusText).length > 2_000_000)
    throw new Error("训练语料不能超过 2,000,000 个 Unicode 字符。");
  if (form.tokenizerCorpusText !== undefined && (
    Array.from(form.tokenizerCorpusText).length < 2 || Array.from(form.tokenizerCorpusText).length > 2_000_000
  )) throw new Error("共享词表参考文本须为 2 到 2,000,000 个 Unicode 字符。");
  if (form.corpusSource !== undefined && Array.from(form.corpusSource).length > 2000)
    throw new Error("语料来源说明不能超过 2,000 个字符。");
  const positiveIntegers: NumericKey[] = [
    "nLayers",
    "dModel",
    "nHeads",
    "dFf",
    "contextLength",
    "batchSize",
    "maxSteps",
    "evalInterval",
    "previewTokens",
  ];
  if (
    positiveIntegers.some(
      (key) => !Number.isInteger(numbers[key]) || numbers[key] < 1,
    )
  ) {
    throw new Error("层数、维度、头数、上下文、批大小与步数必须为正整数。");
  }
  if (numbers.dModel % numbers.nHeads !== 0)
    throw new Error("模型维度必须能被注意力头数整除。");
  if (
    !Number.isInteger(numbers.warmupSteps) ||
    numbers.warmupSteps < 0 ||
    numbers.warmupSteps >= numbers.maxSteps
  ) {
    throw new Error("预热步数必须为非负整数，并且小于总训练步数。");
  }
  if (numbers.evalInterval > numbers.maxSteps)
    throw new Error("验证间隔不能超过总训练步数。");
  if (
    numbers.learningRate <= 0 ||
    numbers.minLearningRate < 0 ||
    numbers.minLearningRate > numbers.learningRate
  ) {
    throw new Error("学习率须大于 0，最小学习率须介于 0 与初始学习率之间。");
  }
  if (
    numbers.dropout < 0 ||
    numbers.dropout >= 1 ||
    numbers.weightDecay < 0 ||
    numbers.gradientClip <= 0
  ) {
    throw new Error(
      "Dropout 须在 0 到 1 之间，权重衰减不能为负，梯度裁剪须大于 0。",
    );
  }
  if (!Number.isInteger(numbers.seed) || numbers.seed < 0)
    throw new Error("随机种子须为非负整数。");
  return {
    name: form.name.trim(),
    corpusText: form.corpusText,
    device: form.device,
    previewPrompt: form.previewPrompt,
    nLayers: numbers.nLayers,
    dModel: numbers.dModel,
    nHeads: numbers.nHeads,
    dFf: numbers.dFf,
    contextLength: numbers.contextLength,
    batchSize: numbers.batchSize,
    maxSteps: numbers.maxSteps,
    learningRate: numbers.learningRate,
    minLearningRate: numbers.minLearningRate,
    dropout: numbers.dropout,
    weightDecay: numbers.weightDecay,
    gradientClip: numbers.gradientClip,
    warmupSteps: numbers.warmupSteps,
    evalInterval: numbers.evalInterval,
    seed: numbers.seed,
    previewTokens: numbers.previewTokens,
    ...(form.tokenizerCorpusText !== undefined ? { tokenizerCorpusText: form.tokenizerCorpusText } : {}),
    ...(form.corpusSource !== undefined ? { corpusSource: form.corpusSource } : {}),
  };
}

function displayNumber(value: number | null | undefined, digits = 3): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toLocaleString("zh-CN", { maximumFractionDigits: digits })
    : "—";
}

function NumericField({
  label,
  value,
  onChange,
  min = 1,
  max,
  step = 1,
  disabled = false,
  hint,
  required = true,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  min?: number;
  max?: number;
  step?: number | "any";
  disabled?: boolean;
  hint?: string;
  required?: boolean;
}) {
  const id = useId();
  return (
    <label className="live-training__field" htmlFor={id}>
      <span>{label}</span>
      <input
        id={id}
        type="number"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        min={min}
        max={max}
        step={step}
        required={required}
        disabled={disabled}
        aria-describedby={hint ? `${id}-hint` : undefined}
      />
      {hint && <small id={`${id}-hint`}>{hint}</small>}
    </label>
  );
}

export default function LiveTrainingPanel({
  corpusText,
}: {
  corpusText: string;
}) {
  const live = useLiveTraining();
  const instanceId = useId();
  const [form, setForm] = useState(() => defaultForm(corpusText));
  const [formError, setFormError] = useState<string | null>(null);
  const [loadedConfigName, setLoadedConfigName] = useState<string | null>(null);
  const corpusEdited = useRef(false);
  const corpusCharacterCount = useMemo(() => Array.from(form.corpusText).length, [form.corpusText]);
  const referenceCharacterCount = useMemo(() => Array.from(form.tokenizerCorpusText ?? "").length, [form.tokenizerCorpusText]);
  const [metric, setMetric] = useState<Metric>("loss");
  const [prompt, setPrompt] = useState("研究员");
  const [generationTokens, setGenerationTokens] = useState("80");
  const [temperature, setTemperature] = useState("0.8");
  const [topK, setTopK] = useState("20");
  const [topP, setTopP] = useState("0.95");
  const [generationSeed, setGenerationSeed] = useState("1337");
  const [checkpoint, setCheckpoint] = useState<"latest" | "best">("latest");
  const [generationFormError, setGenerationFormError] = useState<string | null>(
    null,
  );

  useEffect(() => {
    if (!corpusEdited.current)
      setForm((current) => ({ ...current, corpusText }));
  }, [corpusText]);

  const updateNumber = (key: NumericKey, value: string) => {
    setForm((current) => {
      if (key !== "maxSteps") return { ...current, [key]: value };
      const steps = Number(value);
      return {
        ...current,
        maxSteps: value,
        ...(Number.isInteger(steps) && steps > 0
          ? {
              warmupSteps: String(
                Math.min(Number(current.warmupSteps), steps - 1),
              ),
              evalInterval: String(
                Math.min(Number(current.evalInterval), steps),
              ),
            }
          : {}),
      };
    });
  };

  const applyPreset = (size: "small" | "medium") => {
    setForm((current) => ({
      ...current,
      nLayers: size === "small" ? "2" : "4",
      dModel: size === "small" ? "64" : "256",
      nHeads: "4",
      dFf: size === "small" ? "256" : "1024",
      tokenizerCorpusText: undefined,
    }));
    setFormError(null);
  };

  const submitTraining = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setFormError(null);
    try {
      void live.start(requestFromForm(form));
    } catch (error) {
      setFormError(error instanceof Error ? error.message : "请检查训练参数。");
    }
  };

  const submitGeneration = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setGenerationFormError(null);
    const request: GenerateRequest = {
      prompt,
      maxNewTokens: Number(generationTokens),
      temperature: Number(temperature),
      topK: topK.trim() === "" ? null : Number(topK),
      topP: Number(topP),
      seed: Number(generationSeed),
      checkpoint,
    };
    if (!prompt.trim()) return setGenerationFormError("请输入一段提示词。");
    if (
      !Number.isInteger(request.maxNewTokens) ||
      request.maxNewTokens < 1 ||
      !Number.isFinite(request.temperature) ||
      request.temperature <= 0 ||
      !(request.topP > 0 && request.topP <= 1) ||
      (request.topK !== null &&
        (!Number.isInteger(request.topK) || request.topK < 1)) ||
      !Number.isInteger(request.seed) ||
      request.seed < 0
    ) {
      return setGenerationFormError(
        "请检查生成长度、温度、采样参数与随机种子。",
      );
    }
    void live.generate(request);
  };

  const run = live.selectedRun;
  const lastTrain = live.training.at(-1);
  const lastValidation = live.validation.at(-1);
  const bestValidation =
    live.validation.length > 0
      ? Math.min(...live.validation.map((point) => point.loss))
      : null;
  const chartRun: ChartRun | null = run
    ? {
        id: run.id,
        name: run.name,
        training: live.training,
        validation: live.validation,
      }
    : null;
  const selectedIsActive = run !== null && isActiveRun(run);
  const startBlocked =
    live.connection !== "online" || live.starting || live.activeRun !== null;
  const formDisabled = live.starting;
  const currentError = formError ?? live.actionError;
  const progress = run ? Math.min(run.step, run.maxSteps) : 0;
  const currentRunError = run?.error ?? live.workerError;
  const generationBlocked =
    !run?.hasCheckpoint ||
    live.generating ||
    live.detailLoading ||
    live.connection !== "online";
  const connectionLabel =
    live.connection === "online"
      ? "本地服务已连接"
      : live.connection === "loading"
        ? "正在连接本地服务"
        : "本地服务未连接";

  return (
    <section
      className="live-training"
      id="live-training"
      aria-labelledby={`${instanceId}-title`}
    >
      <header className="live-training__heading">
        <div>
          <p className="live-training__eyebrow">
            <span /> LIVE TRAINING
          </p>
          <h2 id={`${instanceId}-title`}>从参数到模型，亲手训练一次。</h2>
          <p>在本机启动真实的 TinyGPT 训练，实时观察损失与模型的文字变化。</p>
        </div>
        <div
          className={`live-training__connection live-training__connection--${live.connection}`}
          role="status"
        >
          {live.connection === "online" ? (
            <Wifi size={13} />
          ) : (
            <WifiOff size={13} />
          )}
          {connectionLabel}
        </div>
      </header>

      {live.connection !== "online" && (
        <div
          className="live-training__service"
          role={live.connection === "offline" ? "alert" : "status"}
        >
          <div>
            <strong>
              {live.connection === "loading"
                ? "正在检查训练服务…"
                : "先启动本地训练服务"}
            </strong>
            <p>
              {live.connectionError ?? "连接成功后，就可以在浏览器里开始训练。"}
            </p>
            {live.connection === "offline" && (
              <code>.venv/bin/python -m tinyllm.dashboard --port 5181</code>
            )}
          </div>
          <button
            type="button"
            className="live-training__button live-training__button--secondary"
            onClick={() => void live.refresh()}
            disabled={live.connection === "loading"}
          >
            <RefreshCw size={13} /> 重新连接
          </button>
        </div>
      )}

      <div className="live-training__workspace">
        <form className="live-training__setup" onSubmit={submitTraining}>
          <div className="live-training__section-heading">
            <div>
              <span className="live-training__step-number">01</span>
              <h3>配置实验</h3>
            </div>
            <span>TinyGPT · 字符分词</span>
          </div>
          <label
            className="live-training__field"
            htmlFor={`${instanceId}-name`}
          >
            <span>实验名称</span>
            <input
              id={`${instanceId}-name`}
              value={form.name}
              maxLength={100}
              required
              onChange={(event) =>
                setForm((current) => ({ ...current, name: event.target.value }))
              }
              disabled={formDisabled}
            />
          </label>
          {loadedConfigName && <p className="live-training__loaded-config" role="status">已载入「{loadedConfigName}」的完整配置，可直接调整并重跑。</p>}
          <div
            className="live-training__presets"
            role="group"
            aria-label="模型预设"
          >
            <button
              type="button"
              onClick={() => applyPreset("small")}
              disabled={formDisabled}
              aria-pressed={
                form.nLayers === "2" &&
                form.dModel === "64" &&
                form.dFf === "256" &&
                form.nHeads === "4"
              }
            >
              <span>轻量入门</span>
              <strong>约 13 万参数</strong>
              <small>2 层 × 64 维</small>
            </button>
            <button
              type="button"
              onClick={() => applyPreset("medium")}
              disabled={formDisabled}
              aria-pressed={
                form.nLayers === "4" &&
                form.dModel === "256" &&
                form.dFf === "1024" &&
                form.nHeads === "4"
              }
            >
              <span>扩大模型</span>
              <strong>约 328 万参数</strong>
              <small>4 层 × 256 维</small>
            </button>
          </div>
          <p className="live-training__field-note">
            预设参数量基于示例语料，实际值以训练任务为准。
          </p>
          <div className="live-training__fields">
            <NumericField
              label="Transformer 层数"
              value={form.nLayers}
              max={8}
              onChange={(value) => updateNumber("nLayers", value)}
              disabled={formDisabled}
            />
            <NumericField
              label="模型维度"
              value={form.dModel}
              min={32}
              max={512}
              onChange={(value) => updateNumber("dModel", value)}
              disabled={formDisabled}
            />
            <NumericField
              label="注意力头数"
              value={form.nHeads}
              max={16}
              onChange={(value) => updateNumber("nHeads", value)}
              disabled={formDisabled}
            />
            <NumericField
              label="前馈网络维度"
              value={form.dFf}
              min={32}
              max={2048}
              onChange={(value) => updateNumber("dFf", value)}
              disabled={formDisabled}
            />
            <NumericField
              label="训练步数"
              value={form.maxSteps}
              max={10000}
              onChange={(value) => updateNumber("maxSteps", value)}
              disabled={formDisabled}
            />
            <NumericField
              label="批大小"
              value={form.batchSize}
              max={32}
              onChange={(value) => updateNumber("batchSize", value)}
              disabled={formDisabled}
            />
            <NumericField
              label="初始学习率"
              value={form.learningRate}
              min={0.00000001}
              max={0.02}
              step="any"
              onChange={(value) => updateNumber("learningRate", value)}
              disabled={formDisabled}
            />
            <label
              className="live-training__field"
              htmlFor={`${instanceId}-device`}
            >
              <span>训练设备</span>
              <select
                id={`${instanceId}-device`}
                value={form.device}
                disabled={formDisabled}
                onChange={(event) =>
                  setForm((current) => ({
                    ...current,
                    device: event.target.value,
                  }))
                }
              >
                <option value="auto">自动选择</option>
                {(live.health?.devices ?? ["cpu"]).map((device) => (
                  <option value={device} key={device}>
                    {device.toUpperCase()}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <details className="live-training__details">
            <summary>
              高级训练参数 <ChevronDown size={13} />
            </summary>
            <div className="live-training__fields">
              <NumericField
                label="上下文长度"
                value={form.contextLength}
                min={8}
                max={128}
                onChange={(value) => updateNumber("contextLength", value)}
                disabled={formDisabled}
              />
              <NumericField
                label="最小学习率"
                value={form.minLearningRate}
                min={0}
                step="any"
                onChange={(value) => updateNumber("minLearningRate", value)}
                disabled={formDisabled}
              />
              <NumericField
                label="预热步数"
                value={form.warmupSteps}
                min={0}
                max={Math.max(0, Number(form.maxSteps) - 1)}
                onChange={(value) => updateNumber("warmupSteps", value)}
                disabled={formDisabled}
              />
              <NumericField
                label="验证间隔 / 步"
                value={form.evalInterval}
                max={Number(form.maxSteps) || undefined}
                onChange={(value) => updateNumber("evalInterval", value)}
                disabled={formDisabled}
              />
              <NumericField
                label="Dropout"
                value={form.dropout}
                min={0}
                max={0.999}
                step="any"
                onChange={(value) => updateNumber("dropout", value)}
                disabled={formDisabled}
              />
              <NumericField
                label="权重衰减"
                value={form.weightDecay}
                min={0}
                max={10}
                step="any"
                onChange={(value) => updateNumber("weightDecay", value)}
                disabled={formDisabled}
              />
              <NumericField
                label="梯度裁剪"
                value={form.gradientClip}
                min={0.000001}
                max={10}
                step="any"
                onChange={(value) => updateNumber("gradientClip", value)}
                disabled={formDisabled}
              />
              <NumericField
                label="训练随机种子"
                value={form.seed}
                min={0}
                max={4294967295}
                onChange={(value) => updateNumber("seed", value)}
                disabled={formDisabled}
              />
              <label
                className="live-training__field"
                htmlFor={`${instanceId}-preview-prompt`}
              >
                <span>自动预览提示词</span>
                <input
                  id={`${instanceId}-preview-prompt`}
                  value={form.previewPrompt}
                  disabled={formDisabled}
                  onChange={(event) =>
                    setForm((current) => ({
                      ...current,
                      previewPrompt: event.target.value,
                    }))
                  }
                />
              </label>
              <NumericField
                label="自动预览长度 / tokens"
                value={form.previewTokens}
                onChange={(value) => updateNumber("previewTokens", value)}
                disabled={formDisabled}
              />
            </div>
          </details>

          <details className="live-training__details">
            <summary>
              查看 / 替换训练语料{" "}
              <span>
                {corpusCharacterCount.toLocaleString("zh-CN")}{" "}
                字符
              </span>
              <ChevronDown size={13} />
            </summary>
            <label
              className="live-training__field live-training__corpus"
              htmlFor={`${instanceId}-corpus`}
            >
              <span>UTF-8 文本 · 前 90% 训练，后 10% 验证 · 最多 200 万字符</span>
              <textarea
                id={`${instanceId}-corpus`}
                rows={7}
                maxLength={4_000_000}
                value={form.corpusText}
                required
                disabled={formDisabled}
                onChange={(event) => {
                  if (Array.from(event.target.value).length > 2_000_000) {
                    setFormError("训练语料不能超过 2,000,000 个 Unicode 字符。");
                    return;
                  }
                  corpusEdited.current = true;
                  setForm((current) => ({
                    ...current,
                    corpusText: event.target.value,
                    tokenizerCorpusText: undefined,
                    corpusSource: undefined,
                  }));
                }}
              />
            </label>
            <p className="live-training__field-note">编辑语料会清除原来源与共享词表设置，改用当前训练文本拟合词表。</p>
          </details>
          {(form.corpusSource || form.tokenizerCorpusText) && <div className="live-training__corpus-reference">
            {form.corpusSource && <p>语料来源：{form.corpusSource}</p>}
            {form.tokenizerCorpusText && <div><span>共享词表参考文本 · {referenceCharacterCount.toLocaleString("zh-CN")} 字符</span>
              <button type="button" disabled={formDisabled} onClick={() => setForm((current) => ({ ...current, tokenizerCorpusText: undefined }))}>清除共享词表</button>
            </div>}
          </div>}

          {currentError && (
            <p className="live-training__error" role="alert">
              {currentError}
            </p>
          )}
          <div className="live-training__submit">
            <button
              type="submit"
              className="live-training__button live-training__button--primary"
              disabled={startBlocked}
            >
              <Play size={14} fill="currentColor" />
              {live.starting ? "正在启动…" : "开始真实训练"}
            </button>
            <span>
              {live.activeRun
                ? "一次运行一个训练任务"
                : "参数与检查点保存在本机"}
            </span>
          </div>
          {live.activeRun && live.activeRun.id !== live.selectedRunId && (
            <button
              type="button"
              className="live-training__text-button"
              onClick={() => live.selectRun(live.activeRun?.id ?? "")}
            >
              查看运行中的「{live.activeRun.name}」
            </button>
          )}
        </form>

        <div className="live-training__monitor">
          <div className="live-training__section-heading">
            <div>
              <span className="live-training__step-number">02</span>
              <h3>观察训练</h3>
            </div>
            <span>
              <Activity size={12} /> 实时事件
            </span>
          </div>
          <div className="live-training__run-picker">
            <label htmlFor={`${instanceId}-run`}>训练任务</label>
            <select
              id={`${instanceId}-run`}
              value={live.selectedRunId}
              disabled={live.runs.length === 0}
              onChange={(event) => live.selectRun(event.target.value)}
            >
              {live.runs.length === 0 && <option value="">尚未开始训练</option>}
              {live.runs.map((item) => (
                <option value={item.id} key={item.id}>
                  {item.name} · {statusLabels[item.status]}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="live-training__refresh"
              aria-label="刷新本地任务列表"
              title="刷新任务列表"
              onClick={() => void live.refresh()}
              disabled={live.connection === "loading"}
            >
              <RefreshCw size={14} />
            </button>
          </div>

          {run && <button type="button" className="live-training__load-config" disabled={formDisabled}
            onClick={() => {
              corpusEdited.current = true;
              setForm(trainingFormFromRequest(run.config));
              setLoadedConfigName(run.name);
              setFormError(null);
            }}>载入此任务配置 <span>语料与全部训练参数</span></button>}

          {run ? (
            <>
              <div className="live-training__run-status">
                <span
                  className={`live-training__status live-training__status--${run.status}`}
                >
                  <span />
                  {statusLabels[run.status]}
                </span>
                <span className="live-training__device">
                  <Cpu size={12} />
                  {run.device?.toUpperCase() ?? "待分配设备"}
                  {run.parameters !== null && (
                    <> · {displayNumber(run.parameters, 0)} 参数</>
                  )}
                </span>
                {selectedIsActive && (
                  <button
                    type="button"
                    className="live-training__stop"
                    disabled={live.stopping || run.status === "stopping"}
                    onClick={() => void live.stop()}
                  >
                    <Square size={10} fill="currentColor" />
                    {live.stopping || run.status === "stopping"
                      ? "等待安全停止…"
                      : "停止训练"}
                  </button>
                )}
              </div>
              <div className="live-training__progress-label">
                <span>训练步数</span>
                <strong>
                  {run.step.toLocaleString("zh-CN")}{" "}
                  <span>/ {run.maxSteps.toLocaleString("zh-CN")}</span>
                </strong>
              </div>
              <progress
                className="live-training__progress"
                max={run.maxSteps || 1}
                value={progress}
                aria-label="实际训练进度"
              />
              <div className="live-training__kpis">
                <div>
                  <span>训练 Loss</span>
                  <strong>{displayNumber(lastTrain?.loss)}</strong>
                </div>
                <div>
                  <span>最佳验证 Loss</span>
                  <strong>{displayNumber(bestValidation)}</strong>
                </div>
                <div>
                  <span>
                    训练速度 <small>tokens/s</small>
                  </span>
                  <strong>
                    {displayNumber(lastTrain?.tokensPerSecond, 0)}
                  </strong>
                </div>
              </div>
              <div
                className="live-training__metric-tabs"
                role="group"
                aria-label="实时图表指标"
              >
                {metrics.map((item) => (
                  <button
                    key={item.key}
                    type="button"
                    aria-pressed={metric === item.key}
                    onClick={() => setMetric(item.key)}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
              {live.training.length > 0 || live.validation.length > 0 ? (
                <div className="live-training__chart">
                  <TrainingChart
                    runs={chartRun ? [chartRun] : []}
                    selectedRunId={run.id}
                    metric={metric}
                    step={run.step}
                    maxSteps={run.maxSteps}
                    compare={false}
                  />
                </div>
              ) : (
                <div className="live-training__chart-empty" role="status">
                  <Activity size={26} />
                  <strong>
                    {live.detailLoading
                      ? "正在读取训练记录"
                      : run.status === "preparing"
                        ? "正在准备分词器与训练数据"
                        : "等待第一条训练指标"}
                  </strong>
                  <span>收到真实训练事件后，曲线会从这里开始。</span>
                </div>
              )}
              <div className="live-training__stream-footer" role="status">
                <span
                  className={
                    live.streamState === "reconnecting"
                      ? "live-training__stream-warning"
                      : ""
                  }
                >
                  <span className="live-training__stream-dot" />
                  {live.detailLoading
                    ? "读取记录中"
                    : live.streamState === "reconnecting"
                      ? "连接中断，正在重连 · 已保留收到的指标"
                      : live.streamState === "connecting"
                        ? "正在连接实时事件"
                        : live.streamState === "connected"
                          ? "实时事件已连接"
                          : "本地训练记录"}
                </span>
                {lastValidation && (
                  <span>最近验证 · 第 {lastValidation.step} 步</span>
                )}
                {(live.streamState === "reconnecting" || live.detailError) && (
                  <button type="button" onClick={live.reconnect}>
                    重新订阅
                  </button>
                )}
              </div>
              {(currentRunError || live.detailError) && (
                <p className="live-training__error" role="alert">
                  {currentRunError ?? live.detailError}
                </p>
              )}
            </>
          ) : (
            <div className="live-training__monitor-empty">
              <span>
                <Activity size={30} />
              </span>
              <h4>你的第一条训练曲线</h4>
              <p>
                选择模型规模，点击开始训练。
                <br />
                每一条指标都来自本机运行中的 PyTorch 模型。
              </p>
              <div>
                <span>01 配置参数</span>
                <span>02 实时观察</span>
                <span>03 试着生成</span>
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="live-training__generation-grid">
        <section
          className="live-training__preview"
          aria-labelledby={`${instanceId}-preview-title`}
        >
          <div className="live-training__section-heading">
            <div>
              <Sparkles size={15} />
              <h3 id={`${instanceId}-preview-title`}>自动预览</h3>
            </div>
            {live.sample && <span>第 {live.sample.step} 步</span>}
          </div>
          <p className="live-training__subtext">
            每个验证节点生成一次完整样例，观察训练中的文字变化。
          </p>
          {live.sample ? (
            <div
              className="live-training__preview-record"
              key={`${run?.id}-${live.sample.step}`}
            >
              <p className="live-training__prompt-chip">
                <span>提示词</span>
                {live.sample.prompt}
              </p>
              <p
                className="live-training__generated-text"
                tabIndex={0}
                aria-label="最近一次验证节点的真实续写全文"
              >
                {live.sample.newText || "（模型没有新增文本）"}
              </p>
              <div className="live-training__output-meta">
                <span>
                  {live.sample.newTokenCount === null
                    ? "已保存完整样例"
                    : `${live.sample.newTokenCount} tokens`}
                </span>
                <span>
                  KV Cache {live.sample.usedKvCache ? "已启用" : "未启用"}
                </span>
              </div>
            </div>
          ) : (
            <div className="live-training__output-empty">
              <Sparkles size={21} />
              <p>
                {run
                  ? `等待验证节点的生成样例 · 每 ${run.config.evalInterval} 步验证`
                  : "开始训练后，这里会显示模型的首次续写。"}
              </p>
            </div>
          )}
        </section>

        <section
          className="live-training__generate"
          id="live-generation"
          aria-labelledby={`${instanceId}-generate-title`}
        >
          <div className="live-training__section-heading">
            <div>
              <span className="live-training__step-number">03</span>
              <h3 id={`${instanceId}-generate-title`}>试着生成一段文本</h3>
            </div>
            <span>保存的检查点 · CPU</span>
          </div>
          <form onSubmit={submitGeneration}>
            <label
              className="live-training__field"
              htmlFor={`${instanceId}-prompt`}
            >
              <span>输入任意提示词</span>
              <textarea
                id={`${instanceId}-prompt`}
                rows={2}
                value={prompt}
                required
                onChange={(event) => setPrompt(event.target.value)}
              />
            </label>
            <div className="live-training__generation-controls">
              <NumericField
                label="生成长度 / tokens"
                value={generationTokens}
                min={1}
                max={80}
                onChange={setGenerationTokens}
              />
              <label
                className="live-training__field"
                htmlFor={`${instanceId}-checkpoint`}
              >
                <span>读取检查点</span>
                <select
                  id={`${instanceId}-checkpoint`}
                  value={checkpoint}
                  onChange={(event) =>
                    setCheckpoint(
                      event.target.value === "best" ? "best" : "latest",
                    )
                  }
                >
                  <option value="latest">最近保存 · latest</option>
                  <option value="best">最佳验证 · best</option>
                </select>
              </label>
              <button
                type="submit"
                className="live-training__button live-training__button--primary"
                disabled={generationBlocked}
              >
                <Sparkles size={13} />
                {live.generating ? "正在生成…" : "生成文本"}
              </button>
            </div>
            <details className="live-training__details live-training__details--generation">
              <summary>
                采样参数 <ChevronDown size={12} />
              </summary>
              <div className="live-training__fields">
                <NumericField
                  label="温度"
                  value={temperature}
                  min={0.01}
                  max={5}
                  step="any"
                  onChange={setTemperature}
                />
                <NumericField
                  label="Top-k · 留空为不限"
                  value={topK}
                  max={200000}
                  onChange={setTopK}
                  required={false}
                />
                <NumericField
                  label="Top-p"
                  value={topP}
                  min={0.001}
                  max={1}
                  step="any"
                  onChange={setTopP}
                />
                <NumericField
                  label="生成随机种子"
                  value={generationSeed}
                  min={0}
                  max={4294967295}
                  onChange={setGenerationSeed}
                />
              </div>
            </details>
          </form>
          <p className="live-training__subtext">
            独立 CPU 进程读取已保存检查点，生成结果会标明实际训练步数。
          </p>
          {(generationFormError ?? live.generationError) && (
            <p className="live-training__error" role="alert">
              {generationFormError ?? live.generationError}
            </p>
          )}
          {live.generating && (
            <p className="live-training__pending" role="status">
              正在生成完整文本，保留上一次结果…
            </p>
          )}
          {live.generation ? (
            <div className="live-training__manual-result">
              <div className="live-training__output-meta">
                <strong>
                  实际检查点 {live.generation.checkpoint} · 第{" "}
                  {live.generation.step} 步
                </strong>
                <span>
                  {live.generation.result.new_token_ids.length} tokens
                </span>
              </div>
              <p className="live-training__prompt-chip">
                <span>提示词</span>
                {live.generation.prompt}
              </p>
              <p
                className="live-training__generated-text"
                tabIndex={0}
                aria-label="手工生成的真实续写全文"
              >
                {live.generation.result.new_text || "（模型没有新增文本）"}
              </p>
            </div>
          ) : (
            <p className="live-training__generation-note">
              {run?.hasCheckpoint
                ? "检查点已就绪，可以输入提示词试一试。"
                : "首次检查点保存后，即可在这里手工生成。"}
            </p>
          )}
        </section>
      </div>
    </section>
  );
}
