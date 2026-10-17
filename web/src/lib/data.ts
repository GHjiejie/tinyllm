import type {
  ExperimentData,
  ExperimentRun,
  GenerationSample,
  TrainingPoint,
  ValidationPoint,
} from "./types";

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function numbers(value: Record<string, unknown>, keys: string[]) {
  return keys.every((key) => finite(value[key]));
}

function trainingPoint(value: unknown): value is TrainingPoint {
  return (
    record(value) &&
    numbers(value, [
      "step",
      "loss",
      "perplexity",
      "learningRate",
      "gradientNorm",
      "tokensPerSecond",
      "tokensSeen",
    ]) &&
    (value.memoryBytes === null || finite(value.memoryBytes))
  );
}

function validationPoint(value: unknown): value is ValidationPoint {
  return (
    record(value) &&
    numbers(value, ["step", "loss", "perplexity"]) &&
    typeof value.isBest === "boolean"
  );
}

function generationSample(value: unknown): value is GenerationSample {
  return (
    record(value) &&
    (value.checkpoint === "best" || value.checkpoint === "latest") &&
    numbers(value, [
      "step",
      "newTokenCount",
      "cacheBytes",
      "matchedTrainingCharacters",
    ]) &&
    ["prompt", "text", "newText"].every(
      (key) => typeof value[key] === "string",
    ) &&
    typeof value.usedKvCache === "boolean"
  );
}

function run(value: unknown): value is ExperimentRun {
  if (
    !record(value) ||
    !numbers(value, [
      "parameters",
      "durationSeconds",
      "bestStep",
      "bestValidationLoss",
      "finalValidationLoss",
    ])
  )
    return false;
  if (
    ![
      "id",
      "name",
      "shortName",
      "device",
      "dtype",
      "dataFingerprint",
      "tokenizerFingerprint",
    ].every((key) => typeof value[key] === "string")
  )
    return false;
  if (
    !record(value.model) ||
    !numbers(value.model, [
      "n_layers",
      "d_model",
      "n_heads",
      "d_ff",
      "context_length",
      "vocab_size",
    ])
  )
    return false;
  if (
    !record(value.parameterGroups) ||
    !Object.values(value.parameterGroups).every(finite)
  )
    return false;
  if (
    !record(value.trainingConfig) ||
    !numbers(value.trainingConfig, [
      "batch_size",
      "max_steps",
      "learning_rate",
      "min_learning_rate",
      "warmup_steps",
      "weight_decay",
      "seed",
    ])
  )
    return false;
  if (
    value.trainingConfig.gradient_clip !== null &&
    !finite(value.trainingConfig.gradient_clip)
  )
    return false;
  if (
    !Array.isArray(value.training) ||
    !value.training.every(trainingPoint) ||
    value.training.length === 0
  )
    return false;
  if (
    !Array.isArray(value.validation) ||
    !value.validation.every(validationPoint) ||
    value.validation.length === 0
  )
    return false;
  if (!Array.isArray(value.samples) || !value.samples.every(generationSample))
    return false;
  if (
    value.beforeTraining !== undefined &&
    (!record(value.beforeTraining) ||
      typeof value.beforeTraining.prompt !== "string" ||
      typeof value.beforeTraining.text !== "string" ||
      !finite(value.beforeTraining.validationLoss))
  )
    return false;
  return true;
}

export function parseExperimentData(value: unknown): ExperimentData {
  if (
    !record(value) ||
    value.schemaVersion !== 1 ||
    value.source !== "recorded"
  )
    throw new Error("不支持的数据格式，请导入 TinyLLM 导出的 v1 训练记录。");
  const corpus = value.corpus;
  if (
    !record(corpus) ||
    !["text", "trainText", "validationText"].every(
      (key) => typeof corpus[key] === "string",
    ) ||
    !numbers(corpus, [
      "trainTokens",
      "validationTokens",
      "vocabSize",
      "validationTargets",
    ])
  )
    throw new Error("语料信息不完整，请重新导出训练数据。");
  if (
    [
      corpus.trainTokens,
      corpus.validationTokens,
      corpus.vocabSize,
      corpus.validationTargets,
    ].some((item) => !finite(item) || !Number.isInteger(item) || item <= 0) ||
    corpus.text !== String(corpus.trainText) + String(corpus.validationText)
  ) {
    throw new Error("语料计数或训练 / 验证切分不一致。");
  }
  if (
    !Array.isArray(value.runs) ||
    value.runs.length === 0 ||
    !value.runs.every(run)
  )
    throw new Error("训练记录缺失或存在无效指标，请检查导出文件。");
  const ids = new Set(value.runs.map((item) => item.id));
  if (ids.size !== value.runs.length)
    throw new Error("实验 ID 重复，无法正确比较。");
  for (const item of value.runs) {
    if (
      [
        item.parameters,
        item.trainingConfig.batch_size,
        item.trainingConfig.max_steps,
        ...Object.values(item.model),
      ].some((amount) => !Number.isInteger(amount) || amount <= 0) ||
      item.durationSeconds < 0 ||
      item.bestStep < 1 ||
      item.bestStep > item.trainingConfig.max_steps ||
      Object.values(item.parameterGroups).some((amount) => amount < 0) ||
      Object.values(item.parameterGroups).reduce(
        (total, amount) => total + amount,
        0,
      ) !== item.parameters
    ) {
      throw new Error("模型规模、参数分布或训练配置不合法。");
    }
    if (
      item.samples.some(
        (sample) =>
          sample.matchedTrainingCharacters < 0 ||
          sample.matchedTrainingCharacters >
            Array.from(sample.newText).length ||
          sample.newTokenCount < 0 ||
          sample.cacheBytes < 0,
      )
    ) {
      throw new Error("生成样例的字符计数或缓存大小不合法。");
    }
    for (const points of [item.training, item.validation]) {
      if (
        points.some(
          (point, index) =>
            !Number.isInteger(point.step) ||
            point.step < 1 ||
            point.loss < 0 ||
            point.perplexity < 1 ||
            point.step > item.trainingConfig.max_steps ||
            (index > 0 && point.step <= points[index - 1].step),
        )
      ) {
        throw new Error("训练步数必须递增，且位于实验范围内。");
      }
    }
  }
  return {
    schemaVersion: 1,
    source: "recorded",
    corpus: {
      text: String(corpus.text),
      trainText: String(corpus.trainText),
      validationText: String(corpus.validationText),
      trainTokens: Number(corpus.trainTokens),
      validationTokens: Number(corpus.validationTokens),
      vocabSize: Number(corpus.vocabSize),
      validationTargets: Number(corpus.validationTargets),
    },
    runs: value.runs,
  };
}

export function latestRecordedPoint<T extends { step: number }>(
  points: readonly T[],
  step: number,
): T | undefined {
  for (let index = points.length - 1; index >= 0; index -= 1) {
    if (points[index].step <= step) return points[index];
  }
  return undefined;
}

export const count = (value: number) =>
  new Intl.NumberFormat("en-US").format(value);
export const compact = (value: number) =>
  value >= 1e6
    ? `${(value / 1e6).toFixed(2)}M`
    : `${(value / 1e3).toFixed(1)}K`;
