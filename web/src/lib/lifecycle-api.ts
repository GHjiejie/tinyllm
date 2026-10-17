import { isRecord } from "./live-api";
import type {
  LifecycleChatResult,
  LifecycleData,
  LifecycleDataset,
  LifecycleEvaluation,
  LifecycleRun,
  LifecycleStage,
  LifecycleStatus,
} from "./lifecycle-types";

export class LifecycleApiError extends Error {
  constructor(
    message: string,
    readonly code: "network" | "http" | "invalid-data" | "offline" | "input",
    readonly status: number | null = null,
  ) {
    super(message);
    this.name = "LifecycleApiError";
  }
}

function invalid(path: string): never {
  throw new LifecycleApiError(
    `训练周期数据的 ${path} 无效，请检查导出文件或本地服务版本。`,
    "invalid-data",
  );
}

function record(value: unknown, path: string): Record<string, unknown> {
  return isRecord(value) ? value : invalid(path);
}

function string(value: unknown, path: string): string {
  return typeof value === "string" ? value : invalid(path);
}

function id(value: unknown, path: string): string {
  const result = string(value, path);
  return result.trim() ? result : invalid(path);
}

function boolean(value: unknown, path: string): boolean {
  return typeof value === "boolean" ? value : invalid(path);
}

function number(value: unknown, path: string): number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0
    ? value
    : invalid(path);
}

function integer(value: unknown, path: string): number {
  const result = number(value, path);
  return Number.isInteger(result) ? result : invalid(path);
}

function nullable<T>(
  value: unknown,
  path: string,
  parse: (value: unknown, path: string) => T,
): T | null {
  return value === null ? null : parse(value, path);
}

function array<T>(
  value: unknown,
  path: string,
  parse: (value: unknown, path: string) => T,
): T[] {
  if (!Array.isArray(value)) return invalid(path);
  return value.map((item: unknown, index) => parse(item, `${path}[${index}]`));
}

function enumeration<T extends string>(
  value: unknown,
  path: string,
  values: readonly T[],
): T {
  for (const option of values) if (value === option) return option;
  return invalid(path);
}

function unique<T>(
  items: T[],
  path: string,
  key: (item: T) => string | number,
): T[] {
  return new Set(items.map(key)).size === items.length ? items : invalid(path);
}

function status(value: unknown, path: string): LifecycleStatus {
  return enumeration(value, path, ["complete", "running", "missing", "failed"]);
}

function parseStage(value: unknown, path: string): LifecycleStage {
  const item = record(value, path);
  return {
    id: id(item.id, `${path}.id`),
    order: integer(item.order, `${path}.order`),
    title: string(item.title, `${path}.title`),
    description: string(item.description, `${path}.description`),
    status: status(item.status, `${path}.status`),
    facts: array(item.facts, `${path}.facts`, (value, path) => {
      const fact = record(value, path);
      return {
        label: string(fact.label, `${path}.label`),
        value: string(fact.value, `${path}.value`),
      };
    }),
    inputs: array(item.inputs, `${path}.inputs`, string),
    outputs: array(item.outputs, `${path}.outputs`, string),
  };
}

function parseDataset(value: unknown, path: string): LifecycleDataset {
  const item = record(value, path);
  return {
    id: id(item.id, `${path}.id`),
    name: string(item.name, `${path}.name`),
    purpose: enumeration(item.purpose, `${path}.purpose`, [
      "pretraining", "sft", "development", "test",
    ]),
    count: integer(item.count, `${path}.count`),
    countUnit: enumeration(item.countUnit, `${path}.countUnit`, ["characters", "conversations"]),
    unknownTokens: nullable(item.unknownTokens, `${path}.unknownTokens`, integer),
    maxLength: nullable(item.maxLength, `${path}.maxLength`, integer),
    fingerprint: nullable(item.fingerprint, `${path}.fingerprint`, string),
    sourcePath: string(item.sourcePath, `${path}.sourcePath`),
    examples: unique(array(item.examples, `${path}.examples`, (value, path) => {
      const example = record(value, path);
      return {
        id: id(example.id, `${path}.id`),
        input: string(example.input, `${path}.input`),
        output: nullable(example.output, `${path}.output`, string),
      };
    }), `${path}.examples`, (example) => example.id),
    categories: unique(array(item.categories, `${path}.categories`, (value, path) => {
      const category = record(value, path);
      return { name: id(category.name, `${path}.name`), count: integer(category.count, `${path}.count`) };
    }), `${path}.categories`, (category) => category.name),
    note: string(item.note, `${path}.note`),
    usedBy: array(item.usedBy, `${path}.usedBy`, string),
  };
}

function parseRun(value: unknown, path: string): LifecycleRun {
  const item = record(value, path);
  const maxSteps = integer(item.maxSteps, `${path}.maxSteps`);
  const step = integer(item.step, `${path}.step`);
  const bestStep = nullable(item.bestStep, `${path}.bestStep`, integer);
  const checkStep = (value: unknown, path: string) => {
    const result = integer(value, path);
    return result <= step && result <= maxSteps ? result : invalid(path);
  };
  if (step > maxSteps || (bestStep !== null && bestStep > step)) invalid(`${path}.step`);
  const result: LifecycleRun = {
    id: id(item.id, `${path}.id`),
    title: string(item.title, `${path}.title`),
    kind: enumeration(item.kind, `${path}.kind`, ["pretrain", "sft"]),
    parentId: nullable(item.parentId, `${path}.parentId`, id),
    status: status(item.status, `${path}.status`),
    step, maxSteps, bestStep,
    batchSize: nullable(item.batchSize, `${path}.batchSize`, integer),
    parameters: nullable(item.parameters, `${path}.parameters`, integer),
    contextLength: nullable(item.contextLength, `${path}.contextLength`, integer),
    vocabSize: nullable(item.vocabSize, `${path}.vocabSize`, integer),
    device: nullable(item.device, `${path}.device`, string),
    learningRate: nullable(item.learningRate, `${path}.learningRate`, number),
    weighting: enumeration(item.weighting, `${path}.weighting`, ["token", "example"]),
    initialTrainLoss: nullable(item.initialTrainLoss, `${path}.initialTrainLoss`, number),
    finalTrainLoss: nullable(item.finalTrainLoss, `${path}.finalTrainLoss`, number),
    initialValidationLoss: nullable(item.initialValidationLoss, `${path}.initialValidationLoss`, number),
    bestValidationLoss: nullable(item.bestValidationLoss, `${path}.bestValidationLoss`, number),
    finalValidationLoss: nullable(item.finalValidationLoss, `${path}.finalValidationLoss`, number),
    checkpoints: unique(array(item.checkpoints, `${path}.checkpoints`, (value, path) => {
      const checkpoint = record(value, path);
      return {
        kind: enumeration(checkpoint.kind, `${path}.kind`, ["best", "latest"]),
        path: string(checkpoint.path, `${path}.path`),
        step: nullable(checkpoint.step, `${path}.step`, checkStep),
        available: boolean(checkpoint.available, `${path}.available`),
      };
    }), `${path}.checkpoints`, (checkpoint) => checkpoint.kind),
    training: unique(array(item.training, `${path}.training`, (value, path) => {
      const point = record(value, path);
      return {
        step: checkStep(point.step, `${path}.step`),
        loss: number(point.loss, `${path}.loss`),
        learningRate: nullable(point.learningRate, `${path}.learningRate`, number),
        gradientNorm: nullable(point.gradientNorm, `${path}.gradientNorm`, number),
      };
    }), `${path}.training`, (point) => point.step),
    validation: unique(array(item.validation, `${path}.validation`, (value, path) => {
      const point = record(value, path);
      return {
        step: checkStep(point.step, `${path}.step`),
        loss: number(point.loss, `${path}.loss`),
        tokenLoss: nullable(point.tokenLoss, `${path}.tokenLoss`, number),
        exampleLoss: nullable(point.exampleLoss, `${path}.exampleLoss`, number),
        isBest: boolean(point.isBest, `${path}.isBest`),
      };
    }), `${path}.validation`, (point) => point.step),
    note: string(item.note, `${path}.note`),
    sourcePath: string(item.sourcePath, `${path}.sourcePath`),
  };
  for (const points of [result.training, result.validation]) {
    if (points.some((point, index) => index > 0 && point.step <= points[index - 1].step)) {
      invalid(`${path}.steps`);
    }
  }
  return result;
}

function parseEvaluation(value: unknown, path: string): LifecycleEvaluation {
  const item = record(value, path);
  const parseAnswer = (value: unknown, path: string) => {
    const answer = record(value, path);
    return {
      answer: string(answer.answer, `${path}.answer`),
      matched: boolean(answer.matched, `${path}.matched`),
      stopped: boolean(answer.stopped, `${path}.stopped`),
    };
  };
  const result: LifecycleEvaluation = {
    total: integer(item.total, `${path}.total`),
    previousRunId: id(item.previousRunId, `${path}.previousRunId`),
    optimizedRunId: id(item.optimizedRunId, `${path}.optimizedRunId`),
    previousMatches: integer(item.previousMatches, `${path}.previousMatches`),
    optimizedMatches: integer(item.optimizedMatches, `${path}.optimizedMatches`),
    previousStops: integer(item.previousStops, `${path}.previousStops`),
    optimizedStops: integer(item.optimizedStops, `${path}.optimizedStops`),
    frozenAt: nullable(item.frozenAt, `${path}.frozenAt`, string),
    selectedAt: nullable(item.selectedAt, `${path}.selectedAt`, string),
    evaluatedAt: nullable(item.evaluatedAt, `${path}.evaluatedAt`, string),
    selectionBeforeTest: nullable(item.selectionBeforeTest, `${path}.selectionBeforeTest`, boolean),
    overlap: nullable(item.overlap, `${path}.overlap`, integer),
    testSha256: nullable(item.testSha256, `${path}.testSha256`, string),
    manifestSha256: nullable(item.manifestSha256, `${path}.manifestSha256`, string),
    selectionMetric: string(item.selectionMetric, `${path}.selectionMetric`),
    categories: unique(array(item.categories, `${path}.categories`, (value, path) => {
      const category = record(value, path);
      return {
        id: id(category.id, `${path}.id`),
        name: string(category.name, `${path}.name`),
        total: integer(category.total, `${path}.total`),
        previousMatches: integer(category.previousMatches, `${path}.previousMatches`),
        optimizedMatches: integer(category.optimizedMatches, `${path}.optimizedMatches`),
      };
    }), `${path}.categories`, (category) => category.id),
    rows: unique(array(item.rows, `${path}.rows`, (value, path) => {
      const row = record(value, path);
      return {
        id: id(row.id, `${path}.id`),
        category: id(row.category, `${path}.category`),
        question: string(row.question, `${path}.question`),
        reference: string(row.reference, `${path}.reference`),
        previous: parseAnswer(row.previous, `${path}.previous`),
        optimized: parseAnswer(row.optimized, `${path}.optimized`),
      };
    }), `${path}.rows`, (row) => row.id),
    notes: array(item.notes, `${path}.notes`, string),
  };
  if (
    result.rows.length !== result.total ||
    result.rows.filter((row) => row.previous.matched).length !== result.previousMatches ||
    result.rows.filter((row) => row.optimized.matched).length !== result.optimizedMatches ||
    result.rows.filter((row) => row.previous.stopped).length !== result.previousStops ||
    result.rows.filter((row) => row.optimized.stopped).length !== result.optimizedStops ||
    result.categories.reduce((sum, category) => sum + category.total, 0) !== result.total ||
    (result.overlap !== null && result.overlap > result.total)
  ) invalid(`${path}.totals`);
  const categoryIds = new Set(result.categories.map((category) => category.id));
  if (result.rows.some((row) => !categoryIds.has(row.category))) invalid(`${path}.rows.category`);
  for (const category of result.categories) {
    const rows = result.rows.filter((row) => row.category === category.id);
    if (
      rows.length !== category.total ||
      rows.filter((row) => row.previous.matched).length !== category.previousMatches ||
      rows.filter((row) => row.optimized.matched).length !== category.optimizedMatches
    ) invalid(`${path}.categories.totals`);
  }
  return result;
}

export function parseLifecycleData(value: unknown): LifecycleData {
  const item = record(value, "root");
  if (item.schemaVersion !== 1) invalid("schemaVersion");
  return {
    schemaVersion: 1,
    generatedAt: string(item.generatedAt, "generatedAt"),
    source: enumeration(item.source, "source", ["local-artifacts", "recorded-snapshot"]),
    stages: unique(array(item.stages, "stages", parseStage), "stages.id", (stage) => stage.id),
    datasets: unique(array(item.datasets, "datasets", parseDataset), "datasets.id", (dataset) => dataset.id),
    runs: unique(array(item.runs, "runs", parseRun), "runs.id", (run) => run.id),
    evaluation: nullable(item.evaluation, "evaluation", parseEvaluation),
    warnings: array(item.warnings, "warnings", string),
    chatModels: unique(array(item.chatModels, "chatModels", (value, path) => {
      const model = record(value, path);
      return {
        id: id(model.id, `${path}.id`),
        label: string(model.label, `${path}.label`),
        available: boolean(model.available, `${path}.available`),
      };
    }), "chatModels.id", (model) => model.id),
  };
}

export function parseLifecycleChatResult(value: unknown): LifecycleChatResult {
  const item = record(value, "chat");
  return {
    modelId: id(item.modelId, "chat.modelId"),
    question: string(item.question, "chat.question"),
    answer: string(item.answer, "chat.answer"),
    rawAnswer: string(item.rawAnswer, "chat.rawAnswer"),
    stopped: boolean(item.stopped, "chat.stopped"),
    step: integer(item.step, "chat.step"),
    generatedTokens: integer(item.generatedTokens, "chat.generatedTokens"),
  };
}

export function isLifecycleAbort(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

async function readResponse(path: string, options: RequestInit): Promise<unknown> {
  let response: Response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (options.signal?.aborted || isLifecycleAbort(error)) throw error;
    throw new LifecycleApiError("无法连接本地训练服务。", "network");
  }
  let value: unknown;
  try {
    value = await response.json();
  } catch (error) {
    if (options.signal?.aborted || isLifecycleAbort(error)) throw error;
    throw new LifecycleApiError(
      response.ok ? "训练周期接口返回了无效的 JSON。" : `训练周期请求失败（HTTP ${response.status}）。`,
      response.ok ? "invalid-data" : "http",
      response.status,
    );
  }
  if (!response.ok) {
    throw new LifecycleApiError(
      isRecord(value) && typeof value.error === "string" ? value.error : `训练周期请求失败（HTTP ${response.status}）。`,
      "http", response.status,
    );
  }
  return value;
}

async function request(path: string, options: RequestInit = {}): Promise<unknown> {
  const controller = new AbortController();
  let timedOut = false;
  const abort = () => controller.abort();
  if (options.signal?.aborted) throw new DOMException("请求已取消。", "AbortError");
  options.signal?.addEventListener("abort", abort, { once: true });
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, options.method === "POST" ? 50_000 : 8_000);
  try {
    return await readResponse(path, { ...options, signal: controller.signal });
  } catch (error) {
    if (options.signal?.aborted) throw new DOMException("请求已取消。", "AbortError");
    if (timedOut) throw new LifecycleApiError("本地训练服务响应超时，请稍后重试。", "network");
    throw error;
  } finally {
    clearTimeout(timer);
    options.signal?.removeEventListener("abort", abort);
  }
}

export interface LifecycleLoadResult {
  data: LifecycleData;
  backendConnected: boolean;
  snapshot: LifecycleData | null;
}

export async function fetchLifecycle(
  { signal, snapshot = null }: { signal?: AbortSignal; snapshot?: LifecycleData | null } = {},
): Promise<LifecycleLoadResult> {
  let live: LifecycleData | null = null;
  let failure: LifecycleApiError | null = null;
  try {
    live = parseLifecycleData(await request("/api/lifecycle", { signal }));
    if (live.source !== "local-artifacts") invalid("API.source");
    if (live.runs.some((run) => run.status !== "missing")) {
      return { data: live, backendConnected: true, snapshot };
    }
  } catch (error) {
    if (signal?.aborted || isLifecycleAbort(error)) throw error;
    if (!(error instanceof LifecycleApiError) || error.code === "invalid-data") throw error;
    failure = error;
  }
  let recorded = snapshot;
  if (!recorded) {
    try {
      recorded = parseLifecycleData(await request(`${import.meta.env.BASE_URL}data/lifecycle.json`, { signal }));
      if (recorded.source !== "recorded-snapshot") invalid("snapshot.source");
    } catch (error) {
      if (signal?.aborted || isLifecycleAbort(error)) throw error;
      if (live) return { data: live, backendConnected: true, snapshot: null };
      throw error;
    }
  }
  return {
    data: {
      ...recorded,
      source: "recorded-snapshot",
      chatModels: live?.chatModels ?? recorded.chatModels.map((model) => ({ ...model, available: false })),
      warnings: [
        ...recorded.warnings,
        ...(live?.warnings ?? []),
        live
          ? "本地服务已连接，但未找到训练产物；当前展示随项目保存的历史快照，聊天可用性以本地服务为准。"
          : `${failure?.message ?? "本地训练服务不可用。"} 当前展示历史快照，实时对话不可用。`,
      ],
    },
    backendConnected: live !== null,
    snapshot: recorded,
  };
}

export async function chatLifecycle(
  modelId: string,
  prompt: string,
  maxNewTokens: number,
  signal?: AbortSignal,
): Promise<LifecycleChatResult> {
  if (!modelId.trim() || !prompt.trim() || !Number.isInteger(maxNewTokens) || maxNewTokens < 1 || maxNewTokens > 48) {
    throw new LifecycleApiError("请选择模型、输入问题，并使用 1～48 的生成长度。", "input");
  }
  const result = parseLifecycleChatResult(await request("/api/lifecycle/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ modelId, prompt, maxNewTokens }),
    signal,
  }));
  if (result.modelId !== modelId || result.question !== prompt || result.generatedTokens > maxNewTokens) invalid("chat.response");
  return result;
}
