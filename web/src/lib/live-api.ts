export type TrainRequest = {
  name: string;
  corpusText: string;
  nLayers: number;
  dModel: number;
  nHeads: number;
  dFf: number;
  contextLength: number;
  batchSize: number;
  maxSteps: number;
  learningRate: number;
  minLearningRate: number;
  dropout: number;
  weightDecay: number;
  gradientClip: number;
  warmupSteps: number;
  evalInterval: number;
  seed: number;
  device: string;
  previewPrompt: string;
  previewTokens: number;
  tokenizerCorpusText?: string;
  corpusSource?: string;
};

export type RunStatus =
  "preparing" | "running" | "stopping" | "completed" | "stopped" | "failed";

export type RunSummary = {
  id: string;
  name: string;
  status: RunStatus;
  config: TrainRequest;
  step: number;
  maxSteps: number;
  parameters: number | null;
  device: string | null;
  error: string | null;
  hasCheckpoint: boolean;
  bestStep: number | null;
};

export type StreamEvent = {
  sequence: number;
  type: string;
  data: Record<string, unknown>;
};

export type HealthResponse = {
  status: "ok";
  devices: string[];
  activeRunId: string | null;
};

export type GenerateRequest = {
  prompt: string;
  maxNewTokens: number;
  temperature: number;
  topK: number | null;
  topP: number;
  seed: number;
  checkpoint: "latest" | "best";
};

export type GenerationResponse = {
  step: number;
  prompt: string;
  checkpoint: "latest" | "best";
  result: {
    text: string;
    new_text: string;
    new_token_ids: number[];
    used_kv_cache: boolean;
  };
};

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function finiteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

const numericRequestKeys = [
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
] as const;

function isTrainRequest(value: unknown): value is TrainRequest {
  return (
    isRecord(value) &&
    ["name", "corpusText", "device", "previewPrompt"].every(
      (key) => typeof value[key] === "string",
    ) &&
    numericRequestKeys.every((key) => finiteNumber(value[key])) &&
    ["tokenizerCorpusText", "corpusSource"].every(
      (key) => value[key] === undefined || typeof value[key] === "string",
    )
  );
}

function isNullableNumber(value: unknown): value is number | null {
  return value === null || finiteNumber(value);
}

export function parseRunSummary(value: unknown): RunSummary {
  const statuses: string[] = [
    "preparing",
    "running",
    "stopping",
    "completed",
    "stopped",
    "failed",
  ];
  if (
    !isRecord(value) ||
    typeof value.id !== "string" ||
    typeof value.name !== "string" ||
    typeof value.status !== "string" ||
    !statuses.includes(value.status) ||
    !isTrainRequest(value.config) ||
    !finiteNumber(value.step) ||
    !finiteNumber(value.maxSteps) ||
    !isNullableNumber(value.parameters) ||
    !isNullableNumber(value.bestStep) ||
    !(value.device === null || typeof value.device === "string") ||
    !(value.error === null || typeof value.error === "string") ||
    typeof value.hasCheckpoint !== "boolean"
  ) {
    throw new Error("本地服务返回了无法识别的训练任务，请检查服务版本。");
  }
  // All fields above have been validated at the HTTP / SSE boundary.
  return {
    id: value.id,
    name: value.name,
    status: value.status as RunStatus,
    config: value.config,
    step: value.step,
    maxSteps: value.maxSteps,
    parameters: value.parameters,
    device: value.device,
    error: value.error,
    hasCheckpoint: value.hasCheckpoint,
    bestStep: value.bestStep,
  };
}

export function parseStreamEvent(value: unknown): StreamEvent {
  if (
    !isRecord(value) ||
    !finiteNumber(value.sequence) ||
    !Number.isInteger(value.sequence) ||
    value.sequence < 0 ||
    typeof value.type !== "string" ||
    !isRecord(value.data)
  ) {
    throw new Error("收到无法识别的实时训练事件。");
  }
  return { sequence: value.sequence, type: value.type, data: value.data };
}

async function requestJson(
  path: string,
  options: RequestInit = {},
): Promise<unknown> {
  const response = await fetch(`/api${path}`, {
    ...options,
    headers: { "Content-Type": "application/json", ...options.headers },
  });
  let payload: unknown;
  try {
    payload = await response.json();
  } catch (error) {
    if (options.signal?.aborted) throw error;
    throw new ApiError(
      response.ok
        ? "本地服务返回了无效的 JSON。"
        : `本地服务请求失败（HTTP ${response.status}）。`,
      response.status,
    );
  }
  if (!response.ok) {
    throw new ApiError(
      isRecord(payload) && typeof payload.error === "string"
        ? payload.error
        : `本地服务请求失败（HTTP ${response.status}）。`,
      response.status,
    );
  }
  return payload;
}

function unwrapRun(value: unknown): RunSummary {
  if (!isRecord(value)) throw new Error("本地服务未返回训练任务。");
  return parseRunSummary(value.run);
}

export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const value = await requestJson("/health", { signal });
  if (
    !isRecord(value) ||
    value.status !== "ok" ||
    !Array.isArray(value.devices) ||
    !value.devices.every((item) => typeof item === "string") ||
    !(value.activeRunId === null || typeof value.activeRunId === "string")
  ) {
    throw new Error("无法识别本地服务的健康状态。");
  }
  return {
    status: "ok",
    devices: value.devices,
    activeRunId: value.activeRunId,
  };
}

export async function listRuns(signal?: AbortSignal): Promise<RunSummary[]> {
  const value = await requestJson("/runs", { signal });
  if (!isRecord(value) || !Array.isArray(value.runs)) {
    throw new Error("本地服务未返回任务列表。");
  }
  return value.runs.map(parseRunSummary);
}

export async function getRun(id: string, signal?: AbortSignal) {
  const value = await requestJson(`/runs/${encodeURIComponent(id)}`, {
    signal,
  });
  if (!isRecord(value) || !Array.isArray(value.events)) {
    throw new Error("本地服务未返回训练事件。");
  }
  return {
    run: parseRunSummary(value.run),
    events: value.events.map(parseStreamEvent),
  };
}

export async function startRun(config: TrainRequest, signal?: AbortSignal) {
  return unwrapRun(
    await requestJson("/runs", {
      method: "POST",
      body: JSON.stringify(config),
      signal,
    }),
  );
}

export async function stopRun(id: string, signal?: AbortSignal) {
  return unwrapRun(
    await requestJson(`/runs/${encodeURIComponent(id)}/stop`, {
      method: "POST",
      body: "{}",
      signal,
    }),
  );
}

export async function generateText(
  id: string,
  request: GenerateRequest,
  signal?: AbortSignal,
): Promise<GenerationResponse> {
  const value = await requestJson(`/runs/${encodeURIComponent(id)}/generate`, {
    method: "POST",
    body: JSON.stringify(request),
    signal,
  });
  if (
    !isRecord(value) ||
    !finiteNumber(value.step) ||
    typeof value.prompt !== "string" ||
    (value.checkpoint !== "best" && value.checkpoint !== "latest") ||
    !isRecord(value.result) ||
    typeof value.result.text !== "string" ||
    typeof value.result.new_text !== "string" ||
    !Array.isArray(value.result.new_token_ids) ||
    !value.result.new_token_ids.every(
      (item) => finiteNumber(item) && Number.isInteger(item),
    ) ||
    typeof value.result.used_kv_cache !== "boolean"
  ) {
    throw new Error("本地服务返回了无法识别的生成结果。");
  }
  return {
    step: value.step,
    prompt: value.prompt,
    checkpoint: value.checkpoint,
    result: {
      text: value.result.text,
      new_text: value.result.new_text,
      new_token_ids: value.result.new_token_ids,
      used_kv_cache: value.result.used_kv_cache,
    },
  };
}

export function isActiveRun(run: RunSummary): boolean {
  return ["preparing", "running", "stopping"].includes(run.status);
}

export function subscribeRun(
  id: string,
  after: number,
  onEvent: (event: StreamEvent) => void,
  onConnection: (state: "connected" | "reconnecting") => void,
  onError: (message: string) => void,
): () => void {
  const source = new EventSource(
    `/api/runs/${encodeURIComponent(id)}/events?after=${Math.max(0, after)}`,
  );
  source.onopen = () => onConnection("connected");
  source.onerror = () => onConnection("reconnecting");
  source.onmessage = (message) => {
    try {
      const value: unknown = JSON.parse(message.data);
      onEvent(parseStreamEvent(value));
    } catch (error) {
      onError(
        error instanceof Error ? error.message : "无法读取实时训练事件。",
      );
    }
  };
  return () => source.close();
}
