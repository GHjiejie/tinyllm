import { isRecord } from "./live-api";
import type { ModelTrace, TracePrediction, TraceRequest } from "./model-trace-types";

export const DEFAULT_TRACE_REQUEST: TraceRequest = {
  modelId: "sft-instructions", text: "你好。", mode: "chat", tokenIndex: null,
};

const MODEL_IDS = ["pretrain", "sft-initial", "sft-balanced", "sft-instructions"] as const;
const SUM_TOLERANCE = 0.00005;

export class ModelTraceApiError extends Error {
  constructor(
    message: string,
    readonly code: "input" | "network" | "http" | "invalid-data" | "offline",
    readonly status: number | null = null,
  ) {
    super(message);
    this.name = "ModelTraceApiError";
  }
}

function invalid(path: string): never {
  throw new ModelTraceApiError(`模型内部数据的 ${path} 不一致，已停止展示这次计算。`, "invalid-data");
}

function record(value: unknown, path: string): Record<string, unknown> {
  return isRecord(value) ? value : invalid(path);
}
function string(value: unknown, path: string): string {
  return typeof value === "string" ? value : invalid(path);
}
function bool(value: unknown, path: string): boolean {
  return typeof value === "boolean" ? value : invalid(path);
}
function number(value: unknown, path: string): number {
  return typeof value === "number" && Number.isFinite(value) ? value : invalid(path);
}
function natural(value: unknown, path: string): number {
  const parsed = number(value, path);
  return Number.isInteger(parsed) && parsed >= 0 ? parsed : invalid(path);
}
function positive(value: unknown, path: string): number {
  const parsed = natural(value, path);
  return parsed > 0 ? parsed : invalid(path);
}
function probability(value: unknown, path: string): number {
  const parsed = number(value, path);
  return parsed >= 0 && parsed <= 1 ? parsed : invalid(path);
}
function array<T>(value: unknown, path: string, parse: (value: unknown, path: string) => T): T[] {
  if (!Array.isArray(value)) return invalid(path);
  return value.map((entry: unknown, index) => parse(entry, `${path}[${index}]`));
}
function enumeration<T extends string>(value: unknown, path: string, allowed: readonly T[]): T {
  for (const item of allowed) if (value === item) return item;
  return invalid(path);
}
function shape(value: unknown, path: string, expected: number[]): number[] {
  const parsed = array(value, path, natural);
  if (parsed.length !== expected.length || parsed.some((item, index) => item !== expected[index])) invalid(path);
  return parsed;
}
function vector(value: unknown, path: string, width: number): number[] {
  const parsed = array(value, path, number);
  return parsed.length === width ? parsed : invalid(path);
}
function matrix(value: unknown, path: string, rows: number, width: number): number[][] {
  const parsed = array(value, path, (row, path) => vector(row, path, width));
  return parsed.length === rows ? parsed : invalid(path);
}
function close(left: number, right: number, tolerance = 0.0001): boolean {
  return Math.abs(left - right) <= tolerance * Math.max(1, Math.abs(left), Math.abs(right));
}
function sameVector(left: number[], right: number[], path: string): void {
  if (left.length !== right.length || left.some((value, index) => !close(value, right[index]))) invalid(path);
}
function addedVector(left: number[], right: number[], sum: number[], path: string): void {
  sameVector(left.map((value, index) => value + right[index]), sum, path);
}

function predictions(value: unknown, path: string, vocabSize: number): TracePrediction[] {
  const parsed = array(value, path, (entry, path) => {
    const item = record(entry, path);
    const id = natural(item.id, `${path}.id`);
    if (id >= vocabSize) invalid(`${path}.id`);
    return { id, token: string(item.token, `${path}.token`), logit: number(item.logit, `${path}.logit`), probability: probability(item.probability, `${path}.probability`) };
  });
  if (!parsed.length || parsed.length > vocabSize || new Set(parsed.map((item) => item.id)).size !== parsed.length) invalid(path);
  let total = 0;
  for (let index = 0; index < parsed.length; index++) {
    total += parsed[index].probability;
    if (index > 0) {
      const previous = parsed[index - 1];
      const current = parsed[index];
      if (current.logit > previous.logit + 0.00001 || current.probability > previous.probability + 0.000001) invalid(`${path}.order`);
      if (current.probability > 0 && previous.probability > 0 && !close(Math.log(current.probability / previous.probability), current.logit - previous.logit, 0.0002)) invalid(`${path}.softmax`);
    }
  }
  if (total > 1 + SUM_TOLERANCE || (parsed.length === vocabSize && Math.abs(total - 1) > SUM_TOLERANCE)) invalid(`${path}.sum`);
  return parsed;
}

/** Parse every displayed tensor and cross-check the model's observable algebra. */
export function parseModelTrace(value: unknown): ModelTrace {
  const item = record(value, "root");
  if (item.schemaVersion !== 1) invalid("schemaVersion");
  const model = record(item.model, "model");
  const config = record(model.config, "model.config");
  const vocabSize = positive(config.vocabSize, "model.config.vocabSize");
  const dModel = positive(config.dModel, "model.config.dModel");
  const dFf = positive(config.dFf, "model.config.dFf");
  const nLayers = positive(config.nLayers, "model.config.nLayers");
  const nHeads = positive(config.nHeads, "model.config.nHeads");
  const headDim = positive(config.headDim, "model.config.headDim");
  const contextLength = positive(config.contextLength, "model.config.contextLength");
  if (nHeads * headDim !== dModel) invalid("model.config.headDim");
  const input = record(item.input, "input");
  const text = string(input.text, "input.text");
  const mode = enumeration(input.mode, "input.mode", ["chat", "text"]);
  const formattedText = string(input.formattedText, "input.formattedText");
  if (formattedText !== (mode === "chat" ? `問：${text}\n答：` : text)) invalid("input.formattedText");
  const ids = array(input.ids, "input.ids", natural);
  const length = ids.length;
  if (length === 0 || length > contextLength || ids.some((id) => id >= vocabSize)) invalid("input.ids");
  const characters = Array.from(formattedText);
  const tokens = array(input.tokens, "input.tokens", (entry, path) => {
    const token = record(entry, path);
    return {
      position: natural(token.position, `${path}.position`), text: string(token.text, `${path}.text`),
      token: string(token.token, `${path}.token`), id: natural(token.id, `${path}.id`),
      source: enumeration(token.source, `${path}.source`, ["user", "template"]), unknown: bool(token.unknown, `${path}.unknown`),
    };
  });
  if (tokens.length !== length || characters.length !== length) invalid("input.tokens.length");
  tokens.forEach((token, index) => {
    const isUser = mode === "text" || (index >= 2 && index < 2 + Array.from(text).length);
    if (token.position !== index || token.id !== ids[index] || token.text !== characters[index] || token.source !== (isUser ? "user" : "template")) invalid(`input.tokens[${index}]`);
    if ((!token.unknown && token.token !== token.text) || (token.unknown && token.token !== "<unk>")) invalid(`input.tokens[${index}].token`);
  });
  const selectedTokenIndex = natural(input.selectedTokenIndex, "input.selectedTokenIndex");
  if (selectedTokenIndex >= length || input.addBos !== false || input.addEos !== false) invalid("input.selectedTokenIndex");
  const embedding = record(item.embedding, "embedding");
  const tokenVectors = matrix(embedding.tokenVectors, "embedding.tokenVectors", length, dModel);
  const positionVectors = matrix(embedding.positionVectors, "embedding.positionVectors", length, dModel);
  const combinedVectors = matrix(embedding.combinedVectors, "embedding.combinedVectors", length, dModel);
  tokenVectors.forEach((row, index) => addedVector(row, positionVectors[index], combinedVectors[index], `embedding.combinedVectors[${index}]`));
  const layers = array(item.layers, "layers", (entry, path) => {
    const layer = record(entry, path);
    const attentionScores = array(layer.attentionScores, `${path}.attentionScores`, (row, path) => {
      const scores = array(row, path, (value, path) => value === null ? null : number(value, path));
      return scores.length === length ? scores : invalid(path);
    });
    const attentionWeights = matrix(layer.attentionWeights, `${path}.attentionWeights`, nHeads, length);
    if (attentionScores.length !== nHeads) invalid(`${path}.attentionScores`);
    attentionScores.forEach((scores, head) => {
      const visible = scores.slice(0, selectedTokenIndex + 1);
      if (visible.some((score) => score === null) || scores.slice(selectedTokenIndex + 1).some((score) => score !== null)) invalid(`${path}.attentionScores.mask`);
      const finiteScores = visible.map((score) => score === null ? invalid(`${path}.attentionScores`) : score);
      const maximum = Math.max(...finiteScores);
      const exp = finiteScores.map((score) => Math.exp(score - maximum));
      const normalizer = exp.reduce((sum, value) => sum + value, 0);
      const weights = attentionWeights[head];
      if (weights.some((weight, index) => weight < 0 || weight > 1 || (index > selectedTokenIndex && weight !== 0)) || Math.abs(weights.reduce((sum, weight) => sum + weight, 0) - 1) > SUM_TOLERANCE) invalid(`${path}.attentionWeights.mask`);
      finiteScores.forEach((_, index) => { if (Math.abs(weights[index] - exp[index] / normalizer) > SUM_TOLERANCE) invalid(`${path}.attentionWeights.softmax`); });
    });
    const parsed = {
      index: natural(layer.index, `${path}.index`), input: vector(layer.input, `${path}.input`, dModel),
      attentionNorm: vector(layer.attentionNorm, `${path}.attentionNorm`, dModel),
      query: vector(layer.query, `${path}.query`, dModel), key: vector(layer.key, `${path}.key`, dModel), value: vector(layer.value, `${path}.value`, dModel),
      attentionScores, attentionWeights,
      attentionContext: vector(layer.attentionContext, `${path}.attentionContext`, dModel),
      attentionOutput: vector(layer.attentionOutput, `${path}.attentionOutput`, dModel),
      afterAttention: vector(layer.afterAttention, `${path}.afterAttention`, dModel),
      mlpNorm: vector(layer.mlpNorm, `${path}.mlpNorm`, dModel), mlpUp: vector(layer.mlpUp, `${path}.mlpUp`, dFf),
      mlpActivated: vector(layer.mlpActivated, `${path}.mlpActivated`, dFf),
      mlpOutput: vector(layer.mlpOutput, `${path}.mlpOutput`, dModel), output: vector(layer.output, `${path}.output`, dModel),
    };
    addedVector(parsed.input, parsed.attentionOutput, parsed.afterAttention, `${path}.afterAttention`);
    addedVector(parsed.afterAttention, parsed.mlpOutput, parsed.output, `${path}.output`);
    for (let head = 0; head < nHeads; head++) {
      const offset = head * headDim;
      let dot = 0;
      for (let index = 0; index < headDim; index++) dot += parsed.query[offset + index] * parsed.key[offset + index];
      const selfScore = parsed.attentionScores[head][selectedTokenIndex];
      if (selfScore === null || !close(dot / Math.sqrt(headDim), selfScore)) invalid(`${path}.attentionScores.self`);
    }
    return parsed;
  });
  if (layers.length !== nLayers) invalid("layers.length");
  layers.forEach((layer, index) => {
    if (layer.index !== index) invalid(`layers[${index}].index`);
    sameVector(layer.input, index === 0 ? combinedVectors[selectedTokenIndex] : layers[index - 1].output, `layers[${index}].input`);
  });
  const output = record(item.output, "output");
  const probabilitySum = number(output.probabilitySum, "output.probabilitySum");
  if (Math.abs(probabilitySum - 1) > SUM_TOLERANCE) invalid("output.probabilitySum");
  const selectedTopK = predictions(output.selectedTopK, "output.selectedTopK", vocabSize);
  const nextTopK = predictions(output.nextTopK, "output.nextTopK", vocabSize);
  if (selectedTokenIndex === length - 1 && (selectedTopK.length !== nextTopK.length || selectedTopK.some((prediction, index) => {
    const next = nextTopK[index];
    return prediction.id !== next.id || prediction.token !== next.token || !close(prediction.logit, next.logit) || !close(prediction.probability, next.probability);
  }))) invalid("output.nextTopK");
  const verification = record(item.verification, "verification");
  function errorBound(value: unknown, path: string): number {
    const parsed = number(value, path);
    return parsed >= 0 && parsed <= 0.001 ? parsed : invalid(path);
  }
  if (verification.modelUnchanged !== true) invalid("verification.modelUnchanged");
  const checkpointSha256 = string(model.checkpointSha256, "model.checkpointSha256");
  if (!/^[a-f0-9]{64}$/i.test(checkpointSha256)) invalid("model.checkpointSha256");
  return {
    schemaVersion: 1,
    source: enumeration(item.source, "source", ["live-checkpoint", "recorded-snapshot"]), capturedAt: string(item.capturedAt, "capturedAt"),
    model: {
      id: enumeration(model.id, "model.id", MODEL_IDS), label: string(model.label, "model.label"),
      checkpoint: string(model.checkpoint, "model.checkpoint"), checkpointSha256, step: natural(model.step, "model.step"),
      device: enumeration(model.device, "model.device", ["cpu"]), dtype: enumeration(model.dtype, "model.dtype", ["float32"]),
      config: {
        vocabSize, dModel, dFf, nLayers, nHeads, headDim, contextLength,
        positionEncoding: enumeration(config.positionEncoding, "model.config.positionEncoding", ["learned"]),
        normType: enumeration(config.normType, "model.config.normType", ["layernorm"]),
        mlpType: enumeration(config.mlpType, "model.config.mlpType", ["gelu"]), tiedEmbeddings: bool(config.tiedEmbeddings, "model.config.tiedEmbeddings"),
      },
    },
    input: { text, mode, formattedText, ids, tokens, selectedTokenIndex, addBos: false, addEos: false },
    embedding: { tableShape: shape(embedding.tableShape, "embedding.tableShape", [vocabSize, dModel]), shape: shape(embedding.shape, "embedding.shape", [1, length, dModel]), tokenVectors, positionVectors, combinedVectors },
    layers,
    output: { finalNorm: vector(output.finalNorm, "output.finalNorm", dModel), logitsShape: shape(output.logitsShape, "output.logitsShape", [1, length, vocabSize]), selectedTopK, nextTopK, probabilitySum },
    verification: {
      embeddingSumMaxError: errorBound(verification.embeddingSumMaxError, "verification.embeddingSumMaxError"),
      attentionReconstructionMaxError: errorBound(verification.attentionReconstructionMaxError, "verification.attentionReconstructionMaxError"),
      blockResidualMaxError: errorBound(verification.blockResidualMaxError, "verification.blockResidualMaxError"),
      logitsMaxError: errorBound(verification.logitsMaxError, "verification.logitsMaxError"), modelUnchanged: true,
    },
    notes: array(item.notes, "notes", string),
  };
}

export function isModelTraceAbort(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

function validateRequest(request: TraceRequest): void {
  if (!MODEL_IDS.some((id) => id === request.modelId) || !request.text.trim() || Array.from(request.text).length > 56 || !["chat", "text"].some((mode) => mode === request.mode) || (request.tokenIndex !== null && (!Number.isInteger(request.tokenIndex) || request.tokenIndex < 0 || request.tokenIndex > 63))) {
    throw new ModelTraceApiError("请选择本地模型并输入 1～56 个字符，Token 位置必须是 0～63 的整数。", "input");
  }
}

function matchesRequest(data: ModelTrace, request: TraceRequest): boolean {
  return data.model.id === request.modelId && data.input.text === request.text && data.input.mode === request.mode && data.input.selectedTokenIndex === (request.tokenIndex ?? data.input.ids.length - 1);
}

async function read(path: string, init: RequestInit, timeout: number): Promise<unknown> {
  const controller = new AbortController();
  let timedOut = false;
  const external = init.signal;
  const abort = () => controller.abort();
  if (external?.aborted) throw new DOMException("计算已取消。", "AbortError");
  external?.addEventListener("abort", abort, { once: true });
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, timeout);
  try {
    let response: Response;
    try {
      response = await fetch(path, { ...init, signal: controller.signal });
    } catch (error) {
      if (external?.aborted || isModelTraceAbort(error)) throw error;
      throw new ModelTraceApiError("无法连接模型计算服务。", "network");
    }
    let value: unknown;
    try { value = await response.json(); }
    catch (error) {
      if (external?.aborted || isModelTraceAbort(error)) throw error;
      throw new ModelTraceApiError(response.ok ? "模型计算服务返回了无效的 JSON。" : `模型计算失败（HTTP ${response.status}）。`, response.ok ? "invalid-data" : "http", response.status);
    }
    if (!response.ok) throw new ModelTraceApiError(isRecord(value) && typeof value.error === "string" ? value.error : `模型计算失败（HTTP ${response.status}）。`, "http", response.status);
    return value;
  } catch (error) {
    if (external?.aborted) throw new DOMException("计算已取消。", "AbortError");
    if (timedOut) throw new ModelTraceApiError("模型计算超过 60 秒，请稍后重试。", "network");
    throw error;
  } finally {
    clearTimeout(timer);
    external?.removeEventListener("abort", abort);
  }
}

function waitForRetry(delay: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new DOMException("计算已取消。", "AbortError"));
  return new Promise((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", abort);
      reject(new DOMException("计算已取消。", "AbortError"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", abort);
      resolve();
    }, delay);
    signal?.addEventListener("abort", abort, { once: true });
  });
}

async function readLiveTrace(request: TraceRequest, signal?: AbortSignal): Promise<unknown> {
  const retryDelays = [300, 600, 1_200, 2_400];
  for (let attempt = 0; ; attempt++) {
    try {
      return await read("/api/model-trace", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request), signal,
      }, 60_000);
    } catch (error) {
      if (signal?.aborted || isModelTraceAbort(error)) throw error;
      if (!(error instanceof ModelTraceApiError) || error.code !== "http" || error.status !== 409 || attempt >= retryDelays.length) throw error;
      // A browser refresh may leave an already accepted computation finishing.
      // Wait briefly for that slot rather than presenting unrelated old tensors.
      await waitForRetry(retryDelays[attempt], signal);
    }
  }
}

/** A recorded trace may only answer the identical recorded input and position. */
export async function fetchModelTrace(request: TraceRequest, signal?: AbortSignal): Promise<ModelTrace> {
  validateRequest(request);
  try {
    const data = parseModelTrace(await readLiveTrace(request, signal));
    if (data.source !== "live-checkpoint" || !matchesRequest(data, request)) invalid("response.request");
    return data;
  } catch (error) {
    if (signal?.aborted || isModelTraceAbort(error)) throw error;
    if (!(error instanceof ModelTraceApiError) || !["network", "http"].some((code) => code === error.code) || (error.code === "http" && error.status !== 404 && error.status !== 502 && error.status !== 503 && error.status !== 504)) throw error;
    const defaultInput = request.modelId === DEFAULT_TRACE_REQUEST.modelId && request.text === DEFAULT_TRACE_REQUEST.text && request.mode === DEFAULT_TRACE_REQUEST.mode;
    if (!defaultInput) throw new ModelTraceApiError(`${error.message} 更换输入或 Token 位置需要连接本地服务；已保留上一次结果。`, "offline");
    const snapshot = parseModelTrace(await read(`${import.meta.env.BASE_URL}data/model-trace.json`, { signal }, 8_000));
    if (snapshot.source !== "recorded-snapshot") invalid("snapshot.source");
    if (!matchesRequest(snapshot, request)) throw new ModelTraceApiError("离线快照只保存默认输入的最后一个 Token；查看其他位置需要连接本地服务。", "offline");
    return snapshot;
  }
}
