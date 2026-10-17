import { isRecord } from "./live-api";
import type { TrainingOutcomes, TrainingStepSummary, TrainingTokenPrediction, TrainingTrace, TrainingTraceRequest } from "./training-trace-types";

export const DEFAULT_TRAINING_TRACE_REQUEST: TrainingTraceRequest = {
  modelId: "pretrain", question: "你好。", answer: "你好。", steps: 1,
  inspectStep: null, learningRate: 0.001, weightDecay: 0.01, clipNorm: 1,
  seed: 1337, parameterName: null, parameterRow: null, tokenIndex: null,
};
const MODEL_IDS = ["pretrain", "sft-initial", "sft-balanced", "sft-instructions"] as const;

export class TrainingTraceApiError extends Error {
  constructor(message: string, readonly code: "input" | "network" | "http" | "invalid-data" | "offline", readonly status: number | null = null) {
    super(message);
    this.name = "TrainingTraceApiError";
  }
}
function invalid(path: string): never {
  throw new TrainingTraceApiError(`训练计算的 ${path} 不一致，已停止展示这次计算。`, "invalid-data");
}
function record(value: unknown, path: string): Record<string, unknown> { return isRecord(value) ? value : invalid(path); }
function string(value: unknown, path: string): string { return typeof value === "string" ? value : invalid(path); }
function bool(value: unknown, path: string): boolean { return typeof value === "boolean" ? value : invalid(path); }
function number(value: unknown, path: string): number { return typeof value === "number" && Number.isFinite(value) ? value : invalid(path); }
function nonnegative(value: unknown, path: string): number { const n = number(value, path); return n >= 0 ? n : invalid(path); }
function natural(value: unknown, path: string): number { const n = nonnegative(value, path); return Number.isSafeInteger(n) ? n : invalid(path); }
function positive(value: unknown, path: string): number { const n = natural(value, path); return n > 0 ? n : invalid(path); }
function probability(value: unknown, path: string): number { const n = nonnegative(value, path); return n <= 1 ? n : invalid(path); }
function nullable<T>(value: unknown, path: string, parse: (value: unknown, path: string) => T): T | null { return value === null ? null : parse(value, path); }
function array<T>(value: unknown, path: string, parse: (value: unknown, path: string) => T): T[] {
  return Array.isArray(value) ? value.map((entry: unknown, index) => parse(entry, `${path}[${index}]`)) : invalid(path);
}
function enumeration<T extends string>(value: unknown, path: string, choices: readonly T[]): T {
  for (const choice of choices) if (value === choice) return choice;
  return invalid(path);
}
function shape(value: unknown, path: string): number[] {
  const parsed = array(value, path, positive);
  return parsed.length > 0 && parsed.length <= 4 ? parsed : invalid(path);
}
function vector(value: unknown, path: string, width: number): number[] {
  const parsed = array(value, path, number);
  return parsed.length === width ? parsed : invalid(path);
}
function close(a: number, b: number, tolerance = 0.00002): boolean {
  return Math.abs(a - b) <= tolerance * Math.max(1, Math.abs(a), Math.abs(b));
}
function equalNumber(a: number, b: number, path: string, tolerance?: number): void { if (!close(a, b, tolerance)) invalid(path); }
function sameVector(a: number[], b: number[], path: string, tolerance?: number): void {
  if (a.length !== b.length || a.some((n, i) => !close(n, b[i], tolerance))) invalid(path);
}
function norm(values: number[]): number { return Math.sqrt(values.reduce((sum, n) => sum + n * n, 0)); }
function sameShape(a: number[], b: number[], path: string): void { if (a.length !== b.length || a.some((n, i) => n !== b[i])) invalid(path); }
function errorBound(value: unknown, path: string): number { const n = nonnegative(value, path); return n <= 0.001 ? n : invalid(path); }
function timestamp(value: unknown, path: string): string { const parsed = string(value, path); return Number.isFinite(Date.parse(parsed)) ? parsed : invalid(path); }

export function validateTrainingTraceRequest(request: TrainingTraceRequest): void {
  const bounded = (value: number, low: number, high: number) => Number.isFinite(value) && value >= low && value <= high;
  const index = (value: number | null, maximum: number) => value === null || (Number.isSafeInteger(value) && bounded(value, 0, maximum));
  if (!MODEL_IDS.some((id) => id === request.modelId)
    || !request.question.trim() || !request.answer.trim()
    || Array.from(request.question).length > 64 || Array.from(request.answer).length > 64
    || /(?:^|\n)[問答]：/.test(request.question) || /(?:^|\n)[問答]：/.test(request.answer)
    || !Number.isSafeInteger(request.steps) || !bounded(request.steps, 1, 12)
    || (request.inspectStep !== null && (!Number.isSafeInteger(request.inspectStep) || !bounded(request.inspectStep, 1, request.steps)))
    || !bounded(request.learningRate, 0.000001, 0.01) || !bounded(request.weightDecay, 0, 0.1)
    || !bounded(request.clipNorm, 0.1, 10) || !Number.isSafeInteger(request.seed) || !bounded(request.seed, 0, 2 ** 31 - 1)
    || (request.parameterName !== null && (request.parameterName.length > 160 || !/^[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_0-9]+)*$/.test(request.parameterName)))
    || !index(request.parameterRow, 1_000_000) || !index(request.tokenIndex, 63)) {
    throw new TrainingTraceApiError("请输入有效的本地模型、短问答和训练参数：步数 1～12，学习率 0.000001～0.01，权重衰减 0～0.1，梯度裁剪 0.1～10。", "input");
  }
}

function parseRequest(value: unknown): TrainingTraceRequest {
  const r = record(value, "request");
  const request: TrainingTraceRequest = {
    modelId: enumeration(r.modelId, "request.modelId", MODEL_IDS), question: string(r.question, "request.question"), answer: string(r.answer, "request.answer"),
    steps: positive(r.steps, "request.steps"), inspectStep: nullable(r.inspectStep, "request.inspectStep", positive),
    learningRate: number(r.learningRate, "request.learningRate"), weightDecay: nonnegative(r.weightDecay, "request.weightDecay"), clipNorm: number(r.clipNorm, "request.clipNorm"),
    seed: natural(r.seed, "request.seed"), parameterName: nullable(r.parameterName, "request.parameterName", string), parameterRow: nullable(r.parameterRow, "request.parameterRow", natural), tokenIndex: nullable(r.tokenIndex, "request.tokenIndex", natural),
  };
  try { validateTrainingTraceRequest(request); } catch { invalid("request"); }
  return request;
}

function outcomePredictions(value: unknown, path: string, vocabulary: string[]): TrainingTokenPrediction[] {
  const parsed = array(value, path, (entry, path) => {
    const token = record(entry, path), id = natural(token.id, `${path}.id`);
    if (id >= vocabulary.length || token.token !== vocabulary[id]) invalid(`${path}.token`);
    return { id, token: vocabulary[id], probability: probability(token.probability, `${path}.probability`) };
  });
  if (parsed.length !== Math.min(5, vocabulary.length) || new Set(parsed.map((item) => item.id)).size !== parsed.length) invalid(`${path}.length`);
  parsed.forEach((item, index) => {
    if (index > 0 && item.probability > parsed[index - 1].probability + 0.0000001) invalid(`${path}.order`);
  });
  const total = parsed.reduce((sum, item) => sum + item.probability, 0);
  if (parsed[0].probability < 1 / vocabulary.length - 0.0000001 || total > 1.00005 || (parsed.length === vocabulary.length && Math.abs(total - 1) > 0.00005)) invalid(`${path}.sum`);
  return parsed;
}

function logProbabilityPair(p: number, logP: number, path: string): void {
  if (logP > 0) invalid(path);
  if (p > 0) equalNumber(logP, Math.log(p), path, 0.0001);
  // exp(logP) can underflow in the separately materialized float32 softmax.
  else if (logP > -100) invalid(path);
}

function parseOutcomes(value: unknown, vocabulary: string[], promptLength: number, contextLength: number, labels: number[], history: TrainingStepSummary[]): TrainingOutcomes {
  const o = record(value, "outcomes"), settings = record(o.settings, "outcomes.settings");
  if (settings.decoding !== "greedy" || settings.maxNewTokens !== 24 || settings.temperature !== 1 || settings.topK !== null || settings.topP !== null || settings.dropout !== false || settings.contextPolicy !== "sliding-window" || settings.useKvCache !== false) invalid("outcomes.settings");
  const eosId = vocabulary.indexOf("<eos>"), targets = labels.filter((id) => id !== -100);
  const snapshots = array(o.snapshots, "outcomes.snapshots", (entry, path) => {
    const snapshot = record(entry, path), step = natural(snapshot.step, `${path}.step`), evalLoss = nonnegative(snapshot.evalLoss, `${path}.evalLoss`);
    if (step > history.length) invalid(`${path}.step`);
    equalNumber(evalLoss, step === 0 ? history[0].evalLossBefore : history[step - 1].evalLossAfter, `${path}.evalLoss`);
    const g = record(snapshot.generation, `${path}.generation`), tokenIds = array(g.tokenIds, `${path}.generation.tokenIds`, natural);
    const text = string(g.text, `${path}.generation.text`), stopReason = enumeration(g.stopReason, `${path}.generation.stopReason`, ["eos", "max-tokens"]);
    if (!tokenIds.length || tokenIds.length > 24 || tokenIds.some((id) => id >= vocabulary.length) || text !== tokenIds.map((id) => vocabulary[id]).join("")) invalid(`${path}.generation.tokenIds`);
    const eosPosition = tokenIds.indexOf(eosId);
    if ((stopReason === "eos" && eosPosition !== tokenIds.length - 1) || (stopReason === "max-tokens" && (eosPosition !== -1 || tokenIds.length !== 24))) invalid(`${path}.generation.stopReason`);
    const tokens = array(g.tokens, `${path}.generation.tokens`, (entry, path) => {
      const token = record(entry, path), index = natural(token.index, `${path}.index`), id = natural(token.id, `${path}.id`);
      const parsed = {
        index, id, token: string(token.token, `${path}.token`), probability: probability(token.probability, `${path}.probability`), logProbability: number(token.logProbability, `${path}.logProbability`), contextLength: positive(token.contextLength, `${path}.contextLength`), droppedContextTokens: natural(token.droppedContextTokens, `${path}.droppedContextTokens`), topTokens: outcomePredictions(token.topTokens, `${path}.topTokens`, vocabulary),
      };
      if (id >= vocabulary.length || parsed.token !== vocabulary[id]) invalid(`${path}.token`);
      const expectedLength = Math.min(contextLength, promptLength + index), dropped = Math.max(0, promptLength + index - contextLength);
      if (parsed.contextLength !== expectedLength || parsed.droppedContextTokens !== dropped) invalid(`${path}.context`);
      logProbabilityPair(parsed.probability, parsed.logProbability, `${path}.logProbability`);
      equalNumber(parsed.probability, parsed.topTokens[0].probability, `${path}.greedyProbability`);
      const selected = parsed.topTokens.find((candidate) => candidate.id === id);
      if (selected) equalNumber(parsed.probability, selected.probability, `${path}.selectedProbability`);
      // torch.topk can omit argmax's lowest-ID choice when more than five
      // categories have the same maximum. The maximum probability is invariant.
      return parsed;
    });
    if (tokens.length !== tokenIds.length || tokens.some((token, index) => token.index !== index || token.id !== tokenIds[index])) invalid(`${path}.generation.tokens`);
    const reference = array(snapshot.reference, `${path}.reference`, (entry, path) => {
      const ref = record(entry, path), index = natural(ref.index, `${path}.index`), position = natural(ref.position, `${path}.position`), targetId = natural(ref.targetId, `${path}.targetId`), targetToken = string(ref.targetToken, `${path}.targetToken`);
      const p = probability(ref.probability, `${path}.probability`), nll = nonnegative(ref.nll, `${path}.nll`), topTokens = outcomePredictions(ref.topTokens, `${path}.topTokens`, vocabulary);
      if (targetId >= vocabulary.length || targetToken !== vocabulary[targetId] || index >= targets.length || targetId !== targets[index] || position !== promptLength - 1 + index) invalid(`${path}.target`);
      logProbabilityPair(p, -nll, `${path}.nll`);
      const target = topTokens.find((candidate) => candidate.id === targetId);
      if (target) equalNumber(p, target.probability, `${path}.targetProbability`);
      else if (p > topTokens[topTokens.length - 1].probability + 0.00002) invalid(`${path}.targetProbability`);
      return { index, position, targetId, targetToken, probability: p, nll, topTokens };
    });
    if (reference.length !== targets.length || reference.some((ref, index) => ref.index !== index)) invalid(`${path}.reference.length`);
    equalNumber(reference.reduce((sum, ref) => sum + ref.nll, 0) / reference.length, evalLoss, `${path}.reference.meanNll`);
    // Both first positions have exactly the same user prompt, before any answer
    // token is supplied. Full-sequence and incremental CPU kernels can round.
    equalNumber(tokens[0].probability, reference[0].topTokens[0].probability, `${path}.firstPrediction`, 0.0001);
    if (tokens[0].id === reference[0].targetId) equalNumber(tokens[0].probability, reference[0].probability, `${path}.firstTargetProbability`, 0.0001);
    return { step, evalLoss, generation: { text, tokenIds, stopReason, tokens }, reference };
  });
  if (snapshots.length !== history.length + 1 || snapshots.some((snapshot, index) => snapshot.step !== index)) invalid("outcomes.snapshots.steps");
  return {
    settings: { decoding: "greedy", maxNewTokens: 24, temperature: 1, topK: null, topP: null, dropout: false, contextPolicy: "sliding-window", useKvCache: false }, snapshots,
  };
}

/** Validate observable tensor algebra before presenting it as a real training step. */
export function parseTrainingTrace(value: unknown): TrainingTrace {
  const r = record(value, "root");
  if (r.schemaVersion !== 2) invalid("schemaVersion");
  const request = parseRequest(r.request);
  const m = record(r.model, "model");
  const model = {
    id: enumeration(m.id, "model.id", MODEL_IDS), label: string(m.label, "model.label"), checkpoint: string(m.checkpoint, "model.checkpoint"), checkpointSha256: string(m.checkpointSha256, "model.checkpointSha256"),
    baseStep: natural(m.baseStep, "model.baseStep"), parameters: positive(m.parameters, "model.parameters"), vocabSize: positive(m.vocabSize, "model.vocabSize"), dModel: positive(m.dModel, "model.dModel"), nLayers: positive(m.nLayers, "model.nLayers"), contextLength: positive(m.contextLength, "model.contextLength"), tiedEmbeddings: bool(m.tiedEmbeddings, "model.tiedEmbeddings"),
  };
  if (model.id !== request.modelId || !/^[a-f0-9]{64}$/i.test(model.checkpointSha256)) invalid("model.provenance");
  const e = record(r.experiment, "experiment");
  if (e.freshOptimizer !== true || e.trainingMode !== true) invalid("experiment.trainingMode");
  const experiment: TrainingTrace["experiment"] = {
    device: enumeration(e.device, "experiment.device", ["cpu"]), dtype: enumeration(e.dtype, "experiment.dtype", ["float32"]), optimizer: enumeration(e.optimizer, "experiment.optimizer", ["AdamW"]), freshOptimizer: true, trainingMode: true,
    dropout: probability(e.dropout, "experiment.dropout"), learningRate: number(e.learningRate, "experiment.learningRate"), weightDecay: nonnegative(e.weightDecay, "experiment.weightDecay"), clipNorm: number(e.clipNorm, "experiment.clipNorm"),
    beta1: probability(e.beta1, "experiment.beta1"), beta2: probability(e.beta2, "experiment.beta2"), epsilon: number(e.epsilon, "experiment.epsilon"), seed: natural(e.seed, "experiment.seed"), steps: positive(e.steps, "experiment.steps"),
  };
  if (experiment.dropout >= 1 || experiment.beta1 >= 1 || experiment.beta2 >= 1 || experiment.epsilon <= 0
    || experiment.learningRate !== request.learningRate || experiment.weightDecay !== request.weightDecay || experiment.clipNorm !== request.clipNorm || experiment.seed !== request.seed || experiment.steps !== request.steps) invalid("experiment.request");
  const x = record(r.example, "example");
  const question = string(x.question, "example.question"), answer = string(x.answer, "example.answer"), prompt = string(x.prompt, "example.prompt");
  if (question !== request.question || answer !== request.answer || prompt !== `問：${question}\n答：`) invalid("example.prompt");
  const vocabulary = array(x.vocabulary, "example.vocabulary", string);
  if (vocabulary.length !== model.vocabSize || new Set(vocabulary).size !== vocabulary.length || vocabulary.some((token) => !token)) invalid("example.vocabulary");
  const inputIds = array(x.inputIds, "example.inputIds", natural);
  const labels = array(x.labels, "example.labels", (value, path) => value === -100 ? -100 : natural(value, path));
  const length = inputIds.length;
  const text = Array.from(prompt + answer), promptLength = Array.from(prompt).length;
  if (!length || length > model.contextLength || text.length !== length || labels.length !== length || inputIds.some((id, i) => id >= model.vocabSize || vocabulary[id] !== text[i])) invalid("example.inputIds");
  const eosId = vocabulary.indexOf("<eos>");
  if (eosId < 0) invalid("example.vocabulary.eos");
  const supervisedTokens = positive(x.supervisedTokens, "example.supervisedTokens");
  if (supervisedTokens !== Array.from(answer).length + 1) invalid("example.supervisedTokens");
  labels.forEach((label, i) => { if (label !== (i < promptLength - 1 ? -100 : i + 1 < length ? inputIds[i + 1] : eosId)) invalid(`example.labels[${i}]`); });
  const selectedTokenIndex = natural(x.selectedTokenIndex, "example.selectedTokenIndex");
  if (selectedTokenIndex >= length || selectedTokenIndex !== (request.tokenIndex ?? promptLength - 1)) invalid("example.selectedTokenIndex");
  const positions = array(x.positions, "example.positions", (entry, path) => {
    const p = record(entry, path);
    return {
      index: natural(p.index, `${path}.index`), inputToken: string(p.inputToken, `${path}.inputToken`), inputId: natural(p.inputId, `${path}.inputId`), targetToken: string(p.targetToken, `${path}.targetToken`), targetId: natural(p.targetId, `${path}.targetId`), supervised: bool(p.supervised, `${path}.supervised`), trainProbability: probability(p.trainProbability, `${path}.trainProbability`), nll: nullable(p.nll, `${path}.nll`, nonnegative), lossContribution: nonnegative(p.lossContribution, `${path}.lossContribution`), logitGradNorm: nonnegative(p.logitGradNorm, `${path}.logitGradNorm`), embeddingGradNorm: nonnegative(p.embeddingGradNorm, `${path}.embeddingGradNorm`),
    };
  });
  if (positions.length !== length) invalid("example.positions.length");
  positions.forEach((p, i) => {
    const targetId = i + 1 < length ? inputIds[i + 1] : eosId, supervised = labels[i] !== -100;
    if (p.index !== i || p.inputId !== inputIds[i] || p.inputToken !== vocabulary[p.inputId] || p.targetId !== targetId || p.targetToken !== vocabulary[targetId] || p.supervised !== supervised) invalid(`example.positions[${i}].target`);
    if (!supervised && (p.nll !== null || p.lossContribution !== 0 || p.logitGradNorm !== 0)) invalid(`example.positions[${i}].mask`);
    if (supervised) {
      if (p.nll === null) invalid(`example.positions[${i}].nll`);
      // Probability may underflow to zero in float32; finite cross entropy remains valid.
      // Fused float32 log-softmax and a separately materialized softmax can
      // differ by several ULPs when the fine-tuned logits have large offsets.
      if (p.trainProbability > 0) equalNumber(p.nll, -Math.log(p.trainProbability), `example.positions[${i}].nll`, 0.0001);
      equalNumber(p.lossContribution, p.nll / supervisedTokens, `example.positions[${i}].lossContribution`);
    }
  });
  const history = array(r.history, "history", (entry, path) => {
    const h = record(entry, path);
    return { step: positive(h.step, `${path}.step`), trainLoss: nonnegative(h.trainLoss, `${path}.trainLoss`), evalLossBefore: nonnegative(h.evalLossBefore, `${path}.evalLossBefore`), evalLossAfter: nonnegative(h.evalLossAfter, `${path}.evalLossAfter`), gradNormBefore: nonnegative(h.gradNormBefore, `${path}.gradNormBefore`), gradNormAfter: nonnegative(h.gradNormAfter, `${path}.gradNormAfter`), clipFactor: probability(h.clipFactor, `${path}.clipFactor`), updateNorm: nonnegative(h.updateNorm, `${path}.updateNorm`), weightDeltaMax: nonnegative(h.weightDeltaMax, `${path}.weightDeltaMax`) };
  });
  if (history.length !== request.steps) invalid("history.length");
  history.forEach((h, i) => {
    if (h.step !== i + 1) invalid(`history[${i}].step`);
    equalNumber(h.clipFactor, Math.min(1, request.clipNorm / (h.gradNormBefore + 0.000001)), `history[${i}].clipFactor`);
    // A float32 reduction over millions of entries does not commute exactly
    // with elementwise scaling. Keep this allowance local to norm identities.
    equalNumber(h.gradNormAfter, h.gradNormBefore * h.clipFactor, `history[${i}].gradNormAfter`, 0.0001);
    if (i > 0) equalNumber(h.evalLossBefore, history[i - 1].evalLossAfter, `history[${i}].continuity`);
  });
  const s = record(r.step, "step"), index = positive(s.index, "step.index");
  if (index !== (request.inspectStep ?? request.steps)) invalid("step.index");
  const h = history[index - 1];
  const l = record(s.loss, "step.loss");
  const loss = {
    train: nonnegative(l.train, "step.loss.train"), evalBefore: nonnegative(l.evalBefore, "step.loss.evalBefore"), evalAfter: nonnegative(l.evalAfter, "step.loss.evalAfter"), supervisedTokens: positive(l.supervisedTokens, "step.loss.supervisedTokens"), sumNll: nonnegative(l.sumNll, "step.loss.sumNll"), selectedPosition: natural(l.selectedPosition, "step.loss.selectedPosition"), selectedTargetId: natural(l.selectedTargetId, "step.loss.selectedTargetId"), selectedProbabilities: vector(l.selectedProbabilities, "step.loss.selectedProbabilities", model.vocabSize), selectedLogitGradient: vector(l.selectedLogitGradient, "step.loss.selectedLogitGradient", model.vocabSize), expectedLogitGradient: vector(l.expectedLogitGradient, "step.loss.expectedLogitGradient", model.vocabSize), logitsShape: shape(l.logitsShape, "step.loss.logitsShape"),
  };
  if (loss.supervisedTokens !== supervisedTokens || loss.selectedPosition !== selectedTokenIndex || loss.selectedTargetId !== positions[selectedTokenIndex].targetId) invalid("step.loss.selection");
  sameShape(loss.logitsShape, [1, length, model.vocabSize], "step.loss.logitsShape");
  equalNumber(loss.train, h.trainLoss, "step.loss.train"); equalNumber(loss.evalBefore, h.evalLossBefore, "step.loss.evalBefore"); equalNumber(loss.evalAfter, h.evalLossAfter, "step.loss.evalAfter");
  equalNumber(loss.sumNll, positions.reduce((sum, p) => sum + (p.nll ?? 0), 0), "step.loss.sumNll");
  equalNumber(loss.train, loss.sumNll / supervisedTokens, "step.loss.mean");
  if (loss.selectedProbabilities.some((p) => p < 0 || p > 1)) invalid("step.loss.selectedProbabilities");
  equalNumber(loss.selectedProbabilities.reduce((sum, p) => sum + p, 0), 1, "step.loss.softmaxSum");
  equalNumber(loss.selectedProbabilities[loss.selectedTargetId], positions[selectedTokenIndex].trainProbability, "step.loss.targetProbability");
  const expected = loss.selectedProbabilities.map((p, i) => labels[selectedTokenIndex] === -100 ? 0 : (p - (i === loss.selectedTargetId ? 1 : 0)) / supervisedTokens);
  sameVector(loss.expectedLogitGradient, expected, "step.loss.expectedLogitGradient");
  sameVector(loss.selectedLogitGradient, expected, "step.loss.selectedLogitGradient");
  equalNumber(norm(loss.selectedLogitGradient), positions[selectedTokenIndex].logitGradNorm, "step.loss.logitGradNorm");
  const gradients = array(s.gradients, "step.gradients", (entry, path) => {
    const g = record(entry, path), dimensions = shape(g.shape, `${path}.shape`), width = dimensions[dimensions.length - 1];
    const gradient = vector(g.gradient, `${path}.gradient`, width), selectedNorm = nonnegative(g.selectedNorm, `${path}.selectedNorm`), globalNorm = nonnegative(g.globalNorm, `${path}.globalNorm`), layer = nullable(g.layer, `${path}.layer`, natural);
    if ((dimensions.length !== 2 && dimensions.length !== 3) || dimensions[dimensions.length - 2] !== length || (dimensions.length === 3 && dimensions[0] !== 1) || (layer !== null && layer >= model.nLayers)) invalid(`${path}.shape`);
    equalNumber(selectedNorm, norm(gradient), `${path}.selectedNorm`);
    if (selectedNorm > globalNorm + 0.00002 * Math.max(1, globalNorm)) invalid(`${path}.globalNorm`);
    return { id: string(g.id, `${path}.id`), label: string(g.label, `${path}.label`), layer, shape: dimensions, activation: vector(g.activation, `${path}.activation`, width), gradient, selectedNorm, globalNorm };
  });
  if (!gradients.length || new Set(gradients.map((g) => g.id)).size !== gradients.length) invalid("step.gradients.ids");
  const expectedGradientIds = ["embedding.token", "embedding.position", "embedding.combined", "embedding.dropout"];
  for (let layer = 0; layer < model.nLayers; layer++) {
    for (const node of ["input", "attention-norm", "attention-output", "mlp-norm", "mlp-output", "output"]) expectedGradientIds.push(`block.${layer}.${node}`);
  }
  expectedGradientIds.push("final-norm", "logits");
  if (gradients.length !== expectedGradientIds.length || gradients.some((g, i) => g.id !== expectedGradientIds[i])) invalid("step.gradients.chain");
  gradients.forEach((g, i) => {
    const isLogits = g.id === "logits", width = isLogits ? model.vocabSize : model.dModel;
    sameShape(g.shape, g.id === "embedding.position" ? [length, width] : [1, length, width], `step.gradients[${i}].shape`);
    const layerId = /^block\.(\d+)\./.exec(g.id);
    if (g.layer !== (layerId ? Number(layerId[1]) : null)) invalid(`step.gradients[${i}].layer`);
    if (isLogits) sameVector(g.gradient, loss.selectedLogitGradient, "step.gradients.logits.gradient");
    if (g.id === "embedding.token") equalNumber(g.selectedNorm, positions[selectedTokenIndex].embeddingGradNorm, "step.gradients.embedding.norm");
  });
  const parameters = array(s.parameters, "step.parameters", (entry, path) => {
    const p = record(entry, path), dimensions = shape(p.shape, `${path}.shape`), elements = positive(p.elements, `${path}.elements`), changedElements = natural(p.changedElements, `${path}.changedElements`), weightDecay = nonnegative(p.weightDecay, `${path}.weightDecay`);
    if (dimensions.length > 2 || elements !== dimensions.reduce((product, n) => product * n, 1) || changedElements > elements || (weightDecay !== 0 && weightDecay !== request.weightDecay)) invalid(`${path}.shape`);
    return { name: string(p.name, `${path}.name`), shape: dimensions, elements, weightDecay, gradNormRaw: nonnegative(p.gradNormRaw, `${path}.gradNormRaw`), gradNormClipped: nonnegative(p.gradNormClipped, `${path}.gradNormClipped`), weightNormBefore: nonnegative(p.weightNormBefore, `${path}.weightNormBefore`), weightNormAfter: nonnegative(p.weightNormAfter, `${path}.weightNormAfter`), deltaNorm: nonnegative(p.deltaNorm, `${path}.deltaNorm`), maxAbsDelta: nonnegative(p.maxAbsDelta, `${path}.maxAbsDelta`), changedElements };
  });
  if (!parameters.length || new Set(parameters.map((p) => p.name)).size !== parameters.length || parameters.reduce((sum, p) => sum + p.elements, 0) !== model.parameters || (model.tiedEmbeddings && parameters.some((p) => p.name === "lm_head.weight"))) invalid("step.parameters.uniqueParameters");
  parameters.forEach((p, i) => { equalNumber(p.gradNormClipped, p.gradNormRaw * h.clipFactor, `step.parameters[${i}].gradNormClipped`, 0.0001); });
  equalNumber(Math.hypot(...parameters.map((p) => p.gradNormRaw)), h.gradNormBefore, "step.parameters.globalNorm");
  equalNumber(Math.hypot(...parameters.map((p) => p.deltaNorm)), h.updateNorm, "step.parameters.updateNorm");
  equalNumber(Math.max(...parameters.map((p) => p.maxAbsDelta)), h.weightDeltaMax, "step.parameters.weightDeltaMax");
  const p = record(s.selectedParameter, "step.selectedParameter"), name = string(p.name, "step.selectedParameter.name"), dimensions = shape(p.shape, "step.selectedParameter.shape"), row = nullable(p.row, "step.selectedParameter.row", natural);
  const summary = parameters.find((parameter) => parameter.name === name);
  if (!summary) invalid("step.selectedParameter.name");
  sameShape(dimensions, summary.shape, "step.selectedParameter.shape");
  const expectedRow = dimensions.length === 1 ? null : request.parameterRow ?? (name === "token_embedding.weight" ? positions[promptLength - 1].targetId : 0);
  if ((dimensions.length === 1 && row !== null) || (dimensions.length === 2 && (row === null || row >= dimensions[0])) || name !== (request.parameterName ?? "token_embedding.weight") || row !== expectedRow) invalid("step.selectedParameter.selection");
  const width = dimensions[dimensions.length - 1];
  const selectedParameter = {
    name, shape: dimensions, row, weightDecay: nonnegative(p.weightDecay, "step.selectedParameter.weightDecay"),
    before: vector(p.before, "step.selectedParameter.before", width), gradRaw: vector(p.gradRaw, "step.selectedParameter.gradRaw", width), gradClipped: vector(p.gradClipped, "step.selectedParameter.gradClipped", width), after: vector(p.after, "step.selectedParameter.after", width), delta: vector(p.delta, "step.selectedParameter.delta", width),
    moment1Before: vector(p.moment1Before, "step.selectedParameter.moment1Before", width), moment2Before: vector(p.moment2Before, "step.selectedParameter.moment2Before", width), moment1After: vector(p.moment1After, "step.selectedParameter.moment1After", width), moment2After: vector(p.moment2After, "step.selectedParameter.moment2After", width), biasCorrectedMoment1: vector(p.biasCorrectedMoment1, "step.selectedParameter.biasCorrectedMoment1", width), biasCorrectedMoment2: vector(p.biasCorrectedMoment2, "step.selectedParameter.biasCorrectedMoment2", width), decayDelta: vector(p.decayDelta, "step.selectedParameter.decayDelta", width), adaptiveDelta: vector(p.adaptiveDelta, "step.selectedParameter.adaptiveDelta", width), reconstructedAfter: vector(p.reconstructedAfter, "step.selectedParameter.reconstructedAfter", width),
  };
  if (selectedParameter.weightDecay !== summary.weightDecay || selectedParameter.moment2Before.some((v) => v < 0) || selectedParameter.moment2After.some((v) => v < 0)) invalid("step.selectedParameter.moments");
  if (index === 1 && (selectedParameter.moment1Before.some((v) => v !== 0) || selectedParameter.moment2Before.some((v) => v !== 0))) invalid("step.selectedParameter.freshOptimizer");
  const o = record(s.optimizer, "step.optimizer");
  const optimizer = {
    step: positive(o.step, "step.optimizer.step"), learningRate: number(o.learningRate, "step.optimizer.learningRate"), beta1: probability(o.beta1, "step.optimizer.beta1"), beta2: probability(o.beta2, "step.optimizer.beta2"), epsilon: number(o.epsilon, "step.optimizer.epsilon"), clipNorm: number(o.clipNorm, "step.optimizer.clipNorm"), globalNormBefore: nonnegative(o.globalNormBefore, "step.optimizer.globalNormBefore"), globalNormAfter: nonnegative(o.globalNormAfter, "step.optimizer.globalNormAfter"), clipFactor: probability(o.clipFactor, "step.optimizer.clipFactor"),
  };
  if (optimizer.step !== index || optimizer.learningRate !== experiment.learningRate || optimizer.beta1 !== experiment.beta1 || optimizer.beta2 !== experiment.beta2 || optimizer.epsilon !== experiment.epsilon || optimizer.clipNorm !== experiment.clipNorm) invalid("step.optimizer.experiment");
  equalNumber(optimizer.globalNormBefore, h.gradNormBefore, "step.optimizer.globalNormBefore"); equalNumber(optimizer.globalNormAfter, h.gradNormAfter, "step.optimizer.globalNormAfter"); equalNumber(optimizer.clipFactor, h.clipFactor, "step.optimizer.clipFactor");
  selectedParameter.before.forEach((before, i) => {
    const path = `step.selectedParameter[${i}]`, grad = selectedParameter.gradRaw[i] * h.clipFactor;
    equalNumber(selectedParameter.gradClipped[i], grad, `${path}.clipped`);
    const m = experiment.beta1 * selectedParameter.moment1Before[i] + (1 - experiment.beta1) * grad;
    const v = experiment.beta2 * selectedParameter.moment2Before[i] + (1 - experiment.beta2) * grad * grad;
    const mHat = m / (1 - experiment.beta1 ** index), vHat = v / (1 - experiment.beta2 ** index);
    equalNumber(selectedParameter.moment1After[i], m, `${path}.moment1`); equalNumber(selectedParameter.moment2After[i], v, `${path}.moment2`);
    equalNumber(selectedParameter.biasCorrectedMoment1[i], mHat, `${path}.biasCorrection1`); equalNumber(selectedParameter.biasCorrectedMoment2[i], vHat, `${path}.biasCorrection2`);
    const decay = -experiment.learningRate * selectedParameter.weightDecay * before, adaptive = -experiment.learningRate * mHat / (Math.sqrt(vHat) + experiment.epsilon);
    equalNumber(selectedParameter.decayDelta[i], decay, `${path}.decay`); equalNumber(selectedParameter.adaptiveDelta[i], adaptive, `${path}.adaptive`);
    equalNumber(selectedParameter.after[i], before + decay + adaptive, `${path}.adamw`);
    equalNumber(selectedParameter.reconstructedAfter[i], before + decay + adaptive, `${path}.reconstruction`);
    equalNumber(selectedParameter.delta[i], selectedParameter.after[i] - before, `${path}.delta`);
  });
  const v = record(s.verification, "step.verification");
  if (v.sourceUnchanged !== true) invalid("step.verification.sourceUnchanged");
  const verification = {
    sourceUnchanged: true, maskedLogitGradientMax: errorBound(v.maskedLogitGradientMax, "step.verification.maskedLogitGradientMax"), logitGradientFormulaMaxError: errorBound(v.logitGradientFormulaMaxError, "step.verification.logitGradientFormulaMaxError"), clipMaxError: errorBound(v.clipMaxError, "step.verification.clipMaxError"), adamwMaxError: errorBound(v.adamwMaxError, "step.verification.adamwMaxError"), parameterDeltaMaxError: errorBound(v.parameterDeltaMaxError, "step.verification.parameterDeltaMaxError"), historyContinuityMaxError: errorBound(v.historyContinuityMaxError, "step.verification.historyContinuityMaxError"),
  };
  return {
    schemaVersion: 2, source: enumeration(r.source, "source", ["live-training", "recorded-snapshot"]), capturedAt: timestamp(r.capturedAt, "capturedAt"), request, model, experiment,
    example: { question, answer, prompt, vocabulary, inputIds, labels, supervisedTokens, selectedTokenIndex, positions }, history, outcomes: parseOutcomes(r.outcomes, vocabulary, promptLength, model.contextLength, labels, history),
    step: { index, loss, gradients, parameters, selectedParameter, optimizer, verification }, notes: array(r.notes, "notes", string),
  };
}

export function isTrainingTraceAbort(error: unknown): boolean { return error instanceof Error && error.name === "AbortError"; }
function sameRequest(a: TrainingTraceRequest, b: TrainingTraceRequest): boolean {
  return a.modelId === b.modelId && a.question === b.question && a.answer === b.answer && a.steps === b.steps && a.inspectStep === b.inspectStep && a.learningRate === b.learningRate && a.weightDecay === b.weightDecay && a.clipNorm === b.clipNorm && a.seed === b.seed && a.parameterName === b.parameterName && a.parameterRow === b.parameterRow && a.tokenIndex === b.tokenIndex;
}
async function read(path: string, init: RequestInit, timeout: number): Promise<unknown> {
  const controller = new AbortController(), external = init.signal;
  let timedOut = false;
  const abort = () => controller.abort();
  if (external?.aborted) throw new DOMException("计算已取消。", "AbortError");
  external?.addEventListener("abort", abort, { once: true });
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, timeout);
  try {
    let response: Response;
    try { response = await fetch(path, { ...init, signal: controller.signal }); }
    catch (error) {
      if (external?.aborted || isTrainingTraceAbort(error)) throw error;
      throw new TrainingTraceApiError("无法连接训练计算服务。", "network");
    }
    let value: unknown;
    try { value = await response.json(); }
    catch (error) {
      if (external?.aborted || isTrainingTraceAbort(error)) throw error;
      throw new TrainingTraceApiError(response.ok ? "训练计算服务返回了无效 JSON。" : `训练计算失败（HTTP ${response.status}）。`, response.ok ? "invalid-data" : "http", response.status);
    }
    if (!response.ok) throw new TrainingTraceApiError(isRecord(value) && typeof value.error === "string" ? value.error : `训练计算失败（HTTP ${response.status}）。`, "http", response.status);
    return value;
  } catch (error) {
    if (external?.aborted) throw new DOMException("计算已取消。", "AbortError");
    if (timedOut) throw new TrainingTraceApiError("训练计算超过 60 秒，请稍后重试。", "network");
    throw error;
  } finally { clearTimeout(timer); external?.removeEventListener("abort", abort); }
}
function waitForRetry(delay: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new DOMException("计算已取消。", "AbortError"));
  return new Promise((resolve, reject) => {
    const abort = () => { clearTimeout(timer); signal?.removeEventListener("abort", abort); reject(new DOMException("计算已取消。", "AbortError")); };
    const timer = setTimeout(() => { signal?.removeEventListener("abort", abort); resolve(); }, delay);
    signal?.addEventListener("abort", abort, { once: true });
  });
}
async function readLive(request: TrainingTraceRequest, signal?: AbortSignal): Promise<unknown> {
  const delays = [300, 600, 1_200, 2_400];
  for (let attempt = 0; ; attempt++) {
    try { return await read("/api/training-trace", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(request), signal }, 60_000); }
    catch (error) {
      if (signal?.aborted || isTrainingTraceAbort(error)) throw error;
      if (!(error instanceof TrainingTraceApiError) || error.code !== "http" || error.status !== 409 || attempt >= delays.length) throw error;
      await waitForRetry(delays[attempt], signal);
    }
  }
}
/** Offline tensors belong only to the complete, identical captured default request. */
export async function fetchTrainingTrace(request: TrainingTraceRequest, signal?: AbortSignal): Promise<TrainingTrace> {
  validateTrainingTraceRequest(request);
  try {
    const data = parseTrainingTrace(await readLive(request, signal));
    if (data.source !== "live-training" || !sameRequest(data.request, request)) invalid("response.request");
    return data;
  } catch (error) {
    if (signal?.aborted || isTrainingTraceAbort(error)) throw error;
    if (!(error instanceof TrainingTraceApiError) || !["network", "http"].some((code) => code === error.code) || (error.code === "http" && ![404, 502, 503, 504].some((status) => status === error.status))) throw error;
    if (!sameRequest(request, DEFAULT_TRAINING_TRACE_REQUEST)) throw new TrainingTraceApiError(`${error.message} 更改问答、步数或检查位置需要连接本地服务；已保留上一次结果。`, "offline");
    const data = parseTrainingTrace(await read(`${import.meta.env.BASE_URL}data/training-trace.json`, { signal }, 8_000));
    if (data.source !== "recorded-snapshot" || !sameRequest(data.request, request)) invalid("snapshot.request");
    return data;
  }
}
