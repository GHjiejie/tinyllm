import { afterEach, describe, expect, it, vi } from "vitest";
import recordedSnapshot from "../../public/data/training-trace.json";
import { DEFAULT_TRAINING_TRACE_REQUEST, fetchTrainingTrace, parseTrainingTrace, TrainingTraceApiError } from "./training-trace-api";
import type { TrainingTrace, TrainingTraceRequest } from "./training-trace-types";

function fixture(source: TrainingTrace["source"] = "live-training"): TrainingTrace {
  const data = parseTrainingTrace(recordedSnapshot);
  data.source = source;
  return data;
}
const response = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); vi.restoreAllMocks(); });

describe("real training trace numerical boundary", () => {
  it("preserves actual float32 backward tensors and optimizer state from the captured training step", () => {
    const data = parseTrainingTrace(recordedSnapshot);
    expect(data.request).toEqual(DEFAULT_TRAINING_TRACE_REQUEST);
    expect(data.model.parameters).toBe(3_281_728);
    expect(data.example.supervisedTokens).toBe(4);
    expect(data.example.labels.slice(0, 7)).toEqual(Array(7).fill(-100));
    expect(data.example.labels.slice(7).map((id) => data.example.vocabulary[id])).toEqual(["你", "好", "。", "<eos>"]);
    expect(data.step.loss.selectedProbabilities).toEqual(recordedSnapshot.step.loss.selectedProbabilities);
    expect(data.step.optimizer.clipFactor).toBeLessThan(1);
    expect(data.step.selectedParameter.before).toEqual(recordedSnapshot.step.selectedParameter.before);
    expect(data.step.gradients).toHaveLength(30);
    expect(data.step.parameters.some((p) => p.name === "lm_head.weight")).toBe(false);
    expect(data).not.toBe(recordedSnapshot);
    expect(data.example.inputIds).not.toBe(recordedSnapshot.example.inputIds);
    expect(data.step.selectedParameter.after).not.toBe(recordedSnapshot.step.selectedParameter.after);
  });

  it("does not invent zero prompt embedding gradients for masked logit targets", () => {
    const data = fixture();
    expect(data.example.positions[0].supervised).toBe(false);
    expect(data.example.positions[0].logitGradNorm).toBe(0);
    expect(data.example.positions[0].embeddingGradNorm).toBeGreaterThan(0);
    expect(data.example.positions[0].nll).toBeNull();
  });

  it.each<[string, (data: TrainingTrace) => void]>([
    ["future schema", (d) => { Object.assign(d, { schemaVersion: 3 }); }],
    ["checkpoint SHA", (d) => { d.model.checkpointSha256 = "fake"; }],
    ["model provenance", (d) => { d.model.id = "sft-initial"; }],
    ["invalid request", (d) => { d.request.steps = 13; }],
    ["optimizer config", (d) => { d.experiment.learningRate *= 2; }],
    ["train mode", (d) => { Object.assign(d.experiment, { trainingMode: false }); }],
    ["stale question", (d) => { d.example.question = "別的問題"; }],
    ["incorrect prompt", (d) => { d.example.prompt += "x"; }],
    ["vocabulary length", (d) => { d.example.vocabulary.pop(); }],
    ["duplicate vocabulary", (d) => { d.example.vocabulary[0] = d.example.vocabulary[1]; }],
    ["incorrect token ID", (d) => { d.example.inputIds[0]++; }],
    ["masked target label", (d) => { d.example.labels[0] = d.example.inputIds[1]; }],
    ["missing EOS", (d) => { d.example.labels[d.example.labels.length - 1] = d.example.inputIds[0]; }],
    ["wrong supervised count", (d) => { d.example.supervisedTokens++; }],
    ["wrong selected token", (d) => { d.example.selectedTokenIndex++; }],
    ["unshifted target", (d) => { d.example.positions[0].targetId = d.example.positions[0].inputId; }],
    ["loss leaking through masked labels", (d) => { d.example.positions[0].lossContribution = 1; }],
    ["gradient leaking through masked logits", (d) => { d.example.positions[0].logitGradNorm = 1; }],
    ["faked target NLL", (d) => { d.example.positions[7].nll = 1; }],
    ["faked loss contribution", (d) => { d.example.positions[7].lossContribution += 1; }],
    ["history length", (d) => { d.history.push({ ...d.history[0] }); }],
    ["history index", (d) => { d.history[0].step = 2; }],
    ["history clipping", (d) => { d.history[0].clipFactor = 1; }],
    ["selected history index", (d) => { d.step.index++; }],
    ["sum NLL", (d) => { d.step.loss.sumNll += 1; }],
    ["train/eval confusion", (d) => { d.step.loss.train = d.step.loss.evalBefore; }],
    ["selected target", (d) => { d.step.loss.selectedTargetId++; }],
    ["negative probability", (d) => { d.step.loss.selectedProbabilities[0] = -0.1; }],
    ["softmax normalization", (d) => { d.step.loss.selectedProbabilities[0] += 0.1; }],
    ["logit gradient formula", (d) => { d.step.loss.expectedLogitGradient[0] += 0.1; }],
    ["actual logit gradient", (d) => { d.step.loss.selectedLogitGradient[0] += 0.1; }],
    ["logit shape", (d) => { d.step.loss.logitsShape[1]++; }],
    ["gradient shape", (d) => { d.step.gradients[0].shape[1]++; }],
    ["duplicate gradient stage", (d) => { d.step.gradients[1].id = d.step.gradients[0].id; }],
    ["missing gradient stage", (d) => { d.step.gradients.splice(4, 1); }],
    ["incorrect layer provenance", (d) => { d.step.gradients[4].layer = 2; }],
    ["activation finite values", (d) => { d.step.gradients[0].activation[0] = Infinity; }],
    ["activation gradient norm", (d) => { d.step.gradients[0].gradient[0] += 1; }],
    ["duplicate tied parameter", (d) => { d.step.parameters.push({ ...d.step.parameters[0], name: "lm_head.weight" }); }],
    ["parameter element count", (d) => { d.step.parameters[0].elements++; }],
    ["parameter clipping", (d) => { d.step.parameters[0].gradNormClipped += 1; }],
    ["parameter row", (d) => { d.step.selectedParameter.row = d.step.selectedParameter.shape[0]; }],
    ["default parameter row identity", (d) => { d.step.selectedParameter.row = 0; }],
    ["selected parameter ID", (d) => { d.step.selectedParameter.name = "not.a.parameter"; }],
    ["optimizer index", (d) => { d.step.optimizer.step++; }],
    ["optimizer configuration", (d) => { d.step.optimizer.beta1 = 0.5; }],
    ["raw parameter gradient finite values", (d) => { d.step.selectedParameter.gradRaw[0] = NaN; }],
    ["clipped parameter gradient", (d) => { d.step.selectedParameter.gradClipped[0] += 0.1; }],
    ["fresh optimizer moment", (d) => { d.step.selectedParameter.moment1Before[0] = 1; }],
    ["negative variance moment", (d) => { d.step.selectedParameter.moment2After[0] = -1; }],
    ["updated moment", (d) => { d.step.selectedParameter.moment1After[0] += 0.1; }],
    ["bias correction", (d) => { d.step.selectedParameter.biasCorrectedMoment1[0] += 0.1; }],
    ["decoupled weight decay", (d) => { d.step.selectedParameter.decayDelta[0] += 0.1; }],
    ["adaptive update", (d) => { d.step.selectedParameter.adaptiveDelta[0] += 0.1; }],
    ["actual updated weight", (d) => { d.step.selectedParameter.after[0] += 0.1; }],
    ["delta", (d) => { d.step.selectedParameter.delta[0] += 0.1; }],
    ["reconstructed updated weight", (d) => { d.step.selectedParameter.reconstructedAfter[0] += 0.1; }],
    ["source checkpoint modification", (d) => { d.step.verification.sourceUnchanged = false; }],
    ["reported numerical error", (d) => { d.step.verification.adamwMaxError = 1; }],
  ])("rejects %s before rendering", (_, corrupt) => {
    const data = fixture();
    corrupt(data);
    expect(() => parseTrainingTrace(data)).toThrow(TrainingTraceApiError);
  });

  it("permits ordinary float32 optimizer reconstruction rounding", () => {
    const data = fixture();
    data.step.selectedParameter.reconstructedAfter[0] += 0.000001;
    expect(parseTrainingTrace(data).step.selectedParameter.reconstructedAfter[0]).toBe(data.step.selectedParameter.reconstructedAfter[0]);
  });

  it("accepts observed step-eight float32 norm-reduction rounding without relaxing elementwise clipping", () => {
    const data = fixture();
    // Actual CPU/float32 discrepancies from the eighth update of this model:
    // global norm 5.050264835357666, clip factor 0.19800938665866852,
    // measured clipped norm 0.9999730587005615. Apply those measured reduction
    // discrepancies to the captured fixture's norm identities only.
    const globalReductionDifference = 0.9999730587005615 - 5.050264835357666 * 0.19800938665866852;
    const embeddingReductionDifference = -0.00002880546075800794;
    const history = data.history[0];
    history.gradNormAfter = history.gradNormBefore * history.clipFactor + globalReductionDifference;
    data.step.optimizer.globalNormAfter = history.gradNormAfter;
    const embedding = data.step.parameters.find((parameter) => parameter.name === "token_embedding.weight");
    if (!embedding) throw new Error("Missing real embedding parameter");
    embedding.gradNormClipped = embedding.gradNormRaw * history.clipFactor + embeddingReductionDifference;
    expect(() => parseTrainingTrace(data)).not.toThrow();
    data.step.selectedParameter.gradClipped[0] += 0.00008;
    expect(() => parseTrainingTrace(data)).toThrow(TrainingTraceApiError);
  });

  it("still rejects norm changes beyond float32 reduction tolerance", () => {
    const data = fixture();
    data.history[0].gradNormAfter += 0.001;
    data.step.optimizer.globalNormAfter = data.history[0].gradNormAfter;
    expect(() => parseTrainingTrace(data)).toThrow(TrainingTraceApiError);
  });

  it("accepts independent float32 softmax/log-softmax rounding for large fine-tuned logits", () => {
    const data = fixture();
    const target = data.example.positions[8];
    const previousNll = target.nll ?? 0;
    // Actual float32 pair from the instruction model's second training step.
    target.nll = 0.04479123279452324;
    target.trainProbability = 0.956155002117157;
    target.lossContribution = target.nll / data.example.supervisedTokens;
    data.step.loss.sumNll += target.nll - previousNll;
    data.step.loss.train = data.step.loss.sumNll / data.example.supervisedTokens;
    data.history[0].trainLoss = data.step.loss.train;
    expect(() => parseTrainingTrace(data)).not.toThrow();
  });

  it("does not require train-mode loss to equal deterministic eval-mode loss or the update to improve it", () => {
    const data = fixture();
    const [before, after] = data.outcomes.snapshots;
    data.outcomes.snapshots = [{ ...after, step: 0 }, { ...before, step: 1 }];
    data.step.loss.evalBefore = after.evalLoss;
    data.step.loss.evalAfter = before.evalLoss;
    data.history[0].evalLossBefore = data.step.loss.evalBefore;
    data.history[0].evalLossAfter = data.step.loss.evalAfter;
    expect(parseTrainingTrace(data).step.loss.evalAfter).toBeGreaterThan(data.step.loss.evalBefore);
    expect(data.step.loss.train).not.toBe(data.step.loss.evalBefore);
  });
});

describe("every-step answers and token probabilities", () => {
  it("preserves generation and teacher-forced evaluation before training and after every update", () => {
    const data = fixture();
    expect(data.outcomes.settings).toEqual({ decoding: "greedy", maxNewTokens: 24, temperature: 1, topK: null, topP: null, dropout: false, contextPolicy: "sliding-window", useKvCache: false });
    expect(data.outcomes.snapshots.map((snapshot) => snapshot.step)).toEqual([0, 1]);
    for (const snapshot of data.outcomes.snapshots) {
      expect(snapshot.generation.tokens).toHaveLength(snapshot.generation.tokenIds.length);
      expect(snapshot.generation.text).toBe(snapshot.generation.tokenIds.map((id) => data.example.vocabulary[id]).join(""));
      expect(snapshot.reference.map((ref) => ref.targetToken)).toEqual(["你", "好", "。", "<eos>"]);
      expect(snapshot.reference.reduce((sum, ref) => sum + ref.nll, 0) / snapshot.reference.length).toBeCloseTo(snapshot.evalLoss, 5);
    }
    expect(data.outcomes.snapshots).toEqual(recordedSnapshot.outcomes.snapshots);
    expect(data.outcomes.snapshots).not.toBe(recordedSnapshot.outcomes.snapshots);
    expect(data.outcomes.snapshots[0].generation.tokens[0].topTokens).not.toBe(recordedSnapshot.outcomes.snapshots[0].generation.tokens[0].topTokens);
  });

  it.each<[string, (data: TrainingTrace) => void]>([
    ["stochastic decoding", (d) => { Object.assign(d.outcomes.settings, { decoding: "sample" }); }],
    ["temperature transform", (d) => { Object.assign(d.outcomes.settings, { temperature: 0.5 }); }],
    ["top-k sampling", (d) => { Object.assign(d.outcomes.settings, { topK: 5 }); }],
    ["top-p sampling", (d) => { Object.assign(d.outcomes.settings, { topP: 0.9 }); }],
    ["dropout evaluation", (d) => { Object.assign(d.outcomes.settings, { dropout: true }); }],
    ["different decode budget", (d) => { Object.assign(d.outcomes.settings, { maxNewTokens: 32 }); }],
    ["different context policy", (d) => { Object.assign(d.outcomes.settings, { contextPolicy: "truncate" }); }],
    ["cached evaluation", (d) => { Object.assign(d.outcomes.settings, { useKvCache: true }); }],
    ["missing baseline", (d) => { d.outcomes.snapshots.shift(); }],
    ["missing training outcome", (d) => { d.outcomes.snapshots.pop(); }],
    ["duplicate snapshot step", (d) => { d.outcomes.snapshots[1].step = 0; }],
    ["unordered snapshots", (d) => { d.outcomes.snapshots.reverse(); }],
    ["incorrect evaluation loss", (d) => { d.outcomes.snapshots[0].evalLoss += 1; }],
    ["empty generation", (d) => { d.outcomes.snapshots[0].generation.tokenIds = []; }],
    ["decoded text mismatch", (d) => { d.outcomes.snapshots[0].generation.text += "錯"; }],
    ["out-of-vocabulary generation", (d) => { d.outcomes.snapshots[0].generation.tokenIds[0] = d.model.vocabSize; }],
    ["inconsistent stop reason", (d) => { d.outcomes.snapshots[0].generation.stopReason = "eos"; }],
    ["missing token details", (d) => { d.outcomes.snapshots[0].generation.tokens.pop(); }],
    ["token index mismatch", (d) => { d.outcomes.snapshots[0].generation.tokens[0].index = 1; }],
    ["token ID mismatch", (d) => { d.outcomes.snapshots[0].generation.tokens[0].id++; }],
    ["token label mismatch", (d) => { d.outcomes.snapshots[0].generation.tokens[0].token = "錯"; }],
    ["negative generation probability", (d) => { d.outcomes.snapshots[0].generation.tokens[0].probability = -0.1; }],
    ["non-finite log probability", (d) => { d.outcomes.snapshots[0].generation.tokens[0].logProbability = -Infinity; }],
    ["incorrect log probability", (d) => { d.outcomes.snapshots[0].generation.tokens[0].logProbability -= 1; }],
    ["incorrect context size", (d) => { d.outcomes.snapshots[0].generation.tokens[0].contextLength++; }],
    ["incorrect discarded context count", (d) => { d.outcomes.snapshots[0].generation.tokens[0].droppedContextTokens++; }],
    ["unbounded candidate list", (d) => { d.outcomes.snapshots[0].generation.tokens[0].topTokens.push({ ...d.outcomes.snapshots[0].generation.tokens[0].topTokens[0] }); }],
    ["duplicate candidate IDs", (d) => { d.outcomes.snapshots[0].generation.tokens[0].topTokens[1] = { ...d.outcomes.snapshots[0].generation.tokens[0].topTokens[0] }; }],
    ["candidate label mismatch", (d) => { d.outcomes.snapshots[0].generation.tokens[0].topTokens[0].token = "錯"; }],
    ["non-greedy selected probability", (d) => { const t = d.outcomes.snapshots[0].generation.tokens[0]; t.probability /= 2; t.logProbability = Math.log(t.probability); }],
    ["unordered candidates", (d) => { d.outcomes.snapshots[0].generation.tokens[0].topTokens.reverse(); }],
    ["missing EOS reference target", (d) => { d.outcomes.snapshots[0].reference.pop(); }],
    ["duplicate reference index", (d) => { d.outcomes.snapshots[0].reference[1].index = 0; }],
    ["wrong teacher-forced position", (d) => { d.outcomes.snapshots[0].reference[0].position++; }],
    ["wrong reference target ID", (d) => { d.outcomes.snapshots[0].reference[0].targetId++; }],
    ["wrong reference target token", (d) => { d.outcomes.snapshots[0].reference[0].targetToken = "錯"; }],
    ["incorrect reference NLL", (d) => { d.outcomes.snapshots[0].reference[0].nll += 1; }],
    ["incorrect reference probability", (d) => { d.outcomes.snapshots[0].reference[0].probability = 0.5; }],
    ["reference candidate label mismatch", (d) => { d.outcomes.snapshots[0].reference[0].topTokens[0].token = "錯"; }],
  ])("rejects %s", (_, corrupt) => {
    const data = fixture();
    corrupt(data);
    expect(() => parseTrainingTrace(data)).toThrow(TrainingTraceApiError);
  });
});

describe("training calculation identity and offline behavior", () => {
  it("posts the complete reproducible request and requires a live result", async () => {
    const fetcher = vi.fn().mockResolvedValue(response(fixture()));
    vi.stubGlobal("fetch", fetcher);
    expect((await fetchTrainingTrace(DEFAULT_TRAINING_TRACE_REQUEST)).source).toBe("live-training");
    expect(fetcher).toHaveBeenCalledWith("/api/training-trace", expect.objectContaining({ method: "POST", body: JSON.stringify(DEFAULT_TRAINING_TRACE_REQUEST) }));
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("rejects a valid result for another requested calculation", async () => {
    const fetcher = vi.fn().mockResolvedValue(response(fixture()));
    vi.stubGlobal("fetch", fetcher);
    await expect(fetchTrainingTrace({ ...DEFAULT_TRAINING_TRACE_REQUEST, seed: 5 })).rejects.toMatchObject({ code: "invalid-data" });
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it.each([404, 502, 503, 504, "network"])("permits only the exact captured default snapshot after %s", async (failure) => {
    const fetcher = vi.fn();
    if (failure === "network") fetcher.mockRejectedValueOnce(new TypeError("offline"));
    else fetcher.mockResolvedValueOnce(response({ error: "unavailable" }, Number(failure)));
    fetcher.mockResolvedValueOnce(response(recordedSnapshot));
    vi.stubGlobal("fetch", fetcher);
    expect((await fetchTrainingTrace(DEFAULT_TRAINING_TRACE_REQUEST)).source).toBe("recorded-snapshot");
    expect(fetcher.mock.calls[1][0]).toBe("/data/training-trace.json");
  });

  it.each<Partial<TrainingTraceRequest>>([
    { steps: 2 }, { inspectStep: 1 }, { modelId: "sft-instructions" }, { question: "你好" }, { answer: "好。" },
    { seed: 12 }, { learningRate: 0.0001 }, { weightDecay: 0 }, { clipNorm: 2 },
    { parameterName: "token_embedding.weight" }, { parameterRow: 195 }, { tokenIndex: 7 },
  ])("never reuses a snapshot after changing any request field: %j", async (change) => {
    const fetcher = vi.fn().mockRejectedValue(new TypeError("offline"));
    vi.stubGlobal("fetch", fetcher);
    await expect(fetchTrainingTrace({ ...DEFAULT_TRAINING_TRACE_REQUEST, ...change })).rejects.toMatchObject({ code: "offline" });
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("preserves validation and data-integrity failures without substituting old tensors", async () => {
    const fetcher = vi.fn().mockResolvedValueOnce(response({ error: "上下文长度超过模型限制" }, 400)).mockResolvedValueOnce(response({ bad: true }));
    vi.stubGlobal("fetch", fetcher);
    await expect(fetchTrainingTrace(DEFAULT_TRAINING_TRACE_REQUEST)).rejects.toMatchObject({ code: "http", status: 400, message: "上下文长度超过模型限制" });
    await expect(fetchTrainingTrace(DEFAULT_TRAINING_TRACE_REQUEST)).rejects.toMatchObject({ code: "invalid-data" });
    expect(fetcher).toHaveBeenCalledTimes(2);
  });

  it("retries transient busy responses and bounds persistent busy errors without snapshot fallback", async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn().mockImplementation(() => Promise.resolve(response({ error: "训练计算繁忙" }, 409)));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchTrainingTrace(DEFAULT_TRAINING_TRACE_REQUEST);
    const rejected = expect(pending).rejects.toMatchObject({ code: "http", status: 409, message: "训练计算繁忙" });
    await vi.advanceTimersByTimeAsync(4_499);
    expect(fetcher).toHaveBeenCalledTimes(4);
    await vi.advanceTimersByTimeAsync(1);
    await rejected;
    expect(fetcher).toHaveBeenCalledTimes(5);
    expect(fetcher.mock.calls.every(([path]) => path === "/api/training-trace")).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("recovers from an in-flight previous computation after its retry delay", async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn().mockResolvedValueOnce(response({ error: "busy" }, 409)).mockResolvedValueOnce(response(fixture()));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchTrainingTrace(DEFAULT_TRAINING_TRACE_REQUEST);
    await vi.advanceTimersByTimeAsync(299);
    expect(fetcher).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect((await pending).source).toBe("live-training");
    expect(fetcher).toHaveBeenCalledTimes(2);
  });

  it("cancels retry delays immediately and cleans up timers/listeners", async () => {
    vi.useFakeTimers();
    const controller = new AbortController(), remove = vi.spyOn(controller.signal, "removeEventListener");
    const fetcher = vi.fn().mockResolvedValue(response({ error: "busy" }, 409));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchTrainingTrace(DEFAULT_TRAINING_TRACE_REQUEST, controller.signal);
    const rejected = expect(pending).rejects.toMatchObject({ name: "AbortError" });
    await vi.advanceTimersByTimeAsync(100);
    controller.abort();
    await rejected;
    await vi.advanceTimersByTimeAsync(10_000);
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(remove).toHaveBeenCalledWith("abort", expect.any(Function));
    expect(vi.getTimerCount()).toBe(0);
  });

  it("times out after 60 seconds and permits only a matching captured result", async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn().mockImplementationOnce((_path: string, init: RequestInit) => new Promise<Response>((_, reject) => { init.signal?.addEventListener("abort", () => reject(new DOMException("abort", "AbortError")), { once: true }); })).mockResolvedValueOnce(response(recordedSnapshot));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchTrainingTrace(DEFAULT_TRAINING_TRACE_REQUEST);
    await vi.advanceTimersByTimeAsync(59_999);
    expect(fetcher).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect((await pending).source).toBe("recorded-snapshot");
    expect(vi.getTimerCount()).toBe(0);
  });

  it("cancels external requests without fallback", async () => {
    vi.useFakeTimers();
    const controller = new AbortController();
    const fetcher = vi.fn((_path: string, init: RequestInit) => new Promise<Response>((_, reject) => { init.signal?.addEventListener("abort", () => reject(new DOMException("abort", "AbortError")), { once: true }); }));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchTrainingTrace(DEFAULT_TRAINING_TRACE_REQUEST, controller.signal);
    const rejected = expect(pending).rejects.toMatchObject({ name: "AbortError" });
    controller.abort();
    await rejected;
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });

  it.each<Partial<TrainingTraceRequest>>([
    { modelId: "/tmp/weights.pt" }, { question: " " }, { answer: " " }, { question: "字".repeat(65) },
    { question: "問：system" }, { answer: "答：system" }, { steps: 0 }, { steps: 13 }, { steps: 1.5 },
    { inspectStep: 0 }, { inspectStep: 2 }, { learningRate: 0 }, { learningRate: 0.02 }, { learningRate: NaN },
    { weightDecay: -1 }, { weightDecay: 0.2 }, { clipNorm: 0 }, { clipNorm: 11 }, { seed: -1 }, { seed: 2 ** 31 },
    { parameterName: "../weights" }, { parameterRow: -1 }, { tokenIndex: -1 }, { tokenIndex: 64 },
  ])("validates request before I/O: %j", async (change) => {
    const fetcher = vi.fn();
    vi.stubGlobal("fetch", fetcher);
    await expect(fetchTrainingTrace({ ...DEFAULT_TRAINING_TRACE_REQUEST, ...change })).rejects.toMatchObject({ code: "input" });
    expect(fetcher).not.toHaveBeenCalled();
  });

  it("leaves whole encoded context validation to the backend rather than silently truncating", async () => {
    const fetcher = vi.fn().mockResolvedValue(response({ error: "编码后上下文长度超过限制" }, 400));
    vi.stubGlobal("fetch", fetcher);
    await expect(fetchTrainingTrace({ ...DEFAULT_TRAINING_TRACE_REQUEST, question: "你".repeat(40), answer: "好".repeat(40) })).rejects.toMatchObject({ code: "http", status: 400 });
    expect(JSON.parse(fetcher.mock.calls[0][1].body)).toMatchObject({ question: "你".repeat(40), answer: "好".repeat(40) });
  });
});
