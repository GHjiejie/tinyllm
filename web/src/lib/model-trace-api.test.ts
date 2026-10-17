import { afterEach, describe, expect, it, vi } from "vitest";
import recordedSnapshot from "../../public/data/model-trace.json";
import { DEFAULT_TRACE_REQUEST, fetchModelTrace, ModelTraceApiError, parseModelTrace } from "./model-trace-api";
import type { ModelTrace } from "./model-trace-types";

function fixture(source: ModelTrace["source"] = "live-checkpoint"): ModelTrace {
  const data = parseModelTrace(recordedSnapshot);
  data.source = source;
  return data;
}
const response = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); vi.restoreAllMocks(); });

describe("checkpoint trace numerical boundary", () => {
  it("validates real embedding lookups, residuals and attention probabilities without normalizing them", () => {
    const data = parseModelTrace(recordedSnapshot);
    expect(data.source).toBe("recorded-snapshot");
    expect(data.input.ids).toHaveLength(8);
    expect(data.layers).toHaveLength(4);
    expect(data.model.config.dModel).toBe(256);
    expect(data.model.config.dFf).toBe(528);
    expect(data.layers[0].query.some((number) => number < 0)).toBe(true);
    expect(data.output.nextTopK.reduce((sum, prediction) => sum + prediction.probability, 0)).toBeLessThan(1);
    expect(data.output.nextTopK).toEqual(recordedSnapshot.output.nextTopK);
    expect(data).not.toBe(recordedSnapshot);
    expect(data.embedding.tokenVectors).not.toBe(recordedSnapshot.embedding.tokenVectors);
  });

  it.each<[string, (data: ModelTrace) => void]>([
    ["invalid version", (data) => { Object.assign(data, { schemaVersion: 2 }); }],
    ["unknown model", (data) => { data.model.id = "arbitrary-path"; }],
    ["invalid checkpoint provenance", (data) => { data.model.checkpointSha256 = "not-a-hash"; }],
    ["wrong head dimension", (data) => { data.model.config.headDim++; }],
    ["wrong layer count", (data) => { data.layers.pop(); }],
    ["wrong selected token", (data) => { data.input.selectedTokenIndex = data.input.ids.length; }],
    ["out-of-vocabulary ID", (data) => { data.input.ids[2] = data.model.config.vocabSize; }],
    ["mismatched token ID", (data) => { data.input.tokens[2].id++; }],
    ["fake input text", (data) => { data.input.text = "另一段话"; }],
    ["source label corruption", (data) => { data.input.tokens[2].source = "template"; }],
    ["unknown-token label corruption", (data) => { data.input.tokens[2].unknown = true; }],
    ["missing batch dimension", (data) => { data.embedding.shape = [data.input.ids.length, data.model.config.dModel]; }],
    ["wrong embedding dimension", (data) => { data.embedding.tokenVectors[0].pop(); }],
    ["non-finite vector", (data) => { data.layers[0].mlpActivated[0] = Number.NaN; }],
    ["fake embedding sum", (data) => { data.embedding.combinedVectors[0][0] += 1; }],
    ["fake residual", (data) => { data.layers[1].afterAttention[0] += 1; }],
    ["broken layer chain", (data) => { data.layers[1].input[0] += 1; data.layers[1].afterAttention[0] += 1; data.layers[1].output[0] += 1; }],
    ["negative attention weight", (data) => { data.layers[0].attentionWeights[0][0] = -0.1; }],
    ["fake attention normalization", (data) => { data.layers[0].attentionWeights[0][0] += 0.1; }],
    ["score and softmax disagreement", (data) => { data.layers[0].attentionScores[0][0] = 100; }],
    ["unmasked missing score", (data) => { data.layers[0].attentionScores[0][0] = null; }],
    ["fake query score", (data) => { data.layers[0].query[0] += 100; }],
    ["invalid probability sum", (data) => { data.output.probabilitySum = 0.8; }],
    ["negative prediction probability", (data) => { data.output.nextTopK[0].probability = -0.1; }],
    ["duplicated top token", (data) => { data.output.nextTopK[1].id = data.output.nextTopK[0].id; }],
    ["fake next-position logits", (data) => { data.output.nextTopK[0].logit += 1; }],
    ["misstated logits shape", (data) => { data.output.logitsShape[1]++; }],
    ["reported numerical failure", (data) => { data.verification.logitsMaxError = 0.1; }],
    ["changed model", (data) => { data.verification.modelUnchanged = false; }],
  ])("rejects %s before rendering", (_, corrupt) => {
    const data = fixture();
    corrupt(data);
    expect(() => parseModelTrace(data)).toThrow(ModelTraceApiError);
  });

  it("rejects future attention leakage even when the visible weights still sum to one", () => {
    const data = fixture();
    data.input.selectedTokenIndex = 0;
    data.layers.forEach((layer, index) => {
      layer.input = index === 0 ? [...data.embedding.combinedVectors[0]] : [...data.layers[index - 1].output];
      layer.afterAttention = layer.input.map((value, index) => value + layer.attentionOutput[index]);
      layer.output = layer.afterAttention.map((value, index) => value + layer.mlpOutput[index]);
      layer.query.fill(0); layer.key.fill(0);
      layer.attentionScores = Array.from({ length: data.model.config.nHeads }, () => data.input.ids.map((_, index) => index === 0 ? 0 : null));
      layer.attentionWeights = Array.from({ length: data.model.config.nHeads }, () => data.input.ids.map((_, index) => index === 0 ? 1 : 0));
    });
    expect(() => parseModelTrace(data)).not.toThrow();
    data.layers[0].attentionWeights[0][0] = 0.5;
    data.layers[0].attentionWeights[0][1] = 0.5;
    expect(() => parseModelTrace(data)).toThrow();
    data.layers[0].attentionWeights[0][0] = 1;
    data.layers[0].attentionWeights[0][1] = 0;
    data.layers[0].attentionScores[0][1] = 0;
    expect(() => parseModelTrace(data)).toThrow();
  });

  it("allows float32 probability-sum rounding above one", () => {
    const data = fixture();
    data.output.probabilitySum = 1.000000119;
    expect(parseModelTrace(data).output.probabilitySum).toBe(1.000000119);
  });
});

describe("trace request identity and offline behavior", () => {
  it("posts the exact model, input, mode and selected index and requires a live response", async () => {
    const fetcher = vi.fn().mockResolvedValue(response(fixture()));
    vi.stubGlobal("fetch", fetcher);
    const data = await fetchModelTrace(DEFAULT_TRACE_REQUEST);
    expect(data.source).toBe("live-checkpoint");
    expect(fetcher).toHaveBeenCalledWith("/api/model-trace", expect.objectContaining({ method: "POST", body: JSON.stringify(DEFAULT_TRACE_REQUEST) }));
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("rejects valid data for a different input or selected token and never hides it behind a snapshot", async () => {
    const fetcher = vi.fn().mockResolvedValue(response(fixture()));
    vi.stubGlobal("fetch", fetcher);
    await expect(fetchModelTrace({ ...DEFAULT_TRACE_REQUEST, text: "再見。" })).rejects.toMatchObject({ code: "invalid-data" });
    await expect(fetchModelTrace({ ...DEFAULT_TRACE_REQUEST, tokenIndex: 0 })).rejects.toMatchObject({ code: "invalid-data" });
    expect(fetcher).toHaveBeenCalledTimes(2);
  });

  it.each(["404", "network"])("uses the honest default snapshot after %s", async (failure) => {
    const fetcher = vi.fn();
    if (failure === "404") fetcher.mockResolvedValueOnce(response({ error: "route unavailable" }, 404));
    else fetcher.mockRejectedValueOnce(new TypeError("offline"));
    fetcher.mockResolvedValueOnce(response(recordedSnapshot));
    vi.stubGlobal("fetch", fetcher);
    expect((await fetchModelTrace(DEFAULT_TRACE_REQUEST)).source).toBe("recorded-snapshot");
    expect(fetcher.mock.calls[1][0]).toBe("/data/model-trace.json");
  });

  it("accepts an explicitly selected last token for the identical default snapshot", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValueOnce(new TypeError("offline")).mockResolvedValueOnce(response(recordedSnapshot)));
    expect((await fetchModelTrace({ ...DEFAULT_TRACE_REQUEST, tokenIndex: recordedSnapshot.input.selectedTokenIndex })).source).toBe("recorded-snapshot");
  });

  it.each([
    { ...DEFAULT_TRACE_REQUEST, text: "你好" },
    { ...DEFAULT_TRACE_REQUEST, mode: "text" as const },
    { ...DEFAULT_TRACE_REQUEST, modelId: "pretrain" },
  ])("never presents the default snapshot as another requested calculation: %j", async (request) => {
    const fetcher = vi.fn().mockRejectedValue(new TypeError("offline"));
    vi.stubGlobal("fetch", fetcher);
    await expect(fetchModelTrace(request)).rejects.toMatchObject({ code: "offline" });
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("rejects another token position when only the last-token snapshot exists", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValueOnce(new TypeError("offline")).mockResolvedValueOnce(response(recordedSnapshot)));
    await expect(fetchModelTrace({ ...DEFAULT_TRACE_REQUEST, tokenIndex: 0 })).rejects.toMatchObject({ code: "offline", message: expect.stringContaining("最后一个") });
  });

  it("preserves validation and server errors without substituting a stale snapshot", async () => {
    const fetcher = vi.fn().mockResolvedValueOnce(response({ error: "输入超过模型上下文" }, 400)).mockResolvedValueOnce(response({ bad: true }));
    vi.stubGlobal("fetch", fetcher);
    await expect(fetchModelTrace(DEFAULT_TRACE_REQUEST)).rejects.toMatchObject({ code: "http", status: 400, message: "输入超过模型上下文" });
    await expect(fetchModelTrace(DEFAULT_TRACE_REQUEST)).rejects.toMatchObject({ code: "invalid-data" });
    expect(fetcher).toHaveBeenCalledTimes(2);
  });

  it("waits for the server's previous calculation and recovers from temporary busy responses", async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn()
      .mockResolvedValueOnce(response({ error: "正在处理其他请求" }, 409))
      .mockResolvedValueOnce(response({ error: "正在处理其他请求" }, 409))
      .mockResolvedValueOnce(response(fixture()));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchModelTrace(DEFAULT_TRACE_REQUEST);
    await vi.advanceTimersByTimeAsync(299);
    expect(fetcher).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(fetcher).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(599);
    expect(fetcher).toHaveBeenCalledTimes(2);
    await vi.advanceTimersByTimeAsync(1);
    expect((await pending).source).toBe("live-checkpoint");
    expect(fetcher).toHaveBeenCalledTimes(3);
    expect(fetcher.mock.calls.every(([url]) => url === "/api/model-trace")).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("bounds busy retries to 4.5 seconds and reports a persistent busy error without snapshot fallback", async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn().mockImplementation(() => Promise.resolve(response({ error: "正在处理其他请求" }, 409)));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchModelTrace(DEFAULT_TRACE_REQUEST);
    const rejected = expect(pending).rejects.toMatchObject({ code: "http", status: 409, message: "正在处理其他请求" });
    await vi.advanceTimersByTimeAsync(4_499);
    expect(fetcher).toHaveBeenCalledTimes(4);
    await vi.advanceTimersByTimeAsync(1);
    await rejected;
    expect(fetcher).toHaveBeenCalledTimes(5);
    expect(fetcher.mock.calls.every(([url]) => url === "/api/model-trace")).toBe(true);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("immediately cancels the busy retry delay and cleans its timer and listener", async () => {
    vi.useFakeTimers();
    const controller = new AbortController();
    const remove = vi.spyOn(controller.signal, "removeEventListener");
    const fetcher = vi.fn().mockResolvedValue(response({ error: "正在处理其他请求" }, 409));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchModelTrace(DEFAULT_TRACE_REQUEST, controller.signal);
    const rejected = expect(pending).rejects.toMatchObject({ name: "AbortError" });
    await vi.advanceTimersByTimeAsync(100);
    expect(vi.getTimerCount()).toBe(1);
    controller.abort();
    await rejected;
    expect(vi.getTimerCount()).toBe(0);
    expect(remove).toHaveBeenCalledWith("abort", expect.any(Function));
    await vi.advanceTimersByTimeAsync(10_000);
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("aborts a 60-second calculation, then permits only the matching snapshot", async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn()
      .mockImplementationOnce((_path: string, options: RequestInit) => new Promise<Response>((_resolve, reject) => {
        options.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true });
      }))
      .mockResolvedValueOnce(response(recordedSnapshot));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchModelTrace(DEFAULT_TRACE_REQUEST);
    await vi.advanceTimersByTimeAsync(59_999);
    expect(fetcher).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect((await pending).source).toBe("recorded-snapshot");
    expect(vi.getTimerCount()).toBe(0);
  });

  it("cancels external requests without triggering offline fallback and cleans listeners", async () => {
    vi.useFakeTimers();
    const controller = new AbortController();
    const remove = vi.spyOn(controller.signal, "removeEventListener");
    const fetcher = vi.fn((_path: string, options: RequestInit) => new Promise<Response>((_resolve, reject) => {
      options.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true });
    }));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchModelTrace(DEFAULT_TRACE_REQUEST, controller.signal);
    const rejected = expect(pending).rejects.toMatchObject({ name: "AbortError" });
    controller.abort();
    await rejected;
    expect(remove).toHaveBeenCalledWith("abort", expect.any(Function));
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("validates requests before starting I/O", async () => {
    const fetcher = vi.fn();
    vi.stubGlobal("fetch", fetcher);
    for (const request of [
      { ...DEFAULT_TRACE_REQUEST, modelId: "/tmp/weights.pt" },
      { ...DEFAULT_TRACE_REQUEST, text: " " },
      { ...DEFAULT_TRACE_REQUEST, tokenIndex: -1 },
      { ...DEFAULT_TRACE_REQUEST, tokenIndex: 0.5 },
    ]) await expect(fetchModelTrace(request)).rejects.toMatchObject({ code: "input" });
    expect(fetcher).not.toHaveBeenCalled();
  });
});
