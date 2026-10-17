import { afterEach, describe, expect, it, vi } from "vitest";
import {
  chatLifecycle,
  fetchLifecycle,
  LifecycleApiError,
  parseLifecycleChatResult,
  parseLifecycleData,
} from "./lifecycle-api";
import type { LifecycleData } from "./lifecycle-types";
import recordedSnapshot from "../../public/data/lifecycle.json";

function fixture(source: LifecycleData["source"] = "local-artifacts"): LifecycleData {
  return {
    schemaVersion: 1,
    generatedAt: "2026-10-18T12:00:00Z",
    source,
    stages: [{ id: "sft", order: 3, title: "对话微调", description: "真实训练", status: "complete", facts: [{ label: "训练样本", value: "160" }], inputs: ["train.jsonl"], outputs: ["best.pt"] }],
    datasets: [{ id: "short-qa", name: "短问答", purpose: "sft", count: 160, countUnit: "conversations", unknownTokens: 0, maxLength: 64, fingerprint: "sha", sourcePath: "train.jsonl", examples: [{ id: "sample-1", input: "你好", output: "你好。" }], categories: [{ name: "问候", count: 160 }], note: "只包含训练数据", usedBy: ["sft-initial"] }],
    runs: ["sft-initial", "sft-instructions"].map((id) => ({ id, title: id, kind: "sft", parentId: "pretrain", status: "complete", step: 800, maxSteps: 800, bestStep: 600, batchSize: 8, parameters: 3281728, contextLength: 64, vocabSize: 4389, device: "mps", learningRate: 0.0001, weighting: "example", initialTrainLoss: 7.32, finalTrainLoss: 1.2, initialValidationLoss: 7.32, bestValidationLoss: 1.4, finalValidationLoss: 1.45, checkpoints: [{ kind: "best", path: "checkpoints/best.pt", step: 600, available: true }, { kind: "latest", path: "checkpoints/latest.pt", step: 800, available: true }], training: [{ step: 1, loss: 7, learningRate: 0.0001, gradientNorm: null }, { step: 800, loss: 1.2, learningRate: null, gradientNorm: 0 }], validation: [{ step: 0, loss: 7.32, tokenLoss: null, exampleLoss: 7.32, isBest: false }, { step: 600, loss: 1.4, tokenLoss: 1.2, exampleLoss: 1.4, isBest: true }], note: "选用开发集最佳模型", sourcePath: "train.jsonl" })),
    evaluation: { total: 2, previousRunId: "sft-initial", optimizedRunId: "sft-instructions", previousMatches: 0, optimizedMatches: 1, previousStops: 2, optimizedStops: 2, frozenAt: null, selectedAt: null, evaluatedAt: "2026-10-18", selectionBeforeTest: true, overlap: 0, testSha256: "sha", manifestSha256: "manifest", selectionMetric: "开发集损失", categories: [{ id: "arithmetic", name: "算术", total: 2, previousMatches: 0, optimizedMatches: 1 }], rows: [{ id: "test-1", category: "arithmetic", question: "一加一？", reference: "二。", previous: { answer: "一。", matched: false, stopped: true }, optimized: { answer: "二。", matched: true, stopped: true } }, { id: "test-2", category: "arithmetic", question: "一加二？", reference: "三。", previous: { answer: "一。", matched: false, stopped: true }, optimized: { answer: "二。", matched: false, stopped: true } }], notes: ["严格匹配不等同语义正确率"] },
    warnings: [],
    chatModels: [{ id: "sft-instructions", label: "优化模型", available: true }],
  };
}

const response = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });
const chatResult = { modelId: "sft-instructions", question: "你好", answer: "你好。", rawAnswer: "你好。", stopped: true, step: 600, generatedTokens: 4 };
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers(); vi.restoreAllMocks(); });

describe("training lifecycle boundary", () => {
  it("validates the complete snapshot exported from real local training artifacts", () => {
    const data = parseLifecycleData(recordedSnapshot);
    expect(data.source).toBe("recorded-snapshot");
    expect(data.stages).toHaveLength(8);
    expect(data.runs).toHaveLength(4);
    expect(data.evaluation?.rows).toHaveLength(120);
  });

  it("preserves recorded best and latest checkpoints at different steps and null metrics", () => {
    const data = fixture();
    const parsed = parseLifecycleData(data);
    expect(parsed).toEqual(data);
    expect(parsed.runs[0].bestStep).toBe(600);
    expect(parsed.runs[0].step).toBe(800);
    expect(parsed.runs[0].training[0].gradientNorm).toBeNull();
    expect(parsed.runs[0].training[1].gradientNorm).toBe(0);
    expect(parsed).not.toBe(data);
    expect(parsed.runs[0]).not.toBe(data.runs[0]);
  });

  it.each([
    ["schema", (data: LifecycleData) => ({ ...data, schemaVersion: 2 })],
    ["source", (data: LifecycleData) => ({ ...data, source: "fake" })],
    ["status", (data: LifecycleData) => ({ ...data, stages: [{ ...data.stages[0], status: "scheduled" }] })],
    ["nonfinite", (data: LifecycleData) => ({ ...data, runs: [{ ...data.runs[0], learningRate: Number.NaN }] })],
    ["negative", (data: LifecycleData) => ({ ...data, datasets: [{ ...data.datasets[0], count: -1 }] })],
    ["fractional step", (data: LifecycleData) => ({ ...data, runs: [{ ...data.runs[0], step: 1.5 }] })],
    ["out of range best", (data: LifecycleData) => ({ ...data, runs: [{ ...data.runs[0], bestStep: 801 }] })],
    ["future chart point", (data: LifecycleData) => ({ ...data, runs: [{ ...data.runs[0], training: [{ ...data.runs[0].training[0], step: 801 }] }] })],
    ["duplicate run", (data: LifecycleData) => ({ ...data, runs: [data.runs[0], data.runs[0]] })],
    ["duplicate example", (data: LifecycleData) => ({ ...data, datasets: [{ ...data.datasets[0], examples: [data.datasets[0].examples[0], data.datasets[0].examples[0]] }] })],
    ["missing array", (data: LifecycleData) => ({ ...data, warnings: null })],
  ])("rejects %s before rendering", (_, change) => {
    expect(() => parseLifecycleData(change(fixture()))).toThrow(LifecycleApiError);
  });

  it("rejects fake aggregate, category, stop and row scores", () => {
    const data = fixture();
    const evaluation = data.evaluation;
    if (!evaluation) throw new Error("fixture must include evaluation");
    for (const corrupt of [
      { ...evaluation, optimizedMatches: 2 },
      { ...evaluation, optimizedMatches: 3 },
      { ...evaluation, total: 3 },
      { ...evaluation, previousStops: 0 },
      { ...evaluation, categories: [{ ...evaluation.categories[0], optimizedMatches: 0 }] },
      { ...evaluation, rows: [{ ...evaluation.rows[0], category: "unknown" }, evaluation.rows[1]] },
      { ...evaluation, rows: [evaluation.rows[0], evaluation.rows[0]] },
    ]) expect(() => parseLifecycleData({ ...data, evaluation: corrupt })).toThrow();
  });

  it("loads the API as local artifacts without requesting the static snapshot", async () => {
    const fetcher = vi.fn().mockResolvedValue(response(fixture()));
    vi.stubGlobal("fetch", fetcher);
    const result = await fetchLifecycle();
    expect(result.backendConnected).toBe(true);
    expect(result.data.source).toBe("local-artifacts");
    expect(result.snapshot).toBeNull();
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it.each(["404", "network"])("uses an honest offline snapshot after %s and reuses it for subsequent probes", async (failure) => {
    const fetcher = vi.fn();
    if (failure === "404") fetcher.mockResolvedValueOnce(response({ error: "route missing" }, 404));
    else fetcher.mockRejectedValueOnce(new TypeError("offline"));
    fetcher.mockResolvedValueOnce(response(fixture("recorded-snapshot")));
    fetcher.mockRejectedValueOnce(new TypeError("offline"));
    vi.stubGlobal("fetch", fetcher);
    const first = await fetchLifecycle();
    expect(first.backendConnected).toBe(false);
    expect(first.data.source).toBe("recorded-snapshot");
    expect(first.data.chatModels[0].available).toBe(false);
    expect(first.data.warnings.join()).toContain("快照");
    await fetchLifecycle({ snapshot: first.snapshot });
    expect(fetcher).toHaveBeenCalledTimes(3);
    expect(fetcher.mock.calls[1][0]).toBe("/data/lifecycle.json");
  });

  it("keeps the backend's actual chat capabilities when its training records are missing", async () => {
    const live = fixture();
    live.runs = [];
    live.chatModels = [{ id: "sft-initial", label: "实际存在的本地模型", available: true }];
    const fetcher = vi.fn().mockResolvedValueOnce(response(live)).mockResolvedValueOnce(response(fixture("recorded-snapshot")));
    vi.stubGlobal("fetch", fetcher);
    const result = await fetchLifecycle();
    expect(result.backendConnected).toBe(true);
    expect(result.data.source).toBe("recorded-snapshot");
    expect(result.data.runs).toHaveLength(2);
    expect(result.data.chatModels).toEqual(live.chatModels);
    expect(result.data.warnings.join()).toContain("未找到训练产物");
  });

  it("shows available missing-data metadata when no static snapshot can be read", async () => {
    const live = { ...fixture(), runs: [], evaluation: null };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(response(live)).mockResolvedValueOnce(response({}, 404)));
    expect((await fetchLifecycle()).data).toEqual(live);
  });

  it("recovers from the snapshot to live records", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response(fixture())));
    const result = await fetchLifecycle({ snapshot: fixture("recorded-snapshot") });
    expect(result.data.source).toBe("local-artifacts");
    expect(result.backendConnected).toBe(true);
  });

  it("does not conceal invalid API payloads by presenting a healthy snapshot", async () => {
    const fetcher = vi.fn().mockResolvedValue(response({ ...fixture(), source: "recorded-snapshot" }));
    vi.stubGlobal("fetch", fetcher);
    await expect(fetchLifecycle()).rejects.toMatchObject({ code: "invalid-data" });
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("times out a hanging local read and still opens the static snapshot", async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn()
      .mockImplementationOnce((_path: string, options: RequestInit) => new Promise<Response>((_resolve, reject) => {
        options.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true });
      }))
      .mockResolvedValueOnce(response(fixture("recorded-snapshot")));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchLifecycle();
    await vi.advanceTimersByTimeAsync(8_000);
    const result = await pending;
    expect(result.data.source).toBe("recorded-snapshot");
    expect(result.backendConnected).toBe(false);
    expect(result.data.warnings.join()).toContain("响应超时");
    expect(vi.getTimerCount()).toBe(0);
  });

  it("cleans timeout and external abort listeners without treating cancellation as a network failure", async () => {
    vi.useFakeTimers();
    const controller = new AbortController();
    const remove = vi.spyOn(controller.signal, "removeEventListener");
    const fetcher = vi.fn((_path: string, options: RequestInit) => new Promise<Response>((_resolve, reject) => {
      options.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true });
    }));
    vi.stubGlobal("fetch", fetcher);
    const pending = fetchLifecycle({ signal: controller.signal });
    const rejected = expect(pending).rejects.toMatchObject({ name: "AbortError" });
    controller.abort();
    await rejected;
    expect(remove).toHaveBeenCalledWith("abort", expect.any(Function));
    expect(vi.getTimerCount()).toBe(0);
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it("cancels immediately without falling back to the static file", async () => {
    const fetcher = vi.fn().mockRejectedValue(new DOMException("Aborted", "AbortError"));
    vi.stubGlobal("fetch", fetcher);
    await expect(fetchLifecycle()).rejects.toMatchObject({ name: "AbortError" });
    expect(fetcher).toHaveBeenCalledTimes(1);
  });
});

describe("lifecycle chat boundary", () => {
  it("sends exactly the requested model and prompt and parses real output", async () => {
    const fetcher = vi.fn().mockResolvedValue(response(chatResult));
    vi.stubGlobal("fetch", fetcher);
    expect(await chatLifecycle("sft-instructions", "你好", 16)).toEqual(chatResult);
    expect(fetcher).toHaveBeenCalledWith("/api/lifecycle/chat", expect.objectContaining({ method: "POST", body: JSON.stringify({ modelId: "sft-instructions", prompt: "你好", maxNewTokens: 16 }) }));
  });

  it("rejects malformed answers and mismatched model identities", async () => {
    expect(() => parseLifecycleChatResult({ ...chatResult, stopped: "true" })).toThrow();
    expect(() => parseLifecycleChatResult({ ...chatResult, generatedTokens: -1 })).toThrow();
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response({ ...chatResult, modelId: "another" })));
    await expect(chatLifecycle("sft-instructions", "你好", 16)).rejects.toMatchObject({ code: "invalid-data" });
  });

  it("provides typed validation, network and backend errors", async () => {
    await expect(chatLifecycle("sft-instructions", " ", 16)).rejects.toMatchObject({ code: "input" });
    await expect(chatLifecycle("sft-instructions", "你好", 0)).rejects.toMatchObject({ code: "input" });
    const fetcher = vi.fn().mockRejectedValueOnce(new TypeError("offline")).mockResolvedValueOnce(response({ error: "词表中没有这个字" }, 400));
    vi.stubGlobal("fetch", fetcher);
    await expect(chatLifecycle("sft-instructions", "你好", 16)).rejects.toMatchObject({ code: "network" });
    await expect(chatLifecycle("sft-instructions", "你好", 16)).rejects.toMatchObject({ code: "http", status: 400, message: "词表中没有这个字" });
  });
});
