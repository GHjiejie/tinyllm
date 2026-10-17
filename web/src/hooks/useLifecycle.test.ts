import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToString } from "react-dom/server";
import { createLifecycleController, useLifecycle } from "./useLifecycle";
import type { LifecycleChatResult, LifecycleData } from "../lib/lifecycle-types";
import type { LifecycleLoadResult } from "../lib/lifecycle-api";
import * as api from "../lib/lifecycle-api";

const live: LifecycleData = {
  schemaVersion: 1, generatedAt: "2026-10-18", source: "local-artifacts",
  stages: [], datasets: [], runs: [], evaluation: null, warnings: [],
  chatModels: [{ id: "sft-initial", label: "短问答", available: true }],
};
const answer: LifecycleChatResult = { modelId: "sft-initial", question: "你好", answer: "你好。", rawAnswer: "你好。", stopped: true, step: 600, generatedTokens: 4 };
const loaded = (data: LifecycleData = live): LifecycleLoadResult => ({ data, backendConnected: data.source === "local-artifacts", snapshot: data.source === "recorded-snapshot" ? data : null });
const deferred = <T,>() => {
  let resolve: (value: T) => void = () => { throw new Error("uninitialized deferred"); };
  let reject: (error: unknown) => void = () => { throw new Error("uninitialized deferred"); };
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};
const controllers: ReturnType<typeof createLifecycleController>[] = [];
function controller() { const instance = createLifecycleController(); controllers.push(instance); return instance; }
beforeEach(() => vi.useFakeTimers());
afterEach(() => { for (const item of controllers.splice(0)) item.stop(); vi.restoreAllMocks(); vi.useRealTimers(); });

async function settle() { await Promise.resolve(); await Promise.resolve(); }

describe("lifecycle polling and recovery", () => {
  it("renders an explicit initial loading state without starting I/O during SSR", () => {
    const load = vi.spyOn(api, "fetchLifecycle");
    function Probe() { return createElement("span", null, useLifecycle().loading ? "正在加载" : "完成"); }
    expect(renderToString(createElement(Probe))).toContain("正在加载");
    expect(load).not.toHaveBeenCalled();
  });

  it("polls local artifacts every five seconds and notifies subscribers", async () => {
    const load = vi.spyOn(api, "fetchLifecycle").mockResolvedValue(loaded());
    const item = controller();
    const listener = vi.fn();
    const unsubscribe = item.subscribe(listener);
    item.start();
    await settle();
    expect(item.getSnapshot()).toMatchObject({ data: live, backendConnected: true, loading: false, refreshing: false, error: null });
    await vi.advanceTimersByTimeAsync(4_999);
    expect(load).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(load).toHaveBeenCalledTimes(2);
    expect(listener).toHaveBeenCalled();
    unsubscribe();
  });

  it("reuses the snapshot and probes backend recovery every 20 seconds", async () => {
    const snapshot: LifecycleData = { ...live, source: "recorded-snapshot", chatModels: [] };
    const load = vi.spyOn(api, "fetchLifecycle").mockResolvedValueOnce(loaded(snapshot)).mockResolvedValue(loaded());
    const item = controller();
    item.start();
    await settle();
    await vi.advanceTimersByTimeAsync(19_999);
    expect(load).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(load).toHaveBeenLastCalledWith({ signal: expect.any(AbortSignal), snapshot });
    expect(item.getSnapshot().backendConnected).toBe(true);
    await vi.advanceTimersByTimeAsync(5_000);
    expect(load).toHaveBeenCalledTimes(3);
  });

  it("keeps the displayed stage data and reports a background refresh failure", async () => {
    const load = vi.spyOn(api, "fetchLifecycle").mockResolvedValueOnce(loaded());
    const item = controller();
    item.start();
    await settle();
    const pending = deferred<LifecycleLoadResult>();
    load.mockImplementationOnce(() => pending.promise);
    const refresh = item.refresh();
    expect(item.getSnapshot()).toMatchObject({ data: live, refreshing: true, loading: false });
    pending.resolve(loaded());
    await refresh;
    load.mockRejectedValueOnce(new Error("记录损坏"));
    await item.refresh();
    expect(item.getSnapshot()).toMatchObject({ data: live, error: "记录损坏", backendConnected: false, refreshing: false });
  });

  it("aborts superseded requests and ignores late results from older refreshes", async () => {
    const first = deferred<LifecycleLoadResult>();
    const second = deferred<LifecycleLoadResult>();
    const load = vi.spyOn(api, "fetchLifecycle").mockImplementationOnce(() => first.promise).mockImplementationOnce(() => second.promise);
    const item = controller();
    item.start();
    const oldSignal = load.mock.calls[0][0]?.signal;
    const refresh = item.refresh();
    expect(oldSignal?.aborted).toBe(true);
    second.resolve(loaded({ ...live, generatedAt: "new" }));
    await refresh;
    first.resolve(loaded({ ...live, generatedAt: "old" }));
    await settle();
    expect(item.getSnapshot().data?.generatedAt).toBe("new");
    expect(vi.getTimerCount()).toBe(1);
  });

  it("cleans up the pending read and polling timer on unmount", async () => {
    const pending = deferred<LifecycleLoadResult>();
    const load = vi.spyOn(api, "fetchLifecycle").mockImplementationOnce(() => pending.promise);
    const item = controller();
    item.start();
    item.stop();
    expect(load.mock.calls[0][0]?.signal?.aborted).toBe(true);
    pending.resolve(loaded());
    await settle();
    expect(item.getSnapshot().data).toBeNull();
    await vi.advanceTimersByTimeAsync(30_000);
    expect(load).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });
});

describe("lifecycle chat availability", () => {
  it("rejects offline and unavailable models without issuing a chat request", async () => {
    vi.spyOn(api, "fetchLifecycle").mockResolvedValue(loaded({ ...live, source: "recorded-snapshot" }));
    const send = vi.spyOn(api, "chatLifecycle");
    const item = controller();
    item.start();
    await settle();
    await expect(item.chat("sft-initial", "你好", 16)).rejects.toMatchObject({ code: "offline" });
    expect(send).not.toHaveBeenCalled();
  });

  it("allows only available backend models and returns the real inference result", async () => {
    vi.spyOn(api, "fetchLifecycle").mockResolvedValue(loaded());
    const send = vi.spyOn(api, "chatLifecycle").mockResolvedValue(answer);
    const item = controller();
    item.start();
    await settle();
    await expect(item.chat("missing", "你好", 16)).rejects.toMatchObject({ code: "input" });
    expect(await item.chat("sft-initial", "你好", 16)).toEqual(answer);
    expect(send).toHaveBeenCalledWith("sft-initial", "你好", 16, expect.any(AbortSignal));
  });

  it("aborts in-flight chat on unmount and never returns its late answer", async () => {
    vi.spyOn(api, "fetchLifecycle").mockResolvedValue(loaded());
    const pending = deferred<LifecycleChatResult>();
    const send = vi.spyOn(api, "chatLifecycle").mockImplementation(() => pending.promise);
    const item = controller();
    item.start();
    await settle();
    const result = item.chat("sft-initial", "你好", 16);
    const rejected = expect(result).rejects.toMatchObject({ name: "AbortError" });
    item.stop();
    expect(send.mock.calls[0][3]?.aborted).toBe(true);
    pending.resolve(answer);
    await rejected;
  });
});
