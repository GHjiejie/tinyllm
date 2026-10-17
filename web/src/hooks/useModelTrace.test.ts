import { afterEach, describe, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToString } from "react-dom/server";
import recordedSnapshot from "../../public/data/model-trace.json";
import { createModelTraceController, useModelTrace } from "./useModelTrace";
import * as api from "../lib/model-trace-api";
import type { ModelTrace } from "../lib/model-trace-types";

const trace = (): ModelTrace => ({ ...api.parseModelTrace(recordedSnapshot), source: "live-checkpoint" });
const deferred = <T,>() => {
  let resolve: (value: T) => void = () => { throw new Error("Uninitialized deferred"); };
  let reject: (error: unknown) => void = () => { throw new Error("Uninitialized deferred"); };
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};
const controllers: ReturnType<typeof createModelTraceController>[] = [];
const controller = () => { const item = createModelTraceController(); controllers.push(item); return item; };
const settle = async () => { await Promise.resolve(); await Promise.resolve(); };
afterEach(() => { for (const item of controllers.splice(0)) item.stop(); vi.restoreAllMocks(); });

describe("model trace calculation state", () => {
  it("renders initial loading without starting I/O during server rendering", () => {
    const load = vi.spyOn(api, "fetchModelTrace");
    function Probe() { return createElement("span", null, useModelTrace().loading ? "正在读取" : "完成"); }
    expect(renderToString(createElement(Probe))).toContain("正在读取");
    expect(load).not.toHaveBeenCalled();
  });

  it("automatically requests the default recorded input once mounted", async () => {
    const data = trace();
    const load = vi.spyOn(api, "fetchModelTrace").mockResolvedValue(data);
    const item = controller();
    const listener = vi.fn();
    const unsubscribe = item.subscribe(listener);
    item.start();
    expect(load).not.toHaveBeenCalled();
    await settle();
    expect(load).toHaveBeenCalledWith(api.DEFAULT_TRACE_REQUEST, expect.any(AbortSignal));
    expect(item.getSnapshot()).toMatchObject({ data, loading: false, pending: false, error: null, request: api.DEFAULT_TRACE_REQUEST, capturedRequest: api.DEFAULT_TRACE_REQUEST });
    expect(listener).toHaveBeenCalled();
    unsubscribe();
  });

  it("retains the captured calculation while clearly recording a new pending or failed request", async () => {
    const first = trace();
    const load = vi.spyOn(api, "fetchModelTrace").mockResolvedValueOnce(first);
    const item = controller();
    item.start();
    await settle();
    const pending = deferred<ModelTrace>();
    load.mockImplementationOnce(() => pending.promise);
    const next = { ...api.DEFAULT_TRACE_REQUEST, text: "新文本" };
    const running = item.run(next);
    next.text = "mutation after submit";
    expect(item.getSnapshot()).toMatchObject({ data: first, pending: true, request: { text: "新文本" }, capturedRequest: api.DEFAULT_TRACE_REQUEST });
    pending.reject(new api.ModelTraceApiError("实时计算需要本地服务", "offline"));
    await running;
    expect(item.getSnapshot()).toMatchObject({ data: first, loading: false, pending: false, error: "实时计算需要本地服务", request: { text: "新文本" }, capturedRequest: api.DEFAULT_TRACE_REQUEST });
    item.clearError();
    expect(item.getSnapshot().error).toBeNull();
  });

  it("reports an initial failure without inventing tensors", async () => {
    vi.spyOn(api, "fetchModelTrace").mockRejectedValue(new Error("快照不存在"));
    const item = controller();
    item.start();
    await settle();
    expect(item.getSnapshot()).toMatchObject({ data: null, loading: false, pending: false, error: "快照不存在", capturedRequest: null });
  });

  it("cancels superseded calculations and never replaces a later result with a late earlier response", async () => {
    const first = deferred<ModelTrace>();
    const second = deferred<ModelTrace>();
    const load = vi.spyOn(api, "fetchModelTrace").mockImplementationOnce(() => first.promise).mockImplementationOnce(() => second.promise);
    const item = controller();
    item.start();
    await settle();
    const olderSignal = load.mock.calls[0][1];
    const request = { ...api.DEFAULT_TRACE_REQUEST, tokenIndex: 2 };
    const running = item.run(request);
    expect(olderSignal?.aborted).toBe(true);
    const newer = trace();
    newer.capturedAt = "newer";
    second.resolve(newer);
    await running;
    first.resolve(trace());
    await settle();
    expect(item.getSnapshot()).toMatchObject({ data: { capturedAt: "newer" }, capturedRequest: request, pending: false });
  });

  it("ignores an older failure after a newer successful calculation", async () => {
    const first = deferred<ModelTrace>();
    const load = vi.spyOn(api, "fetchModelTrace").mockImplementationOnce(() => first.promise).mockResolvedValueOnce(trace());
    const item = controller();
    item.start();
    await settle();
    await item.run({ ...api.DEFAULT_TRACE_REQUEST, tokenIndex: 1 });
    first.reject(new Error("stale error"));
    await settle();
    expect(load).toHaveBeenCalledTimes(2);
    expect(item.getSnapshot().error).toBeNull();
    expect(item.getSnapshot().capturedRequest?.tokenIndex).toBe(1);
  });

  it("starts only one POST after the StrictMode setup-cleanup-setup cycle", async () => {
    const load = vi.spyOn(api, "fetchModelTrace").mockResolvedValue(trace());
    const item = controller();
    item.start();
    item.stop();
    item.start();
    await settle();
    expect(load).toHaveBeenCalledTimes(1);
    expect(item.getSnapshot()).toMatchObject({ data: { source: "live-checkpoint" }, pending: false, loading: false });
  });

  it("aborts an accepted request on unmount, ignores late results and can restart", async () => {
    const pending = deferred<ModelTrace>();
    const load = vi.spyOn(api, "fetchModelTrace").mockImplementationOnce(() => pending.promise).mockResolvedValueOnce(trace());
    const item = controller();
    item.start();
    await settle();
    item.stop();
    expect(load.mock.calls[0][1]?.aborted).toBe(true);
    pending.resolve(trace());
    await settle();
    expect(item.getSnapshot().data).toBeNull();
    item.start();
    await settle();
    expect(item.getSnapshot()).toMatchObject({ data: { source: "live-checkpoint" }, pending: false, loading: false });
  });

  it("does not send initial I/O after cleanup before the first microtask", async () => {
    const load = vi.spyOn(api, "fetchModelTrace").mockResolvedValue(trace());
    const item = controller();
    item.start();
    item.stop();
    await settle();
    expect(load).not.toHaveBeenCalled();
  });

  it("does not let a deferred initial load override a direct user calculation", async () => {
    const load = vi.spyOn(api, "fetchModelTrace").mockResolvedValue(trace());
    const item = controller();
    item.start();
    const request = { ...api.DEFAULT_TRACE_REQUEST, tokenIndex: 2 };
    await item.run(request);
    await settle();
    expect(load).toHaveBeenCalledTimes(1);
    expect(load).toHaveBeenCalledWith(request, expect.any(AbortSignal));
    expect(item.getSnapshot().capturedRequest).toEqual(request);
  });

  it("does not start a calculation after cleanup", async () => {
    const load = vi.spyOn(api, "fetchModelTrace").mockResolvedValue(trace());
    const item = controller();
    item.start();
    await settle();
    item.stop();
    await item.run(api.DEFAULT_TRACE_REQUEST);
    expect(load).toHaveBeenCalledTimes(1);
  });
});
