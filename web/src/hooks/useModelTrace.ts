import { useEffect, useRef, useSyncExternalStore } from "react";
import { DEFAULT_TRACE_REQUEST, fetchModelTrace, isModelTraceAbort } from "../lib/model-trace-api";
import type { ModelTrace, TraceRequest } from "../lib/model-trace-types";

export interface ModelTraceState {
  data: ModelTrace | null;
  loading: boolean;
  pending: boolean;
  error: string | null;
  /** Most recently submitted calculation, including a failed or pending one. */
  request: TraceRequest | null;
  /** Request that produced data; remains unchanged when a later request fails. */
  capturedRequest: TraceRequest | null;
}

const initialState: ModelTraceState = {
  data: null, loading: true, pending: false, error: null, request: null, capturedRequest: null,
};

export function createModelTraceController() {
  let state = initialState;
  let active = false;
  let sequence = 0;
  let startCycle = 0;
  let query: AbortController | null = null;
  const listeners = new Set<() => void>();
  const update = (next: ModelTraceState) => {
    state = next;
    for (const listener of listeners) listener();
  };

  const run = async (request: TraceRequest): Promise<void> => {
    if (!active) return;
    query?.abort();
    const controller = new AbortController();
    query = controller;
    const requestSequence = ++sequence;
    const submitted = { ...request };
    update({ ...state, loading: state.data === null, pending: true, request: submitted, error: null });
    try {
      const data = await fetchModelTrace(submitted, controller.signal);
      if (!active || controller.signal.aborted || requestSequence !== sequence) return;
      update({ data, loading: false, pending: false, error: null, request: submitted, capturedRequest: submitted });
    } catch (error) {
      if (!active || controller.signal.aborted || requestSequence !== sequence || isModelTraceAbort(error)) return;
      update({ ...state, loading: false, pending: false, error: error instanceof Error ? error.message : "无法读取模型内部计算，请重试。" });
    } finally {
      if (requestSequence === sequence) query = null;
    }
  };

  return {
    getSnapshot: () => state,
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => { listeners.delete(listener); };
    },
    start: () => {
      if (active) return;
      active = true;
      const cycle = ++startCycle;
      const initialSequence = sequence;
      // React StrictMode immediately cleans up its first setup. Defer I/O until
      // that cycle survives, since aborting a POST cannot stop server inference.
      void Promise.resolve().then(() => {
        if (active && cycle === startCycle && sequence === initialSequence) {
          void run(state.request ?? DEFAULT_TRACE_REQUEST);
        }
      });
    },
    stop: () => {
      active = false;
      startCycle++;
      sequence++;
      query?.abort();
      query = null;
    },
    clearError: () => { if (active) update({ ...state, error: null }); },
    run,
  };
}

export function useModelTrace() {
  const controller = useRef<ReturnType<typeof createModelTraceController> | null>(null);
  if (controller.current === null) controller.current = createModelTraceController();
  const trace = controller.current;
  const state = useSyncExternalStore(trace.subscribe, trace.getSnapshot, trace.getSnapshot);
  useEffect(() => {
    trace.start();
    return trace.stop;
  }, [trace]);
  return { ...state, run: trace.run, clearError: trace.clearError };
}

export default useModelTrace;
