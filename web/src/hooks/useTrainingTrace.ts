import { useEffect, useRef, useSyncExternalStore } from "react";
import { DEFAULT_TRAINING_TRACE_REQUEST, fetchTrainingTrace, isTrainingTraceAbort } from "../lib/training-trace-api";
import type { TrainingTrace, TrainingTraceRequest } from "../lib/training-trace-types";

export interface TrainingTraceState {
  data: TrainingTrace | null;
  loading: boolean;
  pending: boolean;
  error: string | null;
  /** Last submitted request, including failed or pending calculations. */
  request: TrainingTraceRequest | null;
  /** Request that actually produced the displayed tensors. */
  capturedRequest: TrainingTraceRequest | null;
}
const initialState: TrainingTraceState = { data: null, loading: true, pending: false, error: null, request: null, capturedRequest: null };

export function createTrainingTraceController() {
  let state = initialState, active = false, sequence = 0, startCycle = 0;
  let query: AbortController | null = null;
  const listeners = new Set<() => void>();
  const update = (next: TrainingTraceState) => { state = next; for (const listener of listeners) listener(); };
  const run = async (request: TrainingTraceRequest): Promise<void> => {
    if (!active) return;
    query?.abort();
    const controller = new AbortController();
    query = controller;
    const requestSequence = ++sequence, submitted = { ...request };
    update({ ...state, loading: state.data === null, pending: true, request: submitted, error: null });
    try {
      const data = await fetchTrainingTrace(submitted, controller.signal);
      if (!active || controller.signal.aborted || requestSequence !== sequence) return;
      update({ data, loading: false, pending: false, error: null, request: submitted, capturedRequest: submitted });
    } catch (error) {
      if (!active || controller.signal.aborted || requestSequence !== sequence || isTrainingTraceAbort(error)) return;
      update({ ...state, loading: false, pending: false, error: error instanceof Error ? error.message : "无法读取训练计算，请重试。" });
    } finally { if (requestSequence === sequence) query = null; }
  };
  return {
    getSnapshot: () => state,
    subscribe: (listener: () => void) => { listeners.add(listener); return () => { listeners.delete(listener); }; },
    start: () => {
      if (active) return;
      active = true;
      const cycle = ++startCycle, initialSequence = sequence;
      // StrictMode's setup-cleanup-setup must not start two real training POSTs.
      void Promise.resolve().then(() => { if (active && cycle === startCycle && sequence === initialSequence) void run(state.request ?? DEFAULT_TRAINING_TRACE_REQUEST); });
    },
    stop: () => { active = false; startCycle++; sequence++; query?.abort(); query = null; },
    clearError: () => { if (active) update({ ...state, error: null }); },
    run,
  };
}

export function useTrainingTrace() {
  const controller = useRef<ReturnType<typeof createTrainingTraceController> | null>(null);
  if (controller.current === null) controller.current = createTrainingTraceController();
  const trace = controller.current;
  const state = useSyncExternalStore(trace.subscribe, trace.getSnapshot, trace.getSnapshot);
  useEffect(() => { trace.start(); return trace.stop; }, [trace]);
  return { ...state, run: trace.run, clearError: trace.clearError };
}
export default useTrainingTrace;
