import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChartRun } from "../components/TrainingChart";
import {
  ApiError,
  finiteNumber,
  generateText,
  getHealth,
  getRun,
  isActiveRun,
  isRecord,
  listRuns,
  parseRunSummary,
  startRun,
  stopRun,
  subscribeRun,
} from "../lib/live-api";
import type {
  GenerateRequest,
  GenerationResponse,
  HealthResponse,
  RunSummary,
  StreamEvent,
  TrainRequest,
} from "../lib/live-api";

export type LiveSample = {
  step: number;
  prompt: string;
  text: string;
  newText: string;
  newTokenCount: number | null;
  usedKvCache: boolean;
};

export function mergeStreamEvents(
  previous: StreamEvent[],
  incoming: StreamEvent[],
): StreamEvent[] {
  const bySequence = new Map(previous.map((event) => [event.sequence, event]));
  for (const event of incoming) {
    if (!bySequence.has(event.sequence)) bySequence.set(event.sequence, event);
  }
  return Array.from(bySequence.values()).sort(
    (left, right) => left.sequence - right.sequence,
  );
}

export function readTrainingEvents(events: StreamEvent[]) {
  const training = new Map<number, ChartRun["training"][number]>();
  const validation = new Map<number, ChartRun["validation"][number]>();
  let sample: LiveSample | null = null;
  let workerError: string | null = null;
  for (const { type, data } of events) {
    if (
      type === "train" &&
      finiteNumber(data.step) &&
      finiteNumber(data.loss)
    ) {
      training.set(data.step, {
        step: data.step,
        loss: data.loss,
        perplexity: finiteNumber(data.perplexity)
          ? data.perplexity
          : Number.NaN,
        learningRate: finiteNumber(data.learning_rate)
          ? data.learning_rate
          : Number.NaN,
        gradientNorm: finiteNumber(data.gradient_norm)
          ? data.gradient_norm
          : Number.NaN,
        tokensPerSecond: finiteNumber(data.tokens_per_second)
          ? data.tokens_per_second
          : Number.NaN,
        memoryBytes: finiteNumber(data.device_memory_bytes)
          ? data.device_memory_bytes
          : null,
      });
    } else if (
      type === "validation" &&
      finiteNumber(data.step) &&
      finiteNumber(data.loss)
    ) {
      validation.set(data.step, {
        step: data.step,
        loss: data.loss,
        perplexity: finiteNumber(data.perplexity)
          ? data.perplexity
          : Number.NaN,
      });
    } else if (
      type === "sample" &&
      finiteNumber(data.step) &&
      typeof data.prompt === "string" &&
      typeof data.new_text === "string"
    ) {
      sample = {
        step: data.step,
        prompt: data.prompt,
        text:
          typeof data.text === "string"
            ? data.text
            : data.prompt + data.new_text,
        newText: data.new_text,
        newTokenCount: finiteNumber(data.new_token_count)
          ? data.new_token_count
          : null,
        usedKvCache: data.used_kv_cache === true,
      };
    } else if (type === "worker_error" && typeof data.message === "string") {
      workerError = data.message;
    }
  }
  return {
    training: Array.from(training.values()).sort((a, b) => a.step - b.step),
    validation: Array.from(validation.values()).sort((a, b) => a.step - b.step),
    sample,
    workerError,
  };
}

function errorText(error: unknown): string {
  if (error instanceof TypeError)
    return "无法连接本地训练服务，请确认服务已启动。";
  return error instanceof Error ? error.message : "请求失败，请重试。";
}

function isAborted(error: unknown): boolean {
  return error instanceof Error && error.name === "AbortError";
}

export default function useLiveTraining() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [connection, setConnection] = useState<
    "loading" | "online" | "offline"
  >("loading");
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [store, setStore] = useState<{ runId: string; events: StreamEvent[] }>({
    runId: "",
    events: [],
  });
  const [streamState, setStreamState] = useState<
    "idle" | "connecting" | "connected" | "reconnecting"
  >("idle");
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [retryVersion, setRetryVersion] = useState(0);
  const [starting, setStarting] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);
  const [generation, setGeneration] = useState<GenerationResponse | null>(null);
  const [generationError, setGenerationError] = useState<string | null>(null);
  const mounted = useRef(true);
  const indexController = useRef<AbortController | null>(null);
  const startController = useRef<AbortController | null>(null);
  const stopController = useRef<AbortController | null>(null);
  const generationController = useRef<AbortController | null>(null);

  const upsertRun = useCallback((run: RunSummary) => {
    setRuns((current) =>
      current.some((item) => item.id === run.id)
        ? current.map((item) => (item.id === run.id ? run : item))
        : [run, ...current],
    );
    setHealth((current) =>
      current
        ? {
            ...current,
            activeRunId: isActiveRun(run)
              ? run.id
              : current.activeRunId === run.id
                ? null
                : current.activeRunId,
          }
        : null,
    );
  }, []);

  const refresh = useCallback(async () => {
    indexController.current?.abort();
    const controller = new AbortController();
    indexController.current = controller;
    setConnection("loading");
    setConnectionError(null);
    try {
      const [nextHealth, nextRuns] = await Promise.all([
        getHealth(controller.signal),
        listRuns(controller.signal),
      ]);
      if (controller.signal.aborted || !mounted.current) return;
      setHealth(nextHealth);
      setRuns(nextRuns);
      setConnection("online");
      setSelectedRunId((current) =>
        nextRuns.some((run) => run.id === current)
          ? current
          : (nextHealth.activeRunId ?? nextRuns[0]?.id ?? ""),
      );
      setRetryVersion((current) => current + 1);
    } catch (error) {
      if (controller.signal.aborted || isAborted(error) || !mounted.current)
        return;
      setConnection("offline");
      setConnectionError(errorText(error));
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    void refresh();
    return () => {
      mounted.current = false;
      indexController.current?.abort();
      startController.current?.abort();
      stopController.current?.abort();
      generationController.current?.abort();
    };
  }, [refresh]);

  useEffect(() => {
    generationController.current?.abort();
    generationController.current = null;
    setGenerating(false);
    setGeneration(null);
    setGenerationError(null);
    stopController.current?.abort();
    stopController.current = null;
    setStopping(false);
    setActionError(null);
  }, [selectedRunId]);

  useEffect(() => {
    if (!selectedRunId) return;
    let disposed = false;
    let unsubscribe: (() => void) | undefined;
    const controller = new AbortController();
    setDetailLoading(true);
    setDetailError(null);
    setStreamState("connecting");
    setStore((current) =>
      current.runId === selectedRunId
        ? current
        : { runId: selectedRunId, events: [] },
    );

    void getRun(selectedRunId, controller.signal)
      .then(({ run, events }) => {
        if (disposed) return;
        upsertRun(run);
        const initial = mergeStreamEvents([], events);
        setStore({ runId: selectedRunId, events: initial });
        setDetailLoading(false);
        if (!isActiveRun(run)) {
          setStreamState("idle");
          return;
        }
        let lastSequence = initial.at(-1)?.sequence ?? 0;
        unsubscribe = subscribeRun(
          selectedRunId,
          lastSequence,
          (event) => {
            if (disposed || event.sequence <= lastSequence) return;
            lastSequence = event.sequence;
            setStore((current) => ({
              runId: selectedRunId,
              events: mergeStreamEvents(
                current.runId === selectedRunId ? current.events : [],
                [event],
              ),
            }));
            if (event.type === "status") {
              try {
                const next = parseRunSummary(event.data);
                if (next.id !== selectedRunId) return;
                upsertRun(next);
                if (!isActiveRun(next)) {
                  unsubscribe?.();
                  setStreamState("idle");
                }
              } catch (error) {
                setDetailError(errorText(error));
              }
            } else {
              setRuns((current) =>
                current.map((item) => {
                  if (item.id !== selectedRunId) return item;
                  const data = event.data;
                  return {
                    ...item,
                    step: finiteNumber(data.step)
                      ? Math.max(item.step, data.step)
                      : item.step,
                    parameters:
                      event.type === "run_start" &&
                      isRecord(data.parameters) &&
                      finiteNumber(data.parameters.total)
                        ? data.parameters.total
                        : item.parameters,
                    device:
                      event.type === "run_start" &&
                      typeof data.device === "string"
                        ? data.device
                        : item.device,
                    hasCheckpoint:
                      item.hasCheckpoint ||
                      event.type === "sample" ||
                      event.type === "run_end",
                    bestStep:
                      event.type === "validation" &&
                      data.improved === true &&
                      finiteNumber(data.step)
                        ? data.step
                        : item.bestStep,
                  };
                }),
              );
            }
          },
          (state) => {
            if (!disposed) setStreamState(state);
          },
          (message) => {
            if (!disposed) setDetailError(message);
          },
        );
      })
      .catch((error: unknown) => {
        if (disposed || isAborted(error)) return;
        setDetailLoading(false);
        setDetailError(errorText(error));
        setStreamState("reconnecting");
      });

    return () => {
      disposed = true;
      controller.abort();
      unsubscribe?.();
    };
  }, [selectedRunId, retryVersion, upsertRun]);

  const start = useCallback(
    async (request: TrainRequest) => {
      if (startController.current) return;
      const controller = new AbortController();
      startController.current = controller;
      setStarting(true);
      setActionError(null);
      try {
        const run = await startRun(request, controller.signal);
        if (!mounted.current || controller.signal.aborted) return;
        upsertRun(run);
        setSelectedRunId(run.id);
        return run;
      } catch (error) {
        if (!mounted.current || controller.signal.aborted || isAborted(error))
          return;
        setActionError(errorText(error));
        if (error instanceof ApiError && error.status === 409) void refresh();
      } finally {
        if (startController.current === controller)
          startController.current = null;
        if (mounted.current) setStarting(false);
      }
    },
    [refresh, upsertRun],
  );

  const stop = useCallback(async () => {
    if (!selectedRunId || stopController.current) return;
    const controller = new AbortController();
    stopController.current = controller;
    setStopping(true);
    setActionError(null);
    try {
      const run = await stopRun(selectedRunId, controller.signal);
      if (!mounted.current || controller.signal.aborted) return;
      upsertRun(run);
    } catch (error) {
      if (mounted.current && !controller.signal.aborted && !isAborted(error))
        setActionError(errorText(error));
    } finally {
      if (stopController.current === controller) stopController.current = null;
      if (mounted.current && !controller.signal.aborted) setStopping(false);
    }
  }, [selectedRunId, upsertRun]);

  const generate = useCallback(
    async (request: GenerateRequest) => {
      if (!selectedRunId || generationController.current) return;
      const controller = new AbortController();
      generationController.current = controller;
      setGenerating(true);
      setGenerationError(null);
      try {
        const result = await generateText(
          selectedRunId,
          request,
          controller.signal,
        );
        if (mounted.current && !controller.signal.aborted)
          setGeneration(result);
      } catch (error) {
        if (mounted.current && !controller.signal.aborted && !isAborted(error))
          setGenerationError(errorText(error));
      } finally {
        if (generationController.current === controller)
          generationController.current = null;
        if (mounted.current && !controller.signal.aborted) setGenerating(false);
      }
    },
    [selectedRunId],
  );

  const events = store.runId === selectedRunId ? store.events : [];
  const view = useMemo(() => readTrainingEvents(events), [events]);
  const selectedRun = runs.find((run) => run.id === selectedRunId) ?? null;
  const activeRun = runs.find(isActiveRun) ?? null;

  return {
    health,
    connection,
    connectionError,
    runs,
    selectedRun,
    selectedRunId,
    selectRun: setSelectedRunId,
    activeRun,
    streamState,
    detailLoading,
    detailError,
    ...view,
    starting,
    stopping,
    actionError,
    generating,
    generation,
    generationError,
    refresh,
    start,
    stop,
    generate,
    reconnect: () => setRetryVersion((current) => current + 1),
  };
}
