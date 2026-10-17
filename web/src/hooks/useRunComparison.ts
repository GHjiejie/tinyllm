import { useCallback, useEffect, useRef, useState } from "react";
import { finiteNumber, getRun, isActiveRun, isRecord, listRuns } from "../lib/live-api";
import type { RunSummary, StreamEvent } from "../lib/live-api";

export type RunSnapshot = { run: RunSummary; events: StreamEvent[] };

export function defaultComparisonPair(runs: RunSummary[]): [string, string] {
  const eligible = runs.filter((run) =>
    run.status !== "stopped" && run.status !== "failed"
    && !/停止|安全验证|连接验证|stop\s*(test|check)/i.test(run.name),
  );
  const large = eligible.find((run) => /中文语料|大语料|维基|百科|chinese/i.test(run.name));
  const control = eligible.find((run) => run.id !== large?.id && /小语料|控制|对照|control/i.test(run.name));
  const first = large ?? eligible.find((run) => run.id !== control?.id) ?? eligible[0];
  const second = control && control.id !== first?.id ? control : eligible.find((run) => run.id !== first?.id);
  return [first?.id ?? "", second?.id ?? ""];
}

export function comparisonStats(snapshot: RunSnapshot) {
  const { run, events } = snapshot;
  const start = events.find((event) => event.type === "run_start")?.data;
  const effectiveConfig = start && isRecord(start.effective_config) ? start.effective_config : null;
  const model = effectiveConfig && isRecord(effectiveConfig.model) ? effectiveConfig.model : null;
  const lastBudget = events.filter((event) => finiteNumber(event.data.tokens_seen)).at(-1)?.data.tokens_seen;
  return {
    parameters: run.parameters,
    vocabulary: model && finiteNumber(model.vocab_size) ? model.vocab_size : null,
    characters: Array.from(run.config.corpusText).length,
    trainTokens: start && finiteNumber(start.train_tokens) ? start.train_tokens : null,
    validationTokens: start && finiteNumber(start.validation_tokens) ? start.validation_tokens : null,
    tokensSeen: finiteNumber(lastBudget) ? lastBudget : null,
    dataFingerprint: start && typeof start.data_fingerprint === "string" ? start.data_fingerprint : null,
    tokenizerFingerprint: start && typeof start.tokenizer_fingerprint === "string" ? start.tokenizer_fingerprint : null,
  };
}

function message(error: unknown): string {
  return error instanceof Error ? error.message : "无法读取本地训练任务。";
}

export default function useRunComparison() {
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [pair, setPair] = useState<[string, string]>(["", ""]);
  const [snapshots, setSnapshots] = useState<Record<string, RunSnapshot>>({});
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [loadingIds, setLoadingIds] = useState<string[]>([]);
  const [listError, setListError] = useState<string | null>(null);
  const [listLoading, setListLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [revision, setRevision] = useState(0);
  const autoSelect = useRef(true);
  const listController = useRef<AbortController | null>(null);

  useEffect(() => {
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function refreshList() {
      listController.current?.abort();
      const controller = new AbortController();
      listController.current = controller;
      try {
        const next = await listRuns(controller.signal);
        if (disposed || controller.signal.aborted) return;
        setRuns(next);
        setListError(null);
        if (autoSelect.current) setPair(defaultComparisonPair(next));
        else setPair((current) => current.map((id) => next.some((run) => run.id === id) ? id : "") as [string, string]);
      } catch (error) {
        if (!disposed && !controller.signal.aborted) setListError(message(error));
      } finally {
        if (!disposed) {
          setListLoading(false);
          timer = setTimeout(() => void refreshList(), 5000);
        }
      }
    }
    void refreshList();
    return () => {
      disposed = true;
      listController.current?.abort();
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [revision]);

  const leftId = pair[0];
  const rightId = pair[1];
  useEffect(() => {
    const ids = [leftId, rightId].filter(Boolean);
    if (ids.length === 0) {
      setRefreshing(false);
      setLoadingIds([]);
      return;
    }
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let controller: AbortController | undefined;
    async function refreshSnapshots() {
      controller = new AbortController();
      setRefreshing(true);
      setLoadingIds(ids);
      const results = await Promise.allSettled(ids.map((id) => getRun(id, controller?.signal)));
      if (disposed || controller.signal.aborted) return;
      let needsPolling = false;
      results.forEach((result, index) => {
        const id = ids[index];
        if (result.status === "fulfilled") {
          setSnapshots((current) => ({ ...current, [id]: result.value }));
          setErrors((current) => {
            const next = { ...current };
            delete next[id];
            return next;
          });
          needsPolling ||= isActiveRun(result.value.run);
        } else {
          setErrors((current) => ({ ...current, [id]: message(result.reason) }));
          needsPolling = true;
        }
      });
      setLoadingIds([]);
      setRefreshing(false);
      if (needsPolling) timer = setTimeout(() => void refreshSnapshots(), 3000);
    }
    void refreshSnapshots();
    return () => {
      disposed = true;
      controller?.abort();
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [leftId, rightId, revision]);

  const selectRun = useCallback((side: 0 | 1, id: string) => {
    autoSelect.current = false;
    setPair((current) => side === 0 ? [id, current[1] === id ? current[0] : current[1]]
      : [current[0] === id ? current[1] : current[0], id]);
  }, []);

  return {
    runs, pair, snapshots, errors, loadingIds, listError, listLoading, refreshing, selectRun,
    refresh: () => setRevision((current) => current + 1),
  };
}
