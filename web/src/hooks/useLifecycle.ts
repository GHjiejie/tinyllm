import { useEffect, useRef, useSyncExternalStore } from "react";
import {
  chatLifecycle,
  fetchLifecycle,
  isLifecycleAbort,
  LifecycleApiError,
} from "../lib/lifecycle-api";
import type { LifecycleChatResult, LifecycleData } from "../lib/lifecycle-types";

export interface LifecycleState {
  data: LifecycleData | null;
  loading: boolean;
  refreshing: boolean;
  error: string | null;
  backendConnected: boolean;
}

const initialState: LifecycleState = {
  data: null,
  loading: true,
  refreshing: false,
  error: null,
  backendConnected: false,
};

/** Owns polling and cancellation independently of React's rendering lifetime. */
export function createLifecycleController() {
  let state = initialState;
  let active = false;
  let sequence = 0;
  let query: AbortController | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let snapshot: LifecycleData | null = null;
  const chats = new Set<AbortController>();
  const listeners = new Set<() => void>();

  const update = (next: LifecycleState) => {
    state = next;
    for (const listener of listeners) listener();
  };

  const clearTimer = () => {
    if (timer !== null) clearTimeout(timer);
    timer = null;
  };

  const refresh = async (): Promise<void> => {
    if (!active) return;
    clearTimer();
    query?.abort();
    const controller = new AbortController();
    query = controller;
    const requestSequence = ++sequence;
    update({ ...state, loading: state.data === null, refreshing: state.data !== null });
    try {
      const result = await fetchLifecycle({ signal: controller.signal, snapshot });
      if (!active || controller.signal.aborted || requestSequence !== sequence) return;
      snapshot = result.snapshot;
      update({ data: result.data, loading: false, refreshing: false, error: null, backendConnected: result.backendConnected });
    } catch (error) {
      if (!active || controller.signal.aborted || isLifecycleAbort(error) || requestSequence !== sequence) return;
      update({
        ...state,
        loading: false,
        refreshing: false,
        backendConnected: false,
        error: error instanceof Error ? error.message : "无法读取训练周期数据，请重试。",
      });
    } finally {
      if (active && requestSequence === sequence && !controller.signal.aborted) {
        query = null;
        timer = setTimeout(() => void refresh(), state.backendConnected && state.data?.source === "local-artifacts" ? 5_000 : 20_000);
      }
    }
  };

  const chat = async (
    modelId: string,
    prompt: string,
    maxNewTokens: number,
  ): Promise<LifecycleChatResult> => {
    if (!active || !state.backendConnected) {
      throw new LifecycleApiError("实时对话需要连接本地服务；历史快照仅供浏览。", "offline");
    }
    if (!state.data?.chatModels.some((model) => model.id === modelId && model.available)) {
      throw new LifecycleApiError("所选模型的本地检查点不可用，请刷新数据或选择其他模型。", "input");
    }
    const controller = new AbortController();
    chats.add(controller);
    try {
      const result = await chatLifecycle(modelId, prompt, maxNewTokens, controller.signal);
      if (!active || controller.signal.aborted) throw new DOMException("对话请求已取消。", "AbortError");
      return result;
    } finally {
      chats.delete(controller);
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
      void refresh();
    },
    stop: () => {
      active = false;
      sequence += 1;
      clearTimer();
      query?.abort();
      query = null;
      for (const controller of chats) controller.abort();
      chats.clear();
    },
    refresh,
    chat,
  };
}

export function useLifecycle() {
  const controller = useRef<ReturnType<typeof createLifecycleController> | null>(null);
  if (controller.current === null) controller.current = createLifecycleController();
  const lifecycle = controller.current;
  const state = useSyncExternalStore(lifecycle.subscribe, lifecycle.getSnapshot, lifecycle.getSnapshot);
  useEffect(() => {
    lifecycle.start();
    return lifecycle.stop;
  }, [lifecycle]);
  return { ...state, refresh: lifecycle.refresh, chat: lifecycle.chat };
}

export default useLifecycle;
