import { describe, expect, it } from "vitest";
import { mergeStreamEvents, readTrainingEvents } from "./useLiveTraining";
import { parseStreamEvent } from "../lib/live-api";
import type { StreamEvent } from "../lib/live-api";

function event(
  sequence: number,
  type: string,
  data: Record<string, unknown>,
): StreamEvent {
  return { sequence, type, data };
}

describe("live training event recovery", () => {
  it("deduplicates replayed SSE sequences and orders recovered events without mutating history", () => {
    const original = event(2, "train", { step: 10, loss: 5 });
    const previous = [original];
    const recovered = mergeStreamEvents(previous, [
      event(3, "validation", { step: 10, loss: 6 }),
      event(2, "train", { step: 10, loss: 999 }),
      event(1, "run_start", {}),
    ]);
    expect(recovered.map((item) => item.sequence)).toEqual([1, 2, 3]);
    expect(recovered[1]).toBe(original);
    expect(previous).toEqual([original]);
  });

  it("uses real recorded values and keeps unreported metrics absent from the chart", () => {
    const view = readTrainingEvents([
      event(1, "train", {
        step: 1,
        loss: 6,
        learning_rate: 0.00005,
        device_memory_bytes: 0,
      }),
      event(2, "train", { step: 10, loss: 5, tokens_per_second: 1200 }),
      event(3, "validation", { step: 10, loss: 5.5, perplexity: 244 }),
      event(4, "sample", {
        step: 10,
        prompt: "研究员",
        new_text: "模型正在学习。",
        new_token_count: 7,
        used_kv_cache: true,
      }),
      event(5, "train", { step: "invalid", loss: 123 }),
    ]);
    expect(view.training).toHaveLength(2);
    expect(view.training[0].memoryBytes).toBe(0);
    expect(Number.isNaN(view.training[0].tokensPerSecond)).toBe(true);
    expect(view.training[1].tokensPerSecond).toBe(1200);
    expect(view.validation).toEqual([{ step: 10, loss: 5.5, perplexity: 244 }]);
    expect(view.sample).toEqual({
      step: 10,
      prompt: "研究员",
      text: "研究员模型正在学习。",
      newText: "模型正在学习。",
      newTokenCount: 7,
      usedKvCache: true,
    });
  });

  it("does not append duplicate chart steps and shows the latest automatic preview", () => {
    const view = readTrainingEvents([
      event(1, "train", { step: 10, loss: 5 }),
      event(2, "sample", { step: 10, prompt: "模型", new_text: "旧记录" }),
      event(3, "train", { step: 10, loss: 4 }),
      event(4, "sample", {
        step: 20,
        prompt: "模型",
        new_text: "新的真实记录",
      }),
      event(5, "worker_error", { message: "Actual backend failure" }),
    ]);
    expect(view.training).toHaveLength(1);
    expect(view.training[0].loss).toBe(4);
    expect(view.sample?.step).toBe(20);
    expect(view.sample?.newText).toBe("新的真实记录");
    expect(view.workerError).toBe("Actual backend failure");
  });

  it("rejects malformed SSE payloads before adding them to the UI", () => {
    expect(() =>
      parseStreamEvent({ sequence: "1", type: "train", data: {} }),
    ).toThrow();
    expect(() =>
      parseStreamEvent({ sequence: 1, type: "train", data: null }),
    ).toThrow();
    expect(
      parseStreamEvent({ sequence: 1, type: "train", data: { loss: 0 } }).data
        .loss,
    ).toBe(0);
  });
});
