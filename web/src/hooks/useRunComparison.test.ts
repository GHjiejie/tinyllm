import { describe, expect, it } from "vitest";
import { comparisonStats, defaultComparisonPair } from "./useRunComparison";
import { requestFromForm, trainingFormFromRequest } from "../components/LiveTrainingPanel";
import type { RunSummary, TrainRequest } from "../lib/live-api";

const request: TrainRequest = {
  name: "真实实验", corpusText: "清晨，😀模型开始学习。", nLayers: 4, dModel: 256, nHeads: 4,
  dFf: 528, contextLength: 64, batchSize: 8, maxSteps: 3000, learningRate: 0.001,
  minLearningRate: 0.0001, dropout: 0.1, weightDecay: 0.1, gradientClip: 1,
  warmupSteps: 100, evalInterval: 250, seed: 1337, device: "mps", previewPrompt: "清晨，", previewTokens: 64,
};

function run(id: string, name: string, status: RunSummary["status"] = "completed"): RunSummary {
  return { id, name, status, config: request, step: 3000, maxSteps: 3000,
    parameters: 3281728, device: "mps", error: null, hasCheckpoint: true, bestStep: 2750 };
}

describe("real corpus comparison", () => {
  it("prefers the Chinese corpus and its control, excluding stop verification tasks", () => {
    const runs = [
      run("stop", "安全停止与实时连接验证", "stopped"),
      run("old", "页面训练 · 328万参数"),
      run("control", "小语料控制 · 328万 · 3000步"),
      run("chinese", "中文语料《红楼梦》· 328万 · 3000步", "running"),
    ];
    expect(defaultComparisonPair(runs)).toEqual(["chinese", "control"]);
    expect(defaultComparisonPair([runs[2]])).toEqual(["control", ""]);
    expect(defaultComparisonPair([runs[0]])).toEqual(["", ""]);
  });

  it("uses the observed vocabulary and budget and counts Unicode code points", () => {
    const summary = run("chinese", "中文语料");
    const stats = comparisonStats({ run: summary, events: [
      { sequence: 1, type: "run_start", data: { train_tokens: 1244, validation_tokens: 140,
        effective_config: { model: { vocab_size: 4389 } }, tokenizer_fingerprint: "shared", data_fingerprint: "real-data" } },
      { sequence: 2, type: "train", data: { step: 1, tokens_seen: 512 } },
      { sequence: 3, type: "run_end", data: { step: 3000, tokens_seen: 1536000 } },
    ] });
    expect(stats.vocabulary).toBe(4389);
    expect(stats.characters).toBe(Array.from(request.corpusText).length);
    expect(stats.characters).toBeLessThan(request.corpusText.length);
    expect(stats.tokensSeen).toBe(1536000);
    expect(stats.tokenizerFingerprint).toBe("shared");
    expect(comparisonStats({ run: summary, events: [] }).vocabulary).toBeNull();
  });

  it("loads and resubmits all experiment settings including shared-vocabulary provenance", () => {
    const shared: TrainRequest = {
      ...request, tokenizerCorpusText: "仅来自两份训练集的参考文本。", corpusSource: "公共领域中文语料",
    };
    const form = trainingFormFromRequest(shared);
    expect(form.maxSteps).toBe("3000");
    expect(requestFromForm(form)).toEqual(shared);
    const cleared = requestFromForm({ ...form, tokenizerCorpusText: undefined });
    expect(cleared).not.toHaveProperty("tokenizerCorpusText");
    expect(cleared.corpusSource).toBe(shared.corpusSource);
  });
});
