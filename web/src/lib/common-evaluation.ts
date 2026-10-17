import { finiteNumber, isRecord } from "./live-api";

export type CommonEvaluationRun = {
  id: string;
  name: string;
  step: number;
  parameters: number;
  loss: number;
  perplexity: number;
  evaluatedTargets: number;
};

export type CommonEvaluationReport = {
  characters: number;
  unknownTokens: number;
  unknownRate: number;
  evaluatedTargets: number;
  vocabulary: number;
  coverage: number;
  trailingTargets: number;
  runs: CommonEvaluationRun[];
};

export function parseCommonEvaluation(value: unknown): CommonEvaluationReport {
  if (!isRecord(value) || !Array.isArray(value.datasets) || !Array.isArray(value.runs)
    || !finiteNumber(value.tokenizer_vocab_size)) throw new Error("无法识别共同验证报告。");
  const dataset = value.datasets.find((item: unknown) => isRecord(item) && item.id === "large_holdout");
  if (!isRecord(dataset) || !finiteNumber(dataset.characters)
    || !finiteNumber(dataset.unknown_token_count) || !finiteNumber(dataset.unknown_token_rate)
    || !finiteNumber(dataset.evaluated_target_count)
    || !finiteNumber(dataset.complete_window_coverage)
    || !finiteNumber(dataset.trailing_target_count_not_evaluated)) throw new Error("共同验证集信息不完整。");
  const runs = value.runs.map((run: unknown): CommonEvaluationRun => {
    if (!isRecord(run) || typeof run.run_id !== "string" || typeof run.name !== "string"
      || !finiteNumber(run.step) || !finiteNumber(run.parameters)
      || !isRecord(run.validation) || !isRecord(run.validation.large_holdout)) {
      throw new Error("共同验证报告缺少模型记录。");
    }
    const metrics = run.validation.large_holdout;
    if (!finiteNumber(metrics.loss) || !finiteNumber(metrics.perplexity)
      || !finiteNumber(metrics.evaluated_target_count)
      || metrics.evaluated_target_count !== dataset.evaluated_target_count) {
      throw new Error("共同验证指标不完整或评估范围不一致。");
    }
    return { id: run.run_id, name: run.name, step: run.step, parameters: run.parameters,
      loss: metrics.loss, perplexity: metrics.perplexity, evaluatedTargets: metrics.evaluated_target_count };
  });
  if (runs.length !== 2 || new Set(runs.map((run) => run.id)).size !== 2) {
    throw new Error("共同验证报告必须包含两份不同的模型。");
  }
  return { characters: dataset.characters, unknownTokens: dataset.unknown_token_count,
    unknownRate: dataset.unknown_token_rate, evaluatedTargets: dataset.evaluated_target_count,
    vocabulary: value.tokenizer_vocab_size, coverage: dataset.complete_window_coverage,
    trailingTargets: dataset.trailing_target_count_not_evaluated, runs };
}

export function matchesEvaluationPair(report: CommonEvaluationReport, ids: readonly string[]): boolean {
  return ids.length === 2 && ids[0] !== ids[1]
    && ids.every((id) => report.runs.some((run) => run.id === id));
}
