import { describe, expect, it } from "vitest";
import { matchesEvaluationPair, parseCommonEvaluation } from "./common-evaluation";

function fixture() {
  return { tokenizer_vocab_size: 4389, datasets: [{ id: "large_holdout", characters: 100,
    unknown_token_count: 1, unknown_token_rate: 0.01, evaluated_target_count: 64,
    complete_window_coverage: 1, trailing_target_count_not_evaluated: 36 }],
  runs: ["large", "small"].map((name) => ({ run_id: name, name, step: 3000, parameters: 3281728,
    validation: { large_holdout: { loss: 5, perplexity: Math.exp(5), evaluated_target_count: 64 } } })) };
}

describe("common evaluation evidence", () => {
  it("only attaches evidence to its two recorded runs, in either order", () => {
    const report = parseCommonEvaluation(fixture());
    expect(matchesEvaluationPair(report, ["small", "large"])).toBe(true);
    expect(matchesEvaluationPair(report, ["large", "small"])).toBe(true);
    expect(matchesEvaluationPair(report, ["large", "another"])).toBe(false);
    expect(matchesEvaluationPair(report, ["large", "large"])).toBe(false);
  });
  it("rejects unequal evaluation ranges and nonfinite metrics", () => {
    const different = fixture();
    different.runs[0].validation.large_holdout.evaluated_target_count = 128;
    expect(() => parseCommonEvaluation(different)).toThrow("范围不一致");
    const invalid = fixture();
    invalid.runs[1].validation.large_holdout.loss = Number.NaN;
    expect(() => parseCommonEvaluation(invalid)).toThrow();
  });
});
