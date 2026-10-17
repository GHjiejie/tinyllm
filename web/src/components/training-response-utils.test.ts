import { describe, expect, it } from "vitest";
import type { TrainingOutcomeSnapshot } from "../lib/training-trace-types";
import { generationPrefixIds, referenceTopRank, responseBody, samePrefix } from "./training-response-utils";

function generation(overrides: Partial<TrainingOutcomeSnapshot["generation"]> = {}): TrainingOutcomeSnapshot["generation"] {
  return {
    text: "好<unk><eos>", tokenIds: [7, 0, 2], stopReason: "eos",
    tokens: [
      { index: 0, id: 7, token: "好", probability: 0.2, logProbability: Math.log(.2), contextLength: 3, droppedContextTokens: 0, topTokens: [] },
      { index: 1, id: 0, token: "<unk>", probability: 0.3, logProbability: Math.log(.3), contextLength: 4, droppedContextTokens: 0, topTokens: [] },
      { index: 2, id: 2, token: "<eos>", probability: 0.8, logProbability: Math.log(.8), contextLength: 4, droppedContextTokens: 1, topTokens: [] },
    ],
    ...overrides,
  };
}

describe("training response comparison semantics", () => {
  it("hides only a recorded terminal EOS in answer prose, preserving all other special Tokens", () => {
    expect(responseBody(generation())).toBe("好<unk>");
    expect(responseBody(generation({ stopReason: "max-tokens" }))).toBe("好<unk><eos>");
    expect(responseBody(generation({ text: "<eos>好<eos>" }))).toBe("<eos>好");
  });
  it("keeps a direct EOS distinguishable from a normal answer", () => {
    const outcome = generation();
    expect(responseBody({ ...outcome, text: "<eos>", tokenIds: [2], tokens: [outcome.tokens[2]] })).toBe("");
  });
  it("uses each generated Token's own prefix and retains exactly the recorded sliding context", () => {
    const outcome = generation();
    expect(generationPrefixIds([10, 11, 12], outcome, 0)).toEqual([10, 11, 12]);
    expect(generationPrefixIds([10, 11, 12], outcome, 1)).toEqual([10, 11, 12, 7]);
    expect(generationPrefixIds([10, 11, 12], outcome, 2)).toEqual([11, 12, 7, 0]);
    expect(generationPrefixIds([10, 11, 12], outcome, 3)).toEqual([]);
  });
  it("does not imply equal conditioning when previous generated Tokens differ", () => {
    expect(samePrefix([10, 11, 7], [10, 11, 8])).toBe(false);
    expect(samePrefix([10, 11], [10, 11, 7])).toBe(false);
    expect(samePrefix([10, 11, 7], [10, 11, 7])).toBe(true);
  });
  it("does not invent a vocabulary-wide rank for a target outside top five", () => {
    const reference = { index: 0, position: 2, targetId: 7, targetToken: "好", probability: 0.2, nll: -Math.log(.2), topTokens: [{ id: 10, token: "你", probability: .4 }, { id: 7, token: "好", probability: .2 }] };
    expect(referenceTopRank(reference)).toBe(2);
    expect(referenceTopRank({ ...reference, targetId: 20 })).toBeNull();
  });
});
