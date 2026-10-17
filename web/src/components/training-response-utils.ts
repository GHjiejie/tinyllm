import type { TrainingOutcomeSnapshot } from "../lib/training-trace-types";

/** Preserve every generated character except the explicitly recorded stop EOS. */
export function responseBody(generation: TrainingOutcomeSnapshot["generation"]): string {
  const eos = generation.tokens.at(-1);
  if (generation.stopReason === "eos" && eos?.token === "<eos>" && generation.text.endsWith(eos.token)) {
    return generation.text.slice(0, -eos.token.length);
  }
  return generation.text;
}

/** The actual retained IDs used to predict one freely generated Token. */
export function generationPrefixIds(promptIds: number[], generation: TrainingOutcomeSnapshot["generation"], index: number): number[] {
  const token = generation.tokens[index];
  if (!token) return [];
  const fullPrefix = [...promptIds, ...generation.tokenIds.slice(0, index)];
  return fullPrefix.slice(fullPrefix.length - token.contextLength);
}

/** Only report a rank when the target actually appears in the captured top five. */
export function referenceTopRank(reference: TrainingOutcomeSnapshot["reference"][number]): number | null {
  const index = reference.topTokens.findIndex((token) => token.id === reference.targetId);
  return index < 0 ? null : index + 1;
}

export function samePrefix(left: number[], right: number[]): boolean {
  return left.length === right.length && left.every((id, index) => id === right[index]);
}
