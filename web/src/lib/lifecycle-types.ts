export type LifecycleStatus = "complete" | "running" | "missing" | "failed";

export interface LifecycleStage {
  id: string;
  order: number;
  title: string;
  description: string;
  status: LifecycleStatus;
  facts: { label: string; value: string }[];
  inputs: string[];
  outputs: string[];
}

export interface LifecycleDataset {
  id: string;
  name: string;
  purpose: "pretraining" | "sft" | "development" | "test";
  count: number;
  countUnit: "characters" | "conversations";
  unknownTokens: number | null;
  maxLength: number | null;
  fingerprint: string | null;
  sourcePath: string;
  examples: { id: string; input: string; output: string | null }[];
  categories: { name: string; count: number }[];
  note: string;
  usedBy: string[];
}

export interface LifecycleRun {
  id: string;
  title: string;
  kind: "pretrain" | "sft";
  parentId: string | null;
  status: LifecycleStatus;
  step: number;
  maxSteps: number;
  bestStep: number | null;
  batchSize: number | null;
  parameters: number | null;
  contextLength: number | null;
  vocabSize: number | null;
  device: string | null;
  learningRate: number | null;
  weighting: "token" | "example";
  initialTrainLoss: number | null;
  finalTrainLoss: number | null;
  initialValidationLoss: number | null;
  bestValidationLoss: number | null;
  finalValidationLoss: number | null;
  checkpoints: {
    kind: "best" | "latest";
    path: string;
    step: number | null;
    available: boolean;
  }[];
  training: {
    step: number;
    loss: number;
    learningRate: number | null;
    gradientNorm: number | null;
  }[];
  validation: {
    step: number;
    loss: number;
    tokenLoss: number | null;
    exampleLoss: number | null;
    isBest: boolean;
  }[];
  note: string;
  sourcePath: string;
}

export interface LifecycleEvaluation {
  total: number;
  previousRunId: string;
  optimizedRunId: string;
  previousMatches: number;
  optimizedMatches: number;
  previousStops: number;
  optimizedStops: number;
  frozenAt: string | null;
  selectedAt: string | null;
  evaluatedAt: string | null;
  selectionBeforeTest: boolean | null;
  overlap: number | null;
  testSha256: string | null;
  manifestSha256: string | null;
  selectionMetric: string;
  categories: {
    id: string;
    name: string;
    total: number;
    previousMatches: number;
    optimizedMatches: number;
  }[];
  rows: {
    id: string;
    category: string;
    question: string;
    reference: string;
    previous: { answer: string; matched: boolean; stopped: boolean };
    optimized: { answer: string; matched: boolean; stopped: boolean };
  }[];
  notes: string[];
}

export interface LifecycleData {
  schemaVersion: 1;
  generatedAt: string;
  source: "local-artifacts" | "recorded-snapshot";
  stages: LifecycleStage[];
  datasets: LifecycleDataset[];
  runs: LifecycleRun[];
  evaluation: LifecycleEvaluation | null;
  warnings: string[];
  chatModels: { id: string; label: string; available: boolean }[];
}

export interface LifecycleChatResult {
  modelId: string;
  question: string;
  answer: string;
  rawAnswer: string;
  stopped: boolean;
  step: number;
  generatedTokens: number;
}
