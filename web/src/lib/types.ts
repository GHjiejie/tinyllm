export interface TrainingPoint {
  step: number;
  loss: number;
  perplexity: number;
  learningRate: number;
  gradientNorm: number;
  tokensPerSecond: number;
  tokensSeen: number;
  memoryBytes: number | null;
}

export interface ValidationPoint {
  step: number;
  loss: number;
  perplexity: number;
  isBest: boolean;
}

export interface GenerationSample {
  checkpoint: "best" | "latest";
  step: number;
  prompt: string;
  text: string;
  newText: string;
  newTokenCount: number;
  usedKvCache: boolean;
  cacheBytes: number;
  matchedTrainingCharacters: number;
}

export interface ExperimentRun {
  id: string;
  name: string;
  shortName: string;
  parameters: number;
  parameterGroups: Record<string, number>;
  model: {
    n_layers: number;
    d_model: number;
    n_heads: number;
    d_ff: number;
    context_length: number;
    vocab_size: number;
  };
  trainingConfig: {
    batch_size: number;
    max_steps: number;
    learning_rate: number;
    min_learning_rate: number;
    warmup_steps: number;
    weight_decay: number;
    gradient_clip: number | null;
    seed: number;
  };
  device: string;
  dtype: string;
  durationSeconds: number;
  dataFingerprint: string;
  tokenizerFingerprint: string;
  training: TrainingPoint[];
  validation: ValidationPoint[];
  bestStep: number;
  bestValidationLoss: number;
  finalValidationLoss: number;
  samples: GenerationSample[];
  beforeTraining?: { prompt: string; text: string; validationLoss: number };
}

export interface ExperimentData {
  schemaVersion: 1;
  source: "recorded";
  corpus: {
    text: string;
    trainText: string;
    validationText: string;
    trainTokens: number;
    validationTokens: number;
    vocabSize: number;
    validationTargets: number;
  };
  runs: ExperimentRun[];
}
