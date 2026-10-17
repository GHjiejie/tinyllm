export interface TrainingTraceRequest {
  modelId: string;
  question: string;
  answer: string;
  steps: number;
  inspectStep: number | null;
  learningRate: number;
  weightDecay: number;
  clipNorm: number;
  seed: number;
  parameterName: string | null;
  parameterRow: number | null;
  tokenIndex: number | null;
}

export interface TrainingStepSummary {
  step: number;
  trainLoss: number;
  evalLossBefore: number;
  evalLossAfter: number;
  gradNormBefore: number;
  gradNormAfter: number;
  clipFactor: number;
  updateNorm: number;
  weightDeltaMax: number;
}

export interface TrainingParameterSummary {
  name: string;
  shape: number[];
  elements: number;
  weightDecay: number;
  gradNormRaw: number;
  gradNormClipped: number;
  weightNormBefore: number;
  weightNormAfter: number;
  deltaNorm: number;
  maxAbsDelta: number;
  changedElements: number;
}

export interface TrainingTokenPrediction {
  id: number;
  token: string;
  probability: number;
}

export interface TrainingOutcomeSnapshot {
  step: number;
  evalLoss: number;
  generation: {
    text: string;
    tokenIds: number[];
    stopReason: "eos" | "max-tokens";
    tokens: {
      index: number;
      id: number;
      token: string;
      probability: number;
      logProbability: number;
      contextLength: number;
      droppedContextTokens: number;
      topTokens: TrainingTokenPrediction[];
    }[];
  };
  reference: {
    index: number;
    position: number;
    targetId: number;
    targetToken: string;
    probability: number;
    nll: number;
    topTokens: TrainingTokenPrediction[];
  }[];
}

export interface TrainingOutcomes {
  settings: {
    decoding: "greedy";
    maxNewTokens: 24;
    temperature: 1;
    topK: null;
    topP: null;
    dropout: false;
    contextPolicy: "sliding-window";
    useKvCache: false;
  };
  snapshots: TrainingOutcomeSnapshot[];
}

export interface TrainingTrace {
  schemaVersion: 2;
  source: "live-training" | "recorded-snapshot";
  capturedAt: string;
  request: TrainingTraceRequest;
  model: {
    id: string;
    label: string;
    checkpoint: string;
    checkpointSha256: string;
    baseStep: number;
    parameters: number;
    vocabSize: number;
    dModel: number;
    nLayers: number;
    contextLength: number;
    tiedEmbeddings: boolean;
  };
  experiment: {
    device: "cpu";
    dtype: "float32";
    optimizer: "AdamW";
    freshOptimizer: true;
    trainingMode: true;
    dropout: number;
    learningRate: number;
    weightDecay: number;
    clipNorm: number;
    beta1: number;
    beta2: number;
    epsilon: number;
    seed: number;
    steps: number;
  };
  example: {
    question: string;
    answer: string;
    prompt: string;
    vocabulary: string[];
    inputIds: number[];
    labels: number[];
    supervisedTokens: number;
    selectedTokenIndex: number;
    positions: {
      index: number;
      inputToken: string;
      inputId: number;
      targetToken: string;
      targetId: number;
      supervised: boolean;
      trainProbability: number;
      nll: number | null;
      lossContribution: number;
      logitGradNorm: number;
      embeddingGradNorm: number;
    }[];
  };
  history: TrainingStepSummary[];
  outcomes: TrainingOutcomes;
  step: {
    index: number;
    loss: {
      train: number;
      evalBefore: number;
      evalAfter: number;
      supervisedTokens: number;
      sumNll: number;
      selectedPosition: number;
      selectedTargetId: number;
      selectedProbabilities: number[];
      selectedLogitGradient: number[];
      expectedLogitGradient: number[];
      logitsShape: number[];
    };
    gradients: {
      id: string;
      label: string;
      layer: number | null;
      shape: number[];
      activation: number[];
      gradient: number[];
      selectedNorm: number;
      globalNorm: number;
    }[];
    parameters: TrainingParameterSummary[];
    selectedParameter: {
      name: string;
      shape: number[];
      row: number | null;
      weightDecay: number;
      before: number[];
      gradRaw: number[];
      gradClipped: number[];
      after: number[];
      delta: number[];
      moment1Before: number[];
      moment2Before: number[];
      moment1After: number[];
      moment2After: number[];
      biasCorrectedMoment1: number[];
      biasCorrectedMoment2: number[];
      decayDelta: number[];
      adaptiveDelta: number[];
      reconstructedAfter: number[];
    };
    optimizer: {
      step: number;
      learningRate: number;
      beta1: number;
      beta2: number;
      epsilon: number;
      clipNorm: number;
      globalNormBefore: number;
      globalNormAfter: number;
      clipFactor: number;
    };
    verification: {
      sourceUnchanged: boolean;
      maskedLogitGradientMax: number;
      logitGradientFormulaMaxError: number;
      clipMaxError: number;
      adamwMaxError: number;
      parameterDeltaMaxError: number;
      historyContinuityMaxError: number;
    };
  };
  notes: string[];
}
