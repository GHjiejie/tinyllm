export type TraceMode = "chat" | "text";
export interface TraceRequest {
  modelId: string;
  text: string;
  mode: TraceMode;
  tokenIndex: number | null;
}
export interface TracePrediction {
  id: number;
  token: string;
  logit: number;
  probability: number;
}
export interface ModelTrace {
  schemaVersion: 1;
  source: "live-checkpoint" | "recorded-snapshot";
  capturedAt: string;
  model: {
    id: string;
    label: string;
    checkpoint: string;
    checkpointSha256: string;
    step: number;
    device: "cpu";
    dtype: "float32";
    config: {
      vocabSize: number;
      dModel: number;
      dFf: number;
      nLayers: number;
      nHeads: number;
      headDim: number;
      contextLength: number;
      positionEncoding: "learned";
      normType: "layernorm";
      mlpType: "gelu";
      tiedEmbeddings: boolean;
    };
  };
  input: {
    text: string;
    mode: TraceMode;
    formattedText: string;
    ids: number[];
    tokens: { position: number; text: string; token: string; id: number; source: "user" | "template"; unknown: boolean }[];
    selectedTokenIndex: number;
    addBos: false;
    addEos: false;
  };
  embedding: {
    tableShape: number[];
    shape: number[];
    tokenVectors: number[][];
    positionVectors: number[][];
    combinedVectors: number[][];
  };
  layers: {
    index: number;
    input: number[];
    attentionNorm: number[];
    query: number[];
    key: number[];
    value: number[];
    attentionScores: (number | null)[][];
    attentionWeights: number[][];
    attentionContext: number[];
    attentionOutput: number[];
    afterAttention: number[];
    mlpNorm: number[];
    mlpUp: number[];
    mlpActivated: number[];
    mlpOutput: number[];
    output: number[];
  }[];
  output: {
    finalNorm: number[];
    logitsShape: number[];
    selectedTopK: TracePrediction[];
    nextTopK: TracePrediction[];
    probabilitySum: number;
  };
  verification: {
    embeddingSumMaxError: number;
    attentionReconstructionMaxError: number;
    blockResidualMaxError: number;
    logitsMaxError: number;
    modelUnchanged: boolean;
  };
  notes: string[];
}
