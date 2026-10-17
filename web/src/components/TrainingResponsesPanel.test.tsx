import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import recordedSnapshot from "../../public/data/training-trace.json";
import { parseTrainingTrace } from "../lib/training-trace-api";
import TrainingResponsesPanel from "./TrainingResponsesPanel";
import { traceNumber } from "./TraceVectorInspector";

describe("training response presentation", () => {
  it("shows both real checkpoint-copy answers and keeps fixed reference probabilities distinct from free generation", () => {
    const trace = parseTrainingTrace(recordedSnapshot);
    const html = renderToStaticMarkup(<TrainingResponsesPanel trace={trace} />);
    const before = trace.outcomes.snapshots[0];
    const after = trace.outcomes.snapshots[1];
    expect(html).toContain(before.generation.text);
    expect(html).toContain(after.generation.text);
    expect(html).toContain("达到 24 个新 Token 上限");
    expect(html).toContain("固定参考前缀 / TEACHER FORCING");
    expect(html).toContain("参考答案的前缀");
    expect(html).toContain("Greedy 确定性地选择概率最大的类别，不按 p 随机抽样");
    expect(html).toContain("两侧一旦写出不同前缀，后续 p 的条件也不同");
    expect(html).toContain("&lt;eos&gt;");
    expect(html).toContain("前 5 以外");
  });

  it("renders original full-vocabulary probabilities and changes in percentage points", () => {
    const trace = parseTrainingTrace(recordedSnapshot);
    const html = renderToStaticMarkup(<TrainingResponsesPanel trace={trace} />);
    const before = trace.outcomes.snapshots[0];
    const after = trace.outcomes.snapshots[1];
    const generated = before.generation.tokens[0];
    const topFiveMass = generated.topTokens.reduce((sum, token) => sum + token.probability, 0);
    expect(topFiveMass).toBeLessThan(1);
    expect(html).toContain(traceNumber(generated.probability));
    expect(html).not.toContain(traceNumber(generated.probability / topFiveMass));
    const probabilityDifference = after.reference[0].probability - before.reference[0].probability;
    expect(html).toContain(`+${traceNumber(probabilityDifference * 100)}`);
    expect(html).toContain("变化 · 百分点");
    expect(html).toContain("0–100%");
  });

  it("distinguishes a direct EOS answer while retaining the EOS Token and raw special Tokens", () => {
    const trace = parseTrainingTrace(recordedSnapshot);
    const after = trace.outcomes.snapshots[1];
    const eosId = trace.example.vocabulary.indexOf("<eos>");
    const eos = { ...after.generation.tokens[0], id: eosId, token: "<eos>" };
    after.generation = { ...after.generation, text: "<eos>", tokenIds: [eosId], tokens: [eos], stopReason: "eos" };
    const html = renderToStaticMarkup(<TrainingResponsesPanel trace={trace} />);
    expect(html).toContain("（未生成正文，直接输出 EOS）");
    expect(html).toContain("生成 EOS，已停止");
    expect(html).toContain("含最后的 EOS；正文只隐藏该结束符");
    expect(html).toContain("&lt;eos&gt;");
  });
});
