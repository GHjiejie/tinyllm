import { describe, expect, it } from "vitest";
import snapshot from "../../public/data/experiments.json";
import { latestRecordedPoint, parseExperimentData } from "./data";

describe("真实实验数据边界", () => {
  it("加载完整快照并保留精确参数量和记录步数", () => {
    const data = parseExperimentData(snapshot);
    expect(data.runs.map((run) => run.parameters)).toEqual([130176, 3279872]);
    expect(
      data.runs.every(
        (run) => run.training.length === 51 && run.validation.length === 11,
      ),
    ).toBe(true);
    expect(data.corpus.validationTargets).toBe(128);
  });

  it("拒绝重复实验、损坏指标与乱序记录，保留可解释错误", () => {
    const duplicate = structuredClone(snapshot);
    duplicate.runs[1].id = duplicate.runs[0].id;
    expect(() => parseExperimentData(duplicate)).toThrow("实验 ID 重复");
    const invalid = structuredClone(snapshot);
    invalid.runs[0].training[0].loss = Number.NaN;
    expect(() => parseExperimentData(invalid)).toThrow("无效指标");
    const unordered = structuredClone(snapshot);
    unordered.runs[0].training[1].step = 1;
    expect(() => parseExperimentData(unordered)).toThrow("训练步数必须递增");
  });

  it("没有记录的步数使用最近过去的真实点，绝不读取未来结果", () => {
    const points = [
      { step: 1, loss: 6 },
      { step: 10, loss: 5 },
      { step: 20, loss: 4 },
    ];
    expect(latestRecordedPoint(points, 9)).toEqual(points[0]);
    expect(latestRecordedPoint(points, 10)).toEqual(points[1]);
    expect(latestRecordedPoint(points, 0)).toBeUndefined();
    expect(latestRecordedPoint([], 500)).toBeUndefined();
  });

  it("拒绝空实验和不支持的快照格式", () => {
    expect(() => parseExperimentData({ ...snapshot, runs: [] })).toThrow(
      "训练记录缺失",
    );
    expect(() =>
      parseExperimentData({ ...snapshot, source: "simulated" }),
    ).toThrow("不支持的数据格式");
  });

  it("拒绝会破坏图表的负模型规模与不一致的字符匹配计数", () => {
    const invalidScale = structuredClone(snapshot);
    invalidScale.runs[0].trainingConfig.max_steps = 0;
    expect(() => parseExperimentData(invalidScale)).toThrow("训练配置不合法");
    const invalidMatch = structuredClone(snapshot);
    invalidMatch.runs[0].samples[0].matchedTrainingCharacters = 100000;
    expect(() => parseExperimentData(invalidMatch)).toThrow("字符计数");
  });
});
