import { useId, useState } from "react";
import "./GenerationLab.css";

export type GenerationRun = {
  id: string;
  name: string;
  shortName: string;
  samples: {
    checkpoint: "best" | "latest";
    step: number;
    prompt: string;
    text: string;
    newText: string;
    newTokenCount: number;
    usedKvCache: boolean;
    cacheBytes: number;
    matchedTrainingCharacters: number;
  }[];
  beforeTraining?: {
    prompt: string;
    text: string;
    validationLoss: number;
  };
};

type GenerationLabProps = {
  runs: GenerationRun[];
  selectedRunId: string;
};

const checkpointOptions = [
  { value: "best", label: "最佳检查点" },
  { value: "latest", label: "最终检查点" },
] as const;

function formatCacheSize(bytes: number): string {
  if (bytes < 1024) return `${bytes.toLocaleString("zh-CN")} B`;
  return `${(bytes / 1024).toLocaleString("zh-CN", {
    maximumFractionDigits: 1,
  })} KB`;
}

export default function GenerationLab({
  runs,
  selectedRunId,
}: GenerationLabProps) {
  const promptId = useId();
  const checkpointId = useId();
  const baselineId = useId();
  const descriptionId = useId();
  const prompts = Array.from(
    new Set(runs.flatMap((run) => run.samples.map((sample) => sample.prompt))),
  );
  const [prompt, setPrompt] = useState(
    () =>
      runs.find((run) => run.id === selectedRunId)?.samples[0]?.prompt ??
      prompts[0] ??
      "",
  );
  const [checkpoint, setCheckpoint] = useState<"best" | "latest">("latest");
  const [showBaseline, setShowBaseline] = useState(false);
  const selectedPrompt = prompts.includes(prompt) ? prompt : (prompts[0] ?? "");
  const hasBaseline = runs.some((run) => run.beforeTraining !== undefined);

  return (
    <section
      className="generation-lab"
      id="generation"
      aria-labelledby={`${promptId}-heading`}
    >
      <header className="generation-lab__heading">
        <div>
          <p className="generation-lab__eyebrow">GENERATION LAB</p>
          <h2 id={`${promptId}-heading`}>训练之后，模型写出了什么？</h2>
          <p className="generation-lab__description" id={descriptionId}>
            选择已记录的提示词与检查点，对照两次实验的真实续写。
          </p>
        </div>
        <span className="generation-lab__record-label">
          <span aria-hidden="true" />
          真实生成记录
        </span>
      </header>

      <div className="generation-lab__toolbar">
        <div className="generation-lab__prompt-control">
          <label htmlFor={promptId}>提示词</label>
          <div className="generation-lab__select-wrap">
            <select
              id={promptId}
              value={selectedPrompt}
              onChange={(event) => setPrompt(event.target.value)}
              aria-describedby={descriptionId}
              disabled={prompts.length === 0}
            >
              {prompts.length === 0 ? (
                <option value="">暂无已记录的提示词</option>
              ) : (
                prompts.map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))
              )}
            </select>
            <svg
              viewBox="0 0 16 16"
              width="16"
              height="16"
              fill="none"
              aria-hidden="true"
            >
              <path
                d="m4 6 4 4 4-4"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
        </div>

        <div className="generation-lab__checkpoint-control">
          <span id={checkpointId}>检查点</span>
          <div
            className="generation-lab__segmented"
            role="group"
            aria-labelledby={checkpointId}
          >
            {checkpointOptions.map((option) => (
              <button
                key={option.value}
                type="button"
                aria-pressed={checkpoint === option.value}
                onClick={() => setCheckpoint(option.value)}
              >
                {option.label}
                <span>{option.value}</span>
              </button>
            ))}
          </div>
        </div>

        {hasBaseline && (
          <label
            className="generation-lab__baseline-toggle"
            htmlFor={baselineId}
          >
            <input
              id={baselineId}
              type="checkbox"
              checked={showBaseline}
              onChange={(event) => setShowBaseline(event.target.checked)}
            />
            显示训练前对照
          </label>
        )}
      </div>

      {runs.length === 0 ? (
        <p className="generation-lab__empty">
          暂无生成记录。完成实验并保存样例后，可在这里查看模型的续写。
        </p>
      ) : (
        <div className="generation-lab__comparison">
          {runs.map((run) => {
            const sample = run.samples.find(
              (item) =>
                item.checkpoint === checkpoint &&
                item.prompt === selectedPrompt,
            );
            const isSelected = run.id === selectedRunId;
            const generatedCharacterCount = sample
              ? Array.from(sample.newText).length
              : 0;
            const matchRate =
              sample && generatedCharacterCount > 0
                ? sample.matchedTrainingCharacters / generatedCharacterCount
                : undefined;

            return (
              <article
                className={`generation-lab__run${isSelected ? " generation-lab__run--selected" : ""}`}
                key={run.id}
                aria-label={`${run.name}生成记录${isSelected ? "，当前选中模型" : ""}`}
              >
                <div className="generation-lab__run-heading">
                  <div>
                    <p className="generation-lab__run-caption">
                      {run.shortName}
                    </p>
                    <h3>{run.name}</h3>
                  </div>
                  {isSelected && (
                    <span className="generation-lab__selected-label">
                      当前模型
                    </span>
                  )}
                </div>

                <div
                  className="generation-lab__record"
                  key={`${run.id}-${checkpoint}-${selectedPrompt}`}
                  aria-live="polite"
                  aria-atomic="true"
                >
                  {sample ? (
                    <>
                      <div className="generation-lab__prompt">
                        <span>PROMPT</span>
                        <p>{sample.prompt}</p>
                      </div>
                      <div className="generation-lab__output-label">
                        <span>模型续写</span>
                        <span>第 {sample.step.toLocaleString("zh-CN")} 步</span>
                      </div>
                      {generatedCharacterCount > 0 ? (
                        <p
                          className="generation-lab__output"
                          tabIndex={0}
                          aria-label={`${run.shortName}续写全文，可滚动查看`}
                        >
                          {sample.newText}
                        </p>
                      ) : (
                        <p className="generation-lab__empty generation-lab__empty--inline">
                          这条记录没有新增文本。
                        </p>
                      )}
                      <div className="generation-lab__sample-meta">
                        <span>
                          <strong>
                            {sample.newTokenCount.toLocaleString("zh-CN")}
                          </strong>{" "}
                          tokens
                        </span>
                        <span className="generation-lab__cache-state">
                          <span
                            className={
                              sample.usedKvCache
                                ? "generation-lab__cache-dot generation-lab__cache-dot--active"
                                : "generation-lab__cache-dot"
                            }
                            aria-hidden="true"
                          />
                          KV Cache {sample.usedKvCache ? "已启用" : "未启用"}
                          {sample.usedKvCache && (
                            <span> · {formatCacheSize(sample.cacheBytes)}</span>
                          )}
                        </span>
                      </div>
                      <div className="generation-lab__overlap">
                        <div>
                          <span>与训练原文连续重合</span>
                          <strong>
                            {matchRate === undefined
                              ? "—"
                              : matchRate.toLocaleString("zh-CN", {
                                  style: "percent",
                                  maximumFractionDigits: 1,
                                })}
                          </strong>
                        </div>
                        <p>
                          {sample.matchedTrainingCharacters.toLocaleString(
                            "zh-CN",
                          )}
                          {" / "}
                          {generatedCharacterCount.toLocaleString("zh-CN")}
                          {" 字符 · 最长连续原文匹配"}
                        </p>
                      </div>
                    </>
                  ) : (
                    <p className="generation-lab__empty generation-lab__empty--sample">
                      这次实验没有保存该提示词在
                      {checkpoint === "best" ? "最佳" : "最终"}
                      检查点的生成样例。
                      <span>可切换提示词或检查点，查看其他真实记录。</span>
                    </p>
                  )}
                </div>

                {showBaseline && run.beforeTraining && (
                  <div className="generation-lab__baseline">
                    <div className="generation-lab__baseline-heading">
                      <span>训练前 · 随机初始化</span>
                      <span>
                        验证损失{" "}
                        {run.beforeTraining.validationLoss.toLocaleString(
                          "zh-CN",
                          {
                            minimumFractionDigits: 3,
                            maximumFractionDigits: 3,
                          },
                        )}
                      </span>
                    </div>
                    <p className="generation-lab__baseline-prompt">
                      提示词：{run.beforeTraining.prompt}
                    </p>
                    <p
                      className="generation-lab__baseline-text"
                      tabIndex={0}
                      aria-label={`${run.shortName}训练前生成全文，可滚动查看`}
                    >
                      {run.beforeTraining.text}
                    </p>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}

      <p className="generation-lab__footnote">
        <svg
          viewBox="0 0 16 16"
          width="16"
          height="16"
          fill="none"
          aria-hidden="true"
        >
          <circle
            cx="8"
            cy="8"
            r="5.75"
            stroke="currentColor"
            strokeWidth="1.2"
          />
          <path
            d="M8 7v4M8 4.8v.1"
            stroke="currentColor"
            strokeWidth="1.4"
            strokeLinecap="round"
          />
        </svg>
        <span>
          这里展示已保存的实验样例。原文重合率反映对训练文本的复现程度，不代表通用语言能力。
        </span>
      </p>
    </section>
  );
}
