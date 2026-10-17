import { useEffect, useState } from "react";
import { FlaskConical } from "lucide-react";
import { matchesEvaluationPair, parseCommonEvaluation } from "../lib/common-evaluation";
import type { CommonEvaluationReport } from "../lib/common-evaluation";
import "./CommonEvaluation.css";

export default function CommonEvaluation({ runIds }: { runIds: readonly string[] }) {
  const [report, setReport] = useState<CommonEvaluationReport | null>(null);
  const [leftId, rightId] = runIds;

  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    setReport(null);
    if (!leftId || !rightId || leftId === rightId) return () => controller.abort();
    async function load() {
      let matched = false;
      try {
        const response = await fetch("/data/chinese-evaluation.json", { signal: controller.signal, cache: "no-store" });
        // Only the recorded experiment has a common, offline evaluation.
        if (!response.ok) return;
        const parsed = parseCommonEvaluation(await response.json());
        if (!controller.signal.aborted) {
          setReport(parsed);
          matched = matchesEvaluationPair(parsed, [leftId, rightId]);
        }
      } catch {
        // Optional evidence never replaces the live metrics or interrupts training.
      } finally {
        if (!controller.signal.aborted && !matched) timer = setTimeout(() => void load(), 15000);
      }
    }
    void load();
    return () => {
      controller.abort();
      if (timer !== undefined) clearTimeout(timer);
    };
  }, [leftId, rightId]);

  if (!report || !matchesEvaluationPair(report, runIds)) return null;
  const runs = runIds.flatMap((id) => report.runs.filter((run) => run.id === id));
  return <section className="common-evaluation" aria-label="相同中文验证集评测">
    <div className="common-evaluation__heading"><FlaskConical size={16} /><div>
      <h3>在同一份未见中文文本上，重新比较。</h3>
      <p>《红楼梦》末 10% · {report.characters.toLocaleString("zh-CN")} 字符 · 两组均未参与训练</p>
    </div><span>真实检查点评测</span></div>
    <div className="common-evaluation__scores">{runs.map((run, side) => <article key={run.id}>
      <p><i className={`common-evaluation__dot common-evaluation__dot--${side}`} />{run.name}</p>
      <dl><div><dt>共同验证 Loss</dt><dd>{run.loss.toFixed(4)}</dd></div>
        <div><dt>共同验证困惑度</dt><dd>{run.perplexity.toLocaleString("zh-CN", { maximumFractionDigits: 1 })}</dd></div></dl>
      <span>latest · 第 {run.step.toLocaleString("zh-CN")} 步 · {run.parameters.toLocaleString("zh-CN")} 参数</span>
    </article>)}</div>
    <p className="common-evaluation__method">相同 {report.vocabulary.toLocaleString("zh-CN")} 词元词表、64 字符上下文、非重叠窗口，共评估 {report.evaluatedTargets.toLocaleString("zh-CN")} 个目标（完整窗口覆盖 {(report.coverage * 100).toFixed(0)}%；末尾 {report.trailingTargets} 个目标不构成窗口）。未登录字符 {report.unknownTokens.toLocaleString("zh-CN")} 个（{(report.unknownRate * 100).toFixed(3)}%）。指标衡量这份小说文本的预测能力，续写质量仍需结合下方样本判断。</p>
  </section>;
}
