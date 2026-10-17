import { useState } from "react";
import { Search, ArrowRight } from "lucide-react";
import type { LifecycleEvaluation } from "../lib/lifecycle-types";

export default function LifecycleEvaluationPanel({ evaluation }: { evaluation: LifecycleEvaluation }) {
  const [category, setCategory] = useState("all");
  const [query, setQuery] = useState("");
  const [result, setResult] = useState("all");
  const [page, setPage] = useState(0);
  const categoryName = (id: string) => evaluation.categories.find((item) => item.id === id)?.name ?? id;
  const rows = evaluation.rows.filter((row) => {
    const matchesCategory = category === "all" || row.category === category;
    const matchesQuery = `${row.question} ${row.reference} ${row.previous.answer} ${row.optimized.answer} ${categoryName(row.category)}`.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase());
    const matchesResult = result === "all" || (result === "unmatched" && !row.optimized.matched) || (result === "gained" && !row.previous.matched && row.optimized.matched);
    return matchesCategory && matchesQuery && matchesResult;
  });
  const pageSize = 12;
  const lastPage = Math.max(0, Math.ceil(rows.length / pageSize) - 1);
  const safePage = Math.min(page, lastPage);
  const visibleRows = rows.slice(safePage * pageSize, (safePage + 1) * pageSize);

  return <div className="lifecycle-evaluation">
    <div className="lifecycle-evaluation__summary">
      <div><span>冻结参考答案匹配</span><div className="lifecycle-evaluation__score"><span>{evaluation.previousMatches}<small>/{evaluation.total}</small></span><ArrowRight size={24} /><strong>{evaluation.optimizedMatches}<small>/{evaluation.total}</small></strong></div><p>上一版短问答 → 优化后短问答</p></div>
      <div className="lifecycle-evaluation__meaning"><strong>进步已经出现，泛化仍然有限。</strong><p>这是本批问题按固定规则的参考答案匹配数。合理的不同说法也可能未匹配，不能当作通用对话准确率。</p><span>正常结束回答：{evaluation.previousStops}/{evaluation.total} → {evaluation.optimizedStops}/{evaluation.total}</span></div>
    </div>
    <div className="lifecycle-evaluation__categories" aria-label="按问题类别比较匹配数">
      {evaluation.categories.map((item) => <button key={item.id} type="button" aria-pressed={category === item.id} onClick={() => { setCategory(category === item.id ? "all" : item.id); setPage(0); }}>
        <span>{item.name}</span><span className="lifecycle-evaluation__bars"><i style={{ width: `${item.total ? item.previousMatches / item.total * 100 : 0}%` }} /><i style={{ width: `${item.total ? item.optimizedMatches / item.total * 100 : 0}%` }} /></span><strong>{item.previousMatches} → {item.optimizedMatches}<small> / {item.total}</small></strong>
      </button>)}
    </div>
    <p className="lifecycle-footnote">灰色为上一版，绿色为优化后；点击类别筛选逐题输出。柱长按该类别题数计算。</p>
    <div className="lifecycle-question-tools">
      <label className="lifecycle-search"><span className="visually-hidden">搜索问题与答案</span><Search size={16} /><input type="search" placeholder="搜索问题或真实回答" value={query} onChange={(event) => { setQuery(event.target.value); setPage(0); }} /></label>
      <label><span className="visually-hidden">问题类别</span><select aria-label="问题类别" value={category} onChange={(event) => { setCategory(event.target.value); setPage(0); }}><option value="all">全部类别</option>{evaluation.categories.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label>
      <label><span className="visually-hidden">匹配情况</span><select aria-label="匹配情况" value={result} onChange={(event) => { setResult(event.target.value); setPage(0); }}><option value="all">全部输出</option><option value="unmatched">优化后未匹配</option><option value="gained">优化后新增匹配</option></select></label>
    </div>
    <div className="lifecycle-question-count" aria-live="polite"><strong>{rows.length}</strong> 道符合筛选的问题<span>真实输出保留原文；未匹配需结合语义复核。</span></div>
    <div className="lifecycle-question-list">
      {visibleRows.map((row) => <article className="lifecycle-question" key={row.id}>
        <div className="lifecycle-question__heading"><span>{categoryName(row.category)}</span><h4>{row.question}</h4></div>
        <div className="lifecycle-question__answers">
          <div><span>上一版 <b className={row.previous.matched ? "is-match" : ""}>{row.previous.matched ? "已匹配" : "未匹配"}</b></span><p>{row.previous.answer || "（空回答）"}</p><small>{row.previous.stopped ? "EOS 正常结束" : "未以 EOS 结束"}</small></div>
          <div className={row.optimized.matched ? "lifecycle-question__improved" : ""}><span>优化后 <b className={row.optimized.matched ? "is-match" : ""}>{row.optimized.matched ? "已匹配" : "未匹配"}</b></span><p>{row.optimized.answer || "（空回答）"}</p><small>{row.optimized.stopped ? "EOS 正常结束" : "未以 EOS 结束"}</small></div>
        </div>
        <p className="lifecycle-question__reference"><span>冻结参考</span>{row.reference}</p>
      </article>)}
      {rows.length === 0 && <div className="lifecycle-empty">没有符合筛选条件的问题。可以修改搜索词或切回全部输出。</div>}
    </div>
    <div className="lifecycle-pagination"><span>第 {safePage + 1} / {lastPage + 1} 页 · 每页 {pageSize} 题</span><div><button type="button" disabled={safePage === 0} onClick={() => setPage(safePage - 1)}>上一页</button><button type="button" disabled={safePage === lastPage} onClick={() => setPage(safePage + 1)}>下一页</button></div></div>
    <details className="lifecycle-details"><summary>查看测试隔离方式与评分依据</summary><dl>
      <div><dt>选模依据</dt><dd>{evaluation.selectionMetric}</dd></div>
      <div><dt>训练 / 开发问题精确重合</dt><dd>{evaluation.overlap === null ? "未记录" : `${evaluation.overlap} 条`}</dd></div>
      <div><dt>是否先选模再测试</dt><dd>{evaluation.selectionBeforeTest === null ? "未记录" : evaluation.selectionBeforeTest ? "是" : "否"}</dd></div>
      <div><dt>题目冻结时间</dt><dd>{evaluation.frozenAt ?? "未记录"}</dd></div>
      <div><dt>检查点选择时间</dt><dd>{evaluation.selectedAt ?? "未记录"}</dd></div>
      <div><dt>测试时间</dt><dd>{evaluation.evaluatedAt ?? "未记录"}</dd></div>
      <div><dt>测试 SHA-256</dt><dd>{evaluation.testSha256 ?? "未记录"}</dd></div>
      <div><dt>评分清单 SHA-256</dt><dd>{evaluation.manifestSha256 ?? "未记录"}</dd></div>
    </dl>{evaluation.notes.map((note) => <p key={note}>{note}</p>)}</details>
  </div>;
}
