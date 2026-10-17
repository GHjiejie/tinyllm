import { useId, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent } from "react";
import "./TrainingChart.css";

export type Metric =
  | "loss"
  | "perplexity"
  | "throughput"
  | "learningRate"
  | "gradientNorm"
  | "memory";

export type ChartRun = {
  id: string;
  name: string;
  training: {
    step: number;
    loss: number;
    perplexity: number;
    learningRate: number;
    gradientNorm: number;
    tokensPerSecond: number;
    memoryBytes: number | null;
  }[];
  validation: { step: number; loss: number; perplexity: number }[];
};

type TrainingChartProps = {
  runs: ChartRun[];
  selectedRunId: string;
  metric: Metric;
  step: number;
  compare: boolean;
  maxSteps?: number;
};

type Point = { step: number; value: number };
type Series = {
  id: string;
  name: string;
  color: string;
  validation: boolean;
  selected: boolean;
  points: Point[];
};

const WIDTH = 900;
const HEIGHT = 310;
const PLOT = { left: 60, right: 22, top: 22, bottom: 49 };
const PRIMARY = "#159d80";
const VALIDATION = "#ec9750";
const COMPARISON_COLORS = ["#8195b1", "#a49bb8", "#b5a58a"];

const metricLabels: Record<Metric, string> = {
  loss: "Loss",
  perplexity: "困惑度",
  throughput: "Token / 秒",
  learningRate: "学习率",
  gradientNorm: "梯度范数",
  memory: "内存 · MB",
};

function trainingValue(
  point: ChartRun["training"][number],
  metric: Metric,
): number | null {
  if (metric === "throughput") return point.tokensPerSecond;
  if (metric === "memory")
    return point.memoryBytes === null ? null : point.memoryBytes / 1024 ** 2;
  return point[metric];
}

function formatValue(value: number, metric: Metric, compact = false): string {
  if (metric === "learningRate")
    return value === 0 ? "0" : value.toExponential(1);
  if (metric === "memory")
    return `${value.toLocaleString("en-US", { maximumFractionDigits: compact ? 0 : 1 })}${compact ? "" : " MB"}`;
  if (metric === "throughput") {
    const count =
      compact && value >= 1000
        ? `${(value / 1000).toFixed(value >= 10000 ? 0 : 1)}k`
        : Math.round(value).toLocaleString("en-US");
    return `${count}${compact ? "" : " tok/s"}`;
  }
  if (value >= 10000) return `${(value / 1000).toFixed(1)}k`;
  if (value >= 100) return value.toFixed(compact ? 0 : 1);
  return value.toFixed(compact ? 1 : 3);
}

function pointsFor(
  run: ChartRun,
  metric: Metric,
  validation: boolean,
): Point[] {
  if (validation) {
    if (metric !== "loss" && metric !== "perplexity") return [];
    return run.validation
      .map((point) => ({ step: point.step, value: point[metric] }))
      .filter(
        (point) => Number.isFinite(point.value) && Number.isFinite(point.step),
      )
      .sort((a, b) => a.step - b.step);
  }
  return run.training
    .flatMap((point) => {
      const value = trainingValue(point, metric);
      return value === null ||
        !Number.isFinite(value) ||
        !Number.isFinite(point.step)
        ? []
        : [{ step: point.step, value }];
    })
    .sort((a, b) => a.step - b.step);
}

export default function TrainingChart({
  runs,
  selectedRunId,
  metric,
  step = 500,
  compare,
  maxSteps = 500,
}: TrainingChartProps) {
  const chartRef = useRef<SVGSVGElement>(null);
  const [inspectedStep, setInspectedStep] = useState<number | null>(null);
  const [hasFocus, setHasFocus] = useState(false);
  const instanceId = useId().replace(/:/g, "");
  const selectedRun = runs.find((run) => run.id === selectedRunId);
  const visibleRuns = runs.filter((run) => run.id === selectedRunId || compare);
  const supportsValidation = metric === "loss" || metric === "perplexity";
  const series: Series[] = visibleRuns.flatMap((run, index) => {
    const selected = run.id === selectedRunId;
    const color = selected
      ? PRIMARY
      : COMPARISON_COLORS[index % COMPARISON_COLORS.length];
    const train: Series = {
      id: `${run.id}-training`,
      name: selected ? "训练集" : run.name,
      color,
      validation: false,
      selected,
      points: pointsFor(run, metric, false),
    };
    return supportsValidation
      ? [
          train,
          {
            id: `${run.id}-validation`,
            name: selected ? "验证集" : `${run.name} · 验证`,
            color: selected ? VALIDATION : color,
            validation: true,
            selected,
            points: pointsFor(run, metric, true),
          },
        ]
      : [train];
  });
  const chartSeries = series.map((item) => ({
    ...item,
    points: item.points.filter((point) => point.step <= step),
  }));
  const allPoints = series.flatMap((item) => item.points);
  const displayedPoints = chartSeries.flatMap((item) => item.points);
  const primaryPoints =
    chartSeries.find((item) => item.selected && !item.validation)?.points ?? [];
  const maxStep = Math.max(
    1,
    maxSteps,
    ...allPoints.map((point) => point.step),
  );
  const maxValue = Math.max(0, ...allPoints.map((point) => point.value));
  const minValue = Math.min(0, ...allPoints.map((point) => point.value));
  const valueSpan = maxValue - minValue || 1;
  const yMin = minValue < 0 ? minValue - valueSpan * 0.05 : 0;
  const yMax = maxValue > 0 ? maxValue + valueSpan * 0.1 : 1;
  const plotWidth = WIDTH - PLOT.left - PLOT.right;
  const plotHeight = HEIGHT - PLOT.top - PLOT.bottom;
  const x = (value: number) => PLOT.left + (value / maxStep) * plotWidth;
  const y = (value: number) =>
    PLOT.top + (1 - (value - yMin) / (yMax - yMin)) * plotHeight;
  const pathFor = (points: Point[]) =>
    points
      .map(
        (point, index) =>
          `${index === 0 ? "M" : "L"} ${x(point.step)} ${y(point.value)}`,
      )
      .join(" ");
  const inspectedPoint =
    inspectedStep === null
      ? undefined
      : primaryPoints.reduce<Point | undefined>(
          (nearest, point) =>
            !nearest ||
            Math.abs(point.step - inspectedStep) <
              Math.abs(nearest.step - inspectedStep)
              ? point
              : nearest,
          undefined,
        );
  const tooltipRows = inspectedPoint
    ? chartSeries.flatMap((item) => {
        const point = item.points.find(
          (candidate) => candidate.step === inspectedPoint.step,
        );
        return point ? [{ ...item, point }] : [];
      })
    : [];
  const tooltipDescription = inspectedPoint
    ? `第 ${inspectedPoint.step} 步。${tooltipRows.map((row) => `${row.name}，${metricLabels[metric]} ${formatValue(row.point.value, metric)}`).join("；")}`
    : "";
  const tooltipWidth = 208;
  const tooltipHeight = 46 + tooltipRows.length * 24;
  const tooltipX = inspectedPoint
    ? Math.min(
        WIDTH - tooltipWidth - 8,
        Math.max(
          8,
          x(inspectedPoint.step) +
            (x(inspectedPoint.step) > WIDTH * 0.65 ? -tooltipWidth - 16 : 16),
        ),
      )
    : 0;
  const tooltipY = inspectedPoint
    ? Math.max(
        8,
        Math.min(
          HEIGHT - tooltipHeight - 8,
          y(inspectedPoint.value) - tooltipHeight / 2,
        ),
      )
    : 0;
  const latestPoint = primaryPoints[primaryPoints.length - 1];

  function inspectPointer(event: PointerEvent<SVGSVGElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const chartX = ((event.clientX - bounds.left) / bounds.width) * WIDTH;
    const targetStep = ((chartX - PLOT.left) / plotWidth) * maxStep;
    setInspectedStep(Math.min(step, Math.max(0, targetStep)));
  }

  function inspectKeyboard(event: KeyboardEvent<SVGSVGElement>) {
    if (
      !["ArrowLeft", "ArrowRight", "Home", "End", "Escape"].includes(event.key)
    )
      return;
    event.preventDefault();
    if (event.key === "Escape") {
      setInspectedStep(null);
      return;
    }
    if (!primaryPoints.length) return;
    const currentIndex = inspectedPoint
      ? primaryPoints.findIndex((point) => point.step === inspectedPoint.step)
      : primaryPoints.length - 1;
    const targetIndex =
      event.key === "Home"
        ? 0
        : event.key === "End"
          ? primaryPoints.length - 1
          : Math.max(
              0,
              Math.min(
                primaryPoints.length - 1,
                currentIndex + (event.key === "ArrowLeft" ? -1 : 1),
              ),
            );
    setInspectedStep(primaryPoints[targetIndex].step);
    revealPoint(primaryPoints[targetIndex]);
  }

  function revealPoint(point: Point) {
    const svg = chartRef.current;
    const viewport = svg?.parentElement;
    if (!svg || !viewport) return;
    const position =
      (x(point.step) / WIDTH) * svg.getBoundingClientRect().width;
    if (
      position < viewport.scrollLeft + 28 ||
      position > viewport.scrollLeft + viewport.clientWidth - 28
    ) {
      viewport.scrollLeft = Math.max(0, position - viewport.clientWidth / 2);
    }
  }

  return (
    <div className="training-chart">
      <div className="training-chart__legend" aria-label="图例">
        {chartSeries
          .filter((item) => item.points.length > 0)
          .map((item) => (
            <span className="training-chart__legend-item" key={item.id}>
              <svg
                width="20"
                height="10"
                viewBox="0 0 20 10"
                aria-hidden="true"
              >
                <line
                  x1="1"
                  x2="19"
                  y1="5"
                  y2="5"
                  stroke={item.color}
                  strokeWidth="2"
                  strokeDasharray={item.validation ? "4 3" : undefined}
                  strokeLinecap="round"
                />
              </svg>
              {item.name}
            </span>
          ))}
        {latestPoint && (
          <span className="training-chart__current">
            当前 <strong>{formatValue(latestPoint.value, metric)}</strong>
          </span>
        )}
      </div>
      {displayedPoints.length === 0 ? (
        <div className="training-chart__empty">
          <svg
            width="38"
            height="38"
            viewBox="0 0 38 38"
            fill="none"
            aria-hidden="true"
          >
            <path
              d="M7 7v24h25M11 25l6-8 7 4 7-12"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          <strong>
            {metric === "memory" && allPoints.length === 0
              ? "这次训练未记录内存指标"
              : "等待第一个记录点"}
          </strong>
          <span>图表只展示训练日志中实际记录的数据。</span>
        </div>
      ) : (
        <div className="training-chart__viewport">
          <svg
            ref={chartRef}
            className="training-chart__canvas"
            viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
            role="img"
            tabIndex={0}
            aria-label={`${selectedRun?.name ?? "训练"}的${metricLabels[metric]}曲线，记录截至第 ${step} 步。使用左右方向键查看真实记录点。`}
            aria-describedby={`${instanceId}-help${inspectedPoint ? ` ${instanceId}-tooltip` : ""}`}
            onPointerMove={inspectPointer}
            onPointerLeave={() => {
              if (!hasFocus) setInspectedStep(null);
            }}
            onFocus={() => {
              setHasFocus(true);
              setInspectedStep(latestPoint?.step ?? null);
              if (latestPoint) revealPoint(latestPoint);
            }}
            onBlur={() => {
              setHasFocus(false);
              setInspectedStep(null);
            }}
            onKeyDown={inspectKeyboard}
          >
            <defs>
              <linearGradient
                id={`${instanceId}-fill`}
                x1="0"
                y1="0"
                x2="0"
                y2="1"
              >
                <stop offset="0%" stopColor={PRIMARY} stopOpacity="0.1" />
                <stop offset="100%" stopColor={PRIMARY} stopOpacity="0.006" />
              </linearGradient>
              <clipPath id={`${instanceId}-clip`}>
                <rect
                  x={PLOT.left - 4}
                  y={PLOT.top - 4}
                  width={plotWidth + 8}
                  height={plotHeight + 8}
                />
              </clipPath>
            </defs>
            {[0, 1, 2, 3, 4].map((index) => {
              const value = yMin + ((yMax - yMin) * index) / 4;
              return (
                <g key={index}>
                  <line
                    className="training-chart__grid"
                    x1={PLOT.left}
                    y1={y(value)}
                    x2={WIDTH - PLOT.right}
                    y2={y(value)}
                  />
                  <text
                    className="training-chart__tick"
                    x={PLOT.left - 13}
                    y={y(value) + 4}
                    textAnchor="end"
                  >
                    {formatValue(value, metric, true)}
                  </text>
                </g>
              );
            })}
            {[0, 1, 2, 3, 4, 5].map((index) => {
              const value = (maxStep * index) / 5;
              return (
                <g key={index}>
                  <line
                    className="training-chart__grid training-chart__grid--vertical"
                    x1={x(value)}
                    y1={PLOT.top}
                    x2={x(value)}
                    y2={HEIGHT - PLOT.bottom}
                  />
                  <text
                    className="training-chart__tick"
                    x={x(value)}
                    y={HEIGHT - PLOT.bottom + 23}
                    textAnchor="middle"
                  >
                    {Math.round(value).toLocaleString("en-US")}
                  </text>
                </g>
              );
            })}
            <text
              className="training-chart__axis-label"
              x={WIDTH - PLOT.right}
              y={HEIGHT - 5}
              textAnchor="end"
            >
              训练步数 / step
            </text>
            <g clipPath={`url(#${instanceId}-clip)`}>
              {chartSeries
                .filter((item) => item.points.length > 0)
                .sort((a, b) => Number(a.selected) - Number(b.selected))
                .map((item) => {
                  const first = item.points[0];
                  const last = item.points[item.points.length - 1];
                  return (
                    <g key={item.id}>
                      {item.selected &&
                        !item.validation &&
                        item.points.length > 1 && (
                          <path
                            d={`${pathFor(item.points)} L ${x(last.step)} ${y(0)} L ${x(first.step)} ${y(0)} Z`}
                            fill={`url(#${instanceId}-fill)`}
                          />
                        )}
                      <path
                        d={pathFor(item.points)}
                        fill="none"
                        stroke={item.color}
                        strokeWidth={item.selected ? 2.4 : 1.7}
                        strokeDasharray={item.validation ? "6 5" : undefined}
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        opacity={item.selected ? 1 : 0.75}
                      />
                      <circle
                        cx={x(last.step)}
                        cy={y(last.value)}
                        r={item.selected ? 4 : 3}
                        fill={item.color}
                        stroke="white"
                        strokeWidth="2"
                      />
                    </g>
                  );
                })}
            </g>
            {inspectedPoint && (
              <g
                className="training-chart__inspection"
                pointerEvents="none"
                aria-hidden="true"
              >
                <line
                  x1={x(inspectedPoint.step)}
                  x2={x(inspectedPoint.step)}
                  y1={PLOT.top}
                  y2={HEIGHT - PLOT.bottom}
                  stroke="#a0adb3"
                  strokeWidth="1"
                  strokeDasharray="3 4"
                />
                <circle
                  cx={x(inspectedPoint.step)}
                  cy={y(inspectedPoint.value)}
                  r="6"
                  fill="white"
                  stroke={PRIMARY}
                  strokeWidth="2.5"
                />
                <g transform={`translate(${tooltipX}, ${tooltipY})`}>
                  <rect
                    className="training-chart__tooltip-box"
                    width={tooltipWidth}
                    height={tooltipHeight}
                    rx="10"
                  />
                  <text className="training-chart__tooltip-step" x="14" y="25">
                    STEP {inspectedPoint.step.toLocaleString("en-US")}
                  </text>
                  {tooltipRows.map((row, index) => (
                    <g
                      key={row.id}
                      transform={`translate(14, ${47 + index * 24})`}
                    >
                      <circle cx="3" cy="-4" r="3" fill={row.color} />
                      <text className="training-chart__tooltip-label" x="13">
                        {row.name.length > 11
                          ? `${row.name.slice(0, 10)}…`
                          : row.name}
                      </text>
                      <text
                        className="training-chart__tooltip-value"
                        x={tooltipWidth - 28}
                        textAnchor="end"
                      >
                        {formatValue(row.point.value, metric)}
                      </text>
                    </g>
                  ))}
                </g>
              </g>
            )}
          </svg>
        </div>
      )}
      <span className="training-chart__sr-only" id={`${instanceId}-help`}>
        悬停查看记录点；聚焦后使用左右方向键切换，Home 和 End 跳转首尾，Escape
        关闭提示。
      </span>
      <span
        className="training-chart__sr-only"
        id={`${instanceId}-tooltip`}
        role="tooltip"
        aria-live="polite"
      >
        {tooltipDescription}
      </span>
    </div>
  );
}
