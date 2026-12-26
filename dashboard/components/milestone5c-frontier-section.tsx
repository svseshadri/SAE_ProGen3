"use client";

import React, { useMemo } from "react";
import type * as echarts from "echarts";
import { AlertTriangle } from "lucide-react";
import { EChartsBox } from "@/components/echarts-box";
import type { Milestone5cPgvytkData } from "@/lib/schemas";

export function Milestone5cFrontierSection({ data }: { data: Milestone5cPgvytkData }) {
  const chartOption = useMemo<echarts.EChartsOption>(() => {
    const doses = [-12, -8, -4, 0, 4, 8, 12];
    const findRow = (ctype: string, d: number) => {
      if (d === 0) return data.dose_sweep.find((r) => r.condition_type === "baseline");
      return data.dose_sweep.find((r) => r.condition_type === ctype && Number(r.dose_sigma) === d);
    };

    const tgtRate = doses.map((d) => {
      const r = findRow("target", d);
      return r ? Number((100 * Number(r.pgvytk_rate ?? 0)).toFixed(1)) : null;
    });
    const orthRate = doses.map((d) => {
      const r = findRow("matched_orthogonal", d);
      return r ? Number((100 * Number(r.pgvytk_rate ?? 0)).toFixed(1)) : null;
    });
    const tgtNll = doses.map((d) => {
      const r = findRow("target", d);
      return r ? Number(Number(r.delta_suffix_nll ?? 0).toFixed(3)) : null;
    });

    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 52, right: 56, top: 38, bottom: 40 },
      xAxis: {
        type: "category",
        data: doses.map((d) => (d === 0 ? "0σ" : `${d > 0 ? "+" : ""}${d}σ`)),
        name: "Steering Dose (× σ_active)",
        nameLocation: "middle",
        nameGap: 24,
      },
      yAxis: [
        { type: "value", name: "PGVYTK Consensus (%)", min: 0, max: 100 },
        { type: "value", name: "Local ΔNLL_suffix", position: "right" },
      ],
      series: [
        {
          name: "PGVYTK z[24707] Target (%)",
          type: "line",
          data: tgtRate,
          symbolSize: 8,
          lineStyle: { width: 2.5, color: "#635BFF" },
          itemStyle: { color: "#635BFF" },
        },
        {
          name: "Matched Orthogonal (%)",
          type: "line",
          data: orthRate,
          symbolSize: 7,
          lineStyle: { width: 2, type: "dashed", color: "#94A3B8" },
          itemStyle: { color: "#94A3B8" },
        },
        {
          name: "Target ΔNLL_suffix",
          type: "bar",
          yAxisIndex: 1,
          barWidth: 16,
          data: tgtNll,
          itemStyle: { color: "rgba(245, 158, 11, 0.35)", borderRadius: [3, 3, 0, 0] },
        },
      ],
    };
  }, [data.dose_sweep]);

  return (
    <section id="milestone5c-frontier" className="atlas-card p-6 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="text-xs font-mono uppercase tracking-wider text-amber-600 dark:text-amber-400">
            Milestone 5C · Preregistered Negative Control
          </div>
          <h2 className="text-lg font-semibold text-[var(--text-primary)] mt-0.5">
            Milestone 5C — PGVYTK z[24707] Frontier Gate (Stage 2 AF3 Cleanly Skipped)
          </h2>
        </div>
        <span className="px-2.5 py-1 rounded-full text-xs font-mono font-semibold border border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300">
          GATE FAILED · AF3 NOT RUN
        </span>
      </div>

      <div className="rounded-xl border border-amber-500/25 bg-amber-500/5 p-3.5 flex items-start gap-2.5 text-xs text-[var(--text-secondary)]">
        <AlertTriangle className="h-4 w-4 text-amber-500 shrink-0 mt-0.5" />
        <p className="leading-relaxed">
          Despite strong observational fidelity on held-out M3B proteases (<span className="font-mono text-[var(--text-primary)]">r = {data.observational_m3b_r.toFixed(4)}</span>),
          strict <span className="font-mono">B = 1</span> prefix-completion steering before <span className="font-mono">Pro225</span> (<span className="font-mono">+25 AA</span>, <span className="font-mono">n = 192</span>/cond)
          did not clear the preregistered directional gate (<span className="font-mono">p_base &lt; 0.01</span> AND <span className="font-mono">p_orth &lt; 0.01</span>):
          <span className="font-mono text-[var(--text-primary)]"> +12σ</span> reached <span className="font-mono">57.8%</span> vs. <span className="font-mono">68.8%</span> orthogonal (<span className="font-mono">p_orth = 0.0341 &gt; 0.01</span>),
          while <span className="font-mono">−8σ / −12σ</span> preserved the motif only relative to orthogonal destruction without exceeding the <span className="font-mono">74.5%</span> baseline. Per protocol, Stage 2 AlphaFold 3 folding was skipped.
        </p>
      </div>

      <EChartsBox option={chartOption} height={320} title="PGVYTK z[24707] Frontier Dose-Response" />
    </section>
  );
}
