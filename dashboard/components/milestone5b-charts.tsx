"use client";

import React, { useMemo } from "react";
import type * as echarts from "echarts";
import { EChartsBox } from "@/components/echarts-box";
import type { Milestone5bVal213Data } from "@/lib/schemas";

const DOSES = [-12, -8, -4, 0, 4, 8, 12] as const;

export function Milestone5bCharts({ data }: { data: Milestone5bVal213Data }) {
  const frontierParsed = useMemo(() => {
    const baseRow = data.stage1_frontier.find((r) => r.condition_type === "baseline");
    const baseSwg = Number(baseRow?.swg_rate ?? 0.6094) * 100;

    const getRow = (ctype: string, dose: number) =>
      data.stage1_frontier.find(
        (r) => r.condition_type === ctype && Math.abs(Number(r.dose_sigma) - dose) < 1e-6
      );

    const tSwg: number[] = [];
    const oSwg: number[] = [];
    const tSuf: number[] = [];
    const oSuf: number[] = [];

    for (const d of DOSES) {
      if (d === 0) {
        tSwg.push(Number(baseSwg.toFixed(1)));
        oSwg.push(Number(baseSwg.toFixed(1)));
        tSuf.push(0);
        oSuf.push(0);
      } else {
        const tr = getRow("target", d);
        const orr = getRow("matched_orthogonal", d);
        tSwg.push(Number((Number(tr?.swg_rate ?? 0) * 100).toFixed(1)));
        oSwg.push(Number((Number(orr?.swg_rate ?? 0) * 100).toFixed(1)));
        tSuf.push(Number(Number(tr?.delta_suffix_nll ?? 0).toFixed(4)));
        oSuf.push(Number(Number(orr?.delta_suffix_nll ?? 0).toFixed(4)));
      }
    }
    return { baseSwg, tSwg, oSwg, tSuf, oSuf };
  }, [data.stage1_frontier]);

  const frontierOption = useMemo<echarts.EChartsOption>(() => {
    const labels = DOSES.map((d) => (d === 0 ? "0σ" : `${d > 0 ? "+" : ""}${d}σ`));
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 10.5 } },
      grid: { left: 48, right: 50, top: 36, bottom: 36 },
      xAxis: { type: "category", data: labels, axisLabel: { fontSize: 10.5 } },
      yAxis: [
        {
          type: "value",
          name: "[S/T]WG (%)",
          min: 20,
          max: 88,
          nameTextStyle: { fontSize: 10.5 },
          axisLabel: { fontSize: 10 },
        },
        {
          type: "value",
          name: "ΔNLL_suffix",
          min: -0.05,
          max: 0.55,
          nameTextStyle: { fontSize: 10.5 },
          axisLabel: { fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "Val213 Target SWG (%)",
          type: "line",
          symbol: "circle",
          symbolSize: 7,
          lineStyle: { width: 2.5, color: "#4F46E5" },
          itemStyle: { color: "#4F46E5" },
          data: frontierParsed.tSwg,
        },
        {
          name: "Matched Orth SWG (%)",
          type: "line",
          symbol: "rect",
          symbolSize: 6,
          lineStyle: { width: 1.9, type: "dashed", color: "#94A3B8" },
          itemStyle: { color: "#94A3B8" },
          data: frontierParsed.oSwg,
        },
        {
          name: "Target ΔNLL_suffix",
          type: "bar",
          yAxisIndex: 1,
          barWidth: 16,
          itemStyle: { color: "rgba(245, 158, 11, 0.35)", borderColor: "#D97706", borderWidth: 1 },
          data: frontierParsed.tSuf,
        },
      ],
    };
  }, [frontierParsed]);

  const swgRmsdOption = useMemo<echarts.EChartsOption>(() => {
    const order = ["alpha_0", "target_minus8s", "orth_minus8s", "target_plus8s", "orth_plus8s"] as const;
    const labels = ["Baseline (α=0)", "Target −8σ", "Orth −8σ", "Target +8σ", "Orth +8σ"];
    const colors = ["#64748B", "#4F46E5", "#F59E0B", "#DC2626", "#0EA5E9"];
    const rmsdVals = order.map((k, i) => ({
      value: data.condition_summary[k]?.swg213_217_ca_rmsd_vs_wt?.median ?? 0,
      itemStyle: { color: colors[i], borderRadius: [5, 5, 0, 0] },
    }));
    const plddtVals = order.map((k) => data.condition_summary[k]?.local_window_plddt?.mean ?? 0);

    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { top: 0, textStyle: { fontSize: 10.5 } },
      grid: { left: 48, right: 50, top: 36, bottom: 36 },
      xAxis: { type: "category", data: labels, axisLabel: { fontSize: 10.5, interval: 0 } },
      yAxis: [
        {
          type: "value",
          name: "SWG216 RMSD (Å)",
          min: 0,
          max: 0.28,
          nameTextStyle: { fontSize: 10.5 },
          axisLabel: { fontSize: 10 },
        },
        {
          type: "value",
          name: "Local pLDDT (mean)",
          min: 70,
          max: 90,
          nameTextStyle: { fontSize: 10.5 },
          axisLabel: { fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "SWG216 (213–217) RMSD Median (Å)",
          type: "bar",
          barWidth: 30,
          data: rmsdVals,
        },
        {
          name: "Local 25-AA pLDDT Mean",
          type: "line",
          yAxisIndex: 1,
          symbol: "circle",
          symbolSize: 8,
          lineStyle: { width: 2.2, color: "#0F172A" },
          itemStyle: { color: "#0F172A" },
          data: plddtVals,
        },
      ],
    };
  }, [data.condition_summary]);

  return (
    <div className="grid lg:grid-cols-2 gap-5">
      <EChartsBox
        option={frontierOption}
        height={320}
        title="Stage 1: Val213 z[6413] Inverted Bipolar SWG Frontier (n = 192 / cond)"
        subtitle="Target −8σ boosts [S/T]WG +14.6 pp above baseline (75.5% vs 60.9%, p=3.0e-3) & +32.3 pp vs orth (43.2%, p=1.52e-10) at ΔNLL_suffix=+0.0058; +12σ suppresses to 39.6% vs 62.0% orth (p=1.68e-5)."
        exportName="milestone5b_val213_stage1_frontier"
        csvRows={data.stage1_frontier}
        footer="Inverted polarity matches Gate F Part 1 global +6σ amplification (Δlogit = −0.834). Both ±8σ arms stay below the +0.25 local fluency cap (0.0% degeneracy)."
      />
      <EChartsBox
        option={swgRmsdOption}
        height={320}
        title="Stage 2: SWG216 β-Strand Cα RMSD & Local 25-AA pLDDT (84 AF3 Folds)"
        subtitle="Target −8σ tightens SWG216 strand RMSD vs Orth −8σ (0.120 vs 0.187 Å, paired perm p=0.0288); Target +8σ shifts RMSD vs α=0 (0.167 vs 0.119 Å, p=0.0472) while preserving β-barrel & Cys191–Cys220 S–S."
        exportName="milestone5b_val213_stage2_af3"
        footer="Global scaffold RMSD (all p≥0.62), Ser214–Gly216 Cα span (7.30–7.33 Å), and intact Cys191–Cys220 disulfide (1.94–1.95 Å) remain preserved across all 5 conditions."
      />
    </div>
  );
}
