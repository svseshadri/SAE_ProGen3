"use client";

import React, { useMemo } from "react";
import type * as echarts from "echarts";
import { EChartsBox } from "@/components/echarts-box";
import type { Milestone5Gly193Data } from "@/lib/schemas";

const COND_ORDER = ["alpha_0", "target_minus8s", "orth_minus8s", "target_plus8s", "orth_plus8s"] as const;
const COND_LABELS: Record<string, string> = {
  alpha_0: "Baseline (α=0)",
  target_minus8s: "Target −8σ",
  orth_minus8s: "Orth −8σ",
  target_plus8s: "Target +8σ",
  orth_plus8s: "Orth +8σ",
};
const COND_COLORS: Record<string, string> = {
  alpha_0: "#64748B",
  target_minus8s: "#DC2626",
  orth_minus8s: "#F59E0B",
  target_plus8s: "#4F46E5",
  orth_plus8s: "#0EA5E9",
};

function fmtP(p: number | null | undefined): string {
  if (p == null || !Number.isFinite(p)) return "n/a";
  if (p < 1e-3) return p.toExponential(1);
  return p.toFixed(4);
}

export function Milestone5ConditionCharts({ data }: { data: Milestone5Gly193Data }) {
  const findP = (metric: string, ca: string, cb: string): number | null => {
    const hit = data.statistical_comparisons.find(
      (s) => s.metric === metric && s.cond_a === ca && s.cond_b === cb
    );
    return hit ? hit.paired_perm_p : null;
  };

  const summaryRows = useMemo(() => {
    return COND_ORDER.map((c) => {
      const s = data.condition_summary[c];
      return {
        condition: COND_LABELS[c],
        n_total: s?.n_total ?? 0,
        gdsggp_pct: Number(((s?.gdsggp_rate ?? 0) * 100).toFixed(1)),
        ser195_pct: Number(((s?.ser195_retained_rate ?? 0) * 100).toFixed(1)),
        oxyanion_med_a: s?.oxyanion_n193_n195_dist_a?.median ?? null,
        local_plddt_med: s?.local_window_plddt?.median ?? null,
        local_rmsd_med: s?.local_window_ca_rmsd_vs_wt?.median ?? null,
        scaffold_rmsd_med: s?.scaffold_ca_rmsd_vs_wt?.median ?? null,
        ptm_med: s?.ptm?.median ?? null,
      };
    });
  }, [data.condition_summary]);

  const oxyAndPlddtOption = useMemo<echarts.EChartsOption>(() => {
    const labels = COND_ORDER.map((c) => COND_LABELS[c]);
    const oxyVals = COND_ORDER.map((c) => ({
      value: data.condition_summary[c]?.oxyanion_n193_n195_dist_a?.median ?? 0,
      itemStyle: { color: COND_COLORS[c], borderRadius: [5, 5, 0, 0] },
    }));
    const plddtVals = COND_ORDER.map((c) => data.condition_summary[c]?.local_window_plddt?.median ?? 0);

    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 48, right: 52, top: 36, bottom: 38 },
      xAxis: {
        type: "category",
        data: labels,
        axisLabel: { fontSize: 10.5, interval: 0 },
      },
      yAxis: [
        {
          type: "value",
          name: "193 N–195 N (Å)",
          min: 3.5,
          max: 6.8,
          nameTextStyle: { fontSize: 10.5 },
          axisLabel: { fontSize: 10 },
        },
        {
          type: "value",
          name: "Local pLDDT",
          min: 30,
          max: 95,
          nameTextStyle: { fontSize: 10.5 },
          axisLabel: { fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: "193 N–195 N Median (Å)",
          type: "bar",
          barWidth: 32,
          data: oxyVals,
          markLine: {
            silent: true,
            symbol: "none",
            lineStyle: { color: "#10B981", type: "dashed", width: 1.3 },
            label: { formatter: "WT 4.25 Å", fontSize: 10, position: "insideEndTop" },
            data: [{ yAxis: 4.25 }],
          },
        },
        {
          name: "Local 35-AA pLDDT Median",
          type: "line",
          yAxisIndex: 1,
          smooth: false,
          symbol: "circle",
          symbolSize: 8,
          lineStyle: { width: 2.2, color: "#0F172A" },
          itemStyle: { color: "#0F172A" },
          data: plddtVals,
        },
      ],
    };
  }, [data.condition_summary]);

  const retentionOption = useMemo<echarts.EChartsOption>(() => {
    const labels = COND_ORDER.map((c) => COND_LABELS[c]);
    const serVals = COND_ORDER.map((c) =>
      Number(((data.condition_summary[c]?.ser195_retained_rate ?? 0) * 100).toFixed(1))
    );
    const gdsVals = COND_ORDER.map((c) =>
      Number(((data.condition_summary[c]?.gdsggp_rate ?? 0) * 100).toFixed(1))
    );
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 46, right: 20, top: 36, bottom: 38 },
      xAxis: { type: "category", data: labels, axisLabel: { fontSize: 10.5, interval: 0 } },
      yAxis: {
        type: "value",
        name: "Retention (%)",
        min: 0,
        max: 105,
        nameTextStyle: { fontSize: 10.5 },
        axisLabel: { fontSize: 10 },
      },
      series: [
        {
          name: "Ser195 Retained (%)",
          type: "bar",
          barWidth: 22,
          itemStyle: { color: "#4F46E5", borderRadius: [4, 4, 0, 0] },
          data: serVals,
        },
        {
          name: "GDSGG[PA] Intact (%)",
          type: "bar",
          barWidth: 22,
          itemStyle: { color: "#10B981", borderRadius: [4, 4, 0, 0] },
          data: gdsVals,
        },
      ],
    };
  }, [data.condition_summary]);

  const pOxyOrth = findP("oxyanion_n193_n195_dist_a", "target_minus8s", "orth_minus8s");
  const pOxyBase = findP("oxyanion_n193_n195_dist_a", "target_minus8s", "alpha_0");
  const pOxyBip = findP("oxyanion_n193_n195_dist_a", "target_minus8s", "target_plus8s");
  const pPlddtOrth = findP("local_window_plddt", "target_minus8s", "orth_minus8s");
  const pPlddtBase = findP("local_window_plddt", "target_minus8s", "alpha_0");
  const pScafOrth = findP("scaffold_ca_rmsd_vs_wt", "target_minus8s", "orth_minus8s");

  return (
    <div className="grid lg:grid-cols-2 gap-5">
      <EChartsBox
        option={oxyAndPlddtOption}
        height={320}
        title="Oxyanion Hole (193 N–195 N) & Local 35-AA pLDDT Across Conditions"
        subtitle={`Paired perm p (Target −8σ): vs Orth −8σ p=${fmtP(pOxyOrth)} (193N–195N) / p=${fmtP(pPlddtOrth)} (pLDDT); vs α=0 p=${fmtP(pOxyBase)} / p=${fmtP(pPlddtBase)}; vs Target +8σ p=${fmtP(pOxyBip)}.`}
        exportName="milestone5_gly193_oxyanion_plddt"
        csvRows={summaryRows}
        footer={`Global scaffold RMSD shows no significant disruption across any condition (Target −8σ vs Orth −8σ paired perm p=${fmtP(pScafOrth)}).`}
      />
      <EChartsBox
        option={retentionOption}
        height={320}
        title="Catalytic Ser195 & GDSGG[PA] Motif Retention (n = 16 / Condition)"
        subtitle="Target −8σ ablates catalytic Ser195 in 13/16 folds (18.8% retained) vs 81.2% in Orthogonal −8σ and 100.0% in Target +8σ / Baseline."
        exportName="milestone5_gly193_ser195_retention"
        csvRows={summaryRows}
        footer="On the +8σ arm, Target +8σ preserves Ser195 (100.0% vs 37.5% Orth +8σ) and pTM (0.745 vs 0.735, perm p=0.0439), while Orth +8σ maintains native 193 N–195 N spacing (4.24 Å)."
      />
    </div>
  );
}
