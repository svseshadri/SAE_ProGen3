"use client";

import React, { useMemo, useState } from "react";
import type * as echarts from "echarts";
import { EChartsBox } from "@/components/echarts-box";
import { GlossaryLink } from "@/components/glossary-link";
import { fmtFixed, fmtPct, fmtSignedPct } from "@/lib/format";

type AnyRow = Record<string, unknown>;

export type FidelityBundle = {
  gate_q_targets: { rel_delta_nll_pct_max: number; kl_max: number; top1_min: number; l0_target: number };
  benign_replication_final: AnyRow[];
  benign_replication_trajectory: AnyRow[];
  diversity_trajectories: AnyRow[];
  error_distribution: AnyRow[];
  tail_concentration_seed42: AnyRow[];
  stage2_id_fidelity: AnyRow[];
  m2a_screen_fidelity: AnyRow[];
  m2a_training_trajectory: AnyRow[];
  m2b_3seed_fidelity: AnyRow[];
  gate_w_confirmation: AnyRow[];
};

const MODEL_COLORS: Record<string, string> = {
  m2a_s1a10_seed42: "#635BFF",
  m2a_s1a10_seed137: "#06B6D4",
  m2a_s1a10_seed256: "#10B981",
  trial_140_ood_benign: "#F59E0B",
  "Trial 140": "#F59E0B",
  "Trial 40": "#64748B",
  "Trial 150 (Dense L0=64)": "#EF4444",
};

export function FidelityClient({ data }: { data: FidelityBundle }) {
  const [gwCohort, setGwCohort] = useState<string>("reserved_368_reps");
  const [trajMetric, setTrajMetric] = useState<"relative_delta_nll_pct" | "kl_base_to_patched" | "explained_variance" | "nmse">(
    "relative_delta_nll_pct"
  );

  // 1. Gate W One-Shot Independent Behavioral Confirmation (Strictly Reserved Cohort!)
  const gwFiltered = useMemo(
    () => data.gate_w_confirmation.filter((r) => r.cohort === gwCohort && r.patch_mode === "full_sequence_patch"),
    [data.gate_w_confirmation, gwCohort]
  );

  const gateWOption = useMemo<echarts.EChartsOption>(() => {
    const models = gwFiltered.map((r) => String(r.model));
    const nlls = gwFiltered.map((r) => Number(r.rel_delta_nll_pct_cw_mean));
    const kls = gwFiltered.map((r) => Number(r.kl_cw_mean));
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 54, right: 56, top: 38, bottom: 52 },
      xAxis: {
        type: "category",
        data: models.map((m) => m.replace("m2a_s1a10_", "ID AuxK ").replace("trial_140_ood_benign", "Trial 140 (OOD)")),
        axisLabel: { fontSize: 11, rotate: 12 },
      },
      yAxis: [
        { type: "value", name: "CW Rel ΔNLL (%)", min: 0, max: 8, nameTextStyle: { fontSize: 11 } },
        { type: "value", name: "CW KL (nats)", min: 0, max: 0.2, nameTextStyle: { fontSize: 11 } },
      ],
      series: [
        {
          name: "CW Rel ΔNLL (%)",
          type: "bar",
          barMaxWidth: 36,
          data: nlls.map((v, i) => ({
            value: Number(v.toFixed(3)),
            itemStyle: { color: MODEL_COLORS[models[i]] ?? "#635BFF", borderRadius: [6, 6, 0, 0] },
          })),
          markLine: {
            symbol: "none",
            lineStyle: { type: "dashed", color: "#EF4444", width: 1.5 },
            label: { formatter: "Gate Q Target (<5.0%)", fontSize: 10, color: "#EF4444" },
            data: [{ yAxis: 5.0 }],
          },
        },
        {
          name: "CW KL (nats)",
          type: "line",
          yAxisIndex: 1,
          symbolSize: 8,
          itemStyle: { color: "#10B981" },
          lineStyle: { width: 2.2 },
          data: kls.map((v) => Number(v.toFixed(4))),
        },
      ],
    };
  }, [gwFiltered]);

  // 2. Paired Benign vs S1A Fidelity (Internal Non-Reserved Validation: M2B 3-Seed + Stage 2 Fragility)
  const pairedComparisonOption = useMemo<echarts.EChartsOption>(() => {
    const m2bFullBen = data.m2b_3seed_fidelity.filter((r) => r.cohort === "benign_val_256" && r.patch_mode === "full_sequence_patch");
    const m2bFullS1a = data.m2b_3seed_fidelity.filter((r) => r.cohort === "s1a_val_256" && r.patch_mode === "full_sequence_patch");
    const s2FullBen = data.stage2_id_fidelity.find((r) => String(r.model).includes("id_mixed") && r.cohort === "benign_val_256" && r.patch_mode === "full_sequence_patch");
    const s2ResS1a = data.stage2_id_fidelity.find((r) => String(r.model).includes("id_mixed") && r.cohort === "s1a_val_256" && r.patch_mode === "residue_only_patch");

    const cats = [
      ...m2bFullBen.map((r) => String(r.model).replace("m2a_s1a10_fullseq_auxk_", "M2B ").replace("trial_140_ood_benign", "Trial 140 (OOD)")),
      ...(s2FullBen ? ["Stage 2 ID ([2:-2] trained)"] : []),
    ];
    const benVals = [
      ...m2bFullBen.map((r) => Number(Number(r.relative_delta_nll_pct_mean).toFixed(2))),
      ...(s2FullBen ? [Number(Number(s2FullBen.relative_delta_nll_pct_mean).toFixed(2))] : []),
    ];
    const s1aMap = new Map(m2bFullS1a.map((r) => [String(r.model), Number(r.relative_delta_nll_pct_mean)]));
    const s1aVals = [
      ...m2bFullBen.map((r) => Number((s1aMap.get(String(r.model)) ?? 0).toFixed(2))),
      ...(s2ResS1a ? [Number(Number(s2ResS1a.relative_delta_nll_pct_mean).toFixed(2))] : []),
    ];

    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 56, right: 24, top: 36, bottom: 56 },
      xAxis: { type: "category", data: cats, axisLabel: { fontSize: 10.5, rotate: 14 } },
      yAxis: { type: "value", name: "Rel ΔNLL (%)", nameTextStyle: { fontSize: 11 } },
      series: [
        {
          name: "Benign Val (256) Full-Seq [0..L+3]",
          type: "bar",
          data: benVals,
          itemStyle: { color: "#635BFF", borderRadius: [5, 5, 0, 0] },
          markLine: {
            symbol: "none",
            lineStyle: { type: "dashed", color: "#EF4444" },
            label: { formatter: "Gate Q <5%", fontSize: 10 },
            data: [{ yAxis: 5.0 }],
          },
        },
        {
          name: "S1A Val (256) (Full-Seq / Stage 2 [2:-2])",
          type: "bar",
          data: s1aVals,
          itemStyle: { color: "#06B6D4", borderRadius: [5, 5, 0, 0] },
        },
      ],
    };
  }, [data.m2b_3seed_fidelity, data.stage2_id_fidelity]);

  // 3. Training Convergence Trajectories (33M -> 268.4M tokens, Trials 140 & 40 across seeds 42/43/44)
  const convergenceOption = useMemo<echarts.EChartsOption>(() => {
    const groups = new Map<string, Array<[number, number]>>();
    for (const r of data.benign_replication_trajectory) {
      const tr = String(r.trial ?? r.source_trial ?? "");
      const sd = String(r.seed ?? r.init_seed ?? "");
      const tok = Number(r.tokens_processed ?? r.tokens ?? 0) / 1e6;
      const val = Number(r[trajMetric]);
      if (!Number.isFinite(tok) || !Number.isFinite(val)) continue;
      const key = `Trial ${tr} (s${sd})`;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push([Number(tok.toFixed(1)), Number(val.toFixed(4))]);
    }
    const series: echarts.SeriesOption[] = [];
    for (const [name, pts] of groups.entries()) {
      pts.sort((a, b) => a[0] - b[0]);
      const is140 = name.includes("140");
      series.push({
        name,
        type: "line",
        smooth: false,
        symbolSize: 6,
        lineStyle: { width: is140 ? 2.2 : 1.6, type: is140 ? "solid" : "dashed" },
        itemStyle: { color: is140 ? "#635BFF" : "#64748B" },
        data: pts,
      });
    }
    const yLabels: Record<string, string> = {
      relative_delta_nll_pct: "Rel ΔNLL (%)",
      kl_base_to_patched: "KL Divergence (nats)",
      explained_variance: "Explained Variance",
      nmse: "Normalized MSE",
    };
    return {
      tooltip: { trigger: "axis" },
      legend: { type: "scroll", top: 0, textStyle: { fontSize: 10.5 } },
      grid: { left: 58, right: 24, top: 38, bottom: 42 },
      xAxis: { type: "value", name: "Training Tokens (Millions)", nameLocation: "middle", nameGap: 26 },
      yAxis: { type: "value", name: yLabels[trajMetric], scale: true },
      series,
    };
  }, [data.benign_replication_trajectory, trajMetric]);

  // 4. Dictionary Utilization vs Inverse-Simpson Effective Size Divergence (exp3)
  const diversityOption = useMemo<echarts.EChartsOption>(() => {
    const t140 = data.diversity_trajectories
      .filter((r) => String(r.trial) === "140" && Number(r.seed) === 42)
      .sort((a, b) => Number(a.tokens) - Number(b.tokens));
    const t40 = data.diversity_trajectories
      .filter((r) => String(r.trial) === "40" && Number(r.seed) === 42)
      .sort((a, b) => Number(a.tokens) - Number(b.tokens));

    const xLabels = t140.map((r) => `${(Number(r.tokens) / 1e6).toFixed(0)}M`);
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 56, right: 64, top: 38, bottom: 40 },
      xAxis: { type: "category", data: xLabels, name: "Tokens", nameLocation: "middle", nameGap: 24 },
      yAxis: [
        { type: "value", name: "Raw Utilization (%)", min: 65, max: 100 },
        { type: "value", name: "Effective Size (Inv. Simpson)", min: 1000, max: 1700 },
      ],
      series: [
        {
          name: "Trial 140 Raw Util (%)",
          type: "line",
          yAxisIndex: 0,
          itemStyle: { color: "#635BFF" },
          lineStyle: { width: 2.2 },
          data: t140.map((r) => Number((Number(r.raw_utilization) * 100).toFixed(2))),
        },
        {
          name: "Trial 40 Raw Util (%)",
          type: "line",
          yAxisIndex: 0,
          itemStyle: { color: "#06B6D4" },
          lineStyle: { width: 1.8, type: "dashed" },
          data: t40.map((r) => Number((Number(r.raw_utilization) * 100).toFixed(2))),
        },
        {
          name: "Trial 140 Eff. Size D_eff",
          type: "line",
          yAxisIndex: 1,
          itemStyle: { color: "#F59E0B" },
          lineStyle: { width: 2.2 },
          data: t140.map((r) => Math.round(Number(r.mass_effective_size_inv_simpson))),
        },
        {
          name: "Trial 40 Eff. Size D_eff",
          type: "line",
          yAxisIndex: 1,
          itemStyle: { color: "#EF4444" },
          lineStyle: { width: 1.8, type: "dashed" },
          data: t40.map((r) => Math.round(Number(r.mass_effective_size_inv_simpson))),
        },
      ],
    };
  }, [data.diversity_trajectories]);

  // 5. Right-Skewed Error Concentration Curve (Top-k% proteins share of positive degradation)
  const tailOption = useMemo<echarts.EChartsOption>(() => {
    const t140 = data.tail_concentration_seed42.filter((r) => String(r.trial) === "140");
    const t40 = data.tail_concentration_seed42.filter((r) => String(r.trial) === "40");
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 56, right: 24, top: 36, bottom: 42 },
      xAxis: { type: "value", name: "Top Fraction of Proteins (%)", min: 0, max: 100, nameLocation: "middle", nameGap: 26 },
      yAxis: { type: "value", name: "Cumulative Share of Positive ΔNLL (%)", min: 0, max: 100 },
      series: [
        {
          name: "Trial 140 (s42)",
          type: "line",
          symbol: "none",
          lineStyle: { width: 2.5, color: "#635BFF" },
          data: t140.map((r) => [Number((Number(r.top_fraction) * 100).toFixed(1)), Number((Number(r.cumulative_positive_share) * 100).toFixed(1))]),
        },
        {
          name: "Trial 40 (s42)",
          type: "line",
          symbol: "none",
          lineStyle: { width: 2.0, color: "#06B6D4", type: "dashed" },
          data: t40.map((r) => [Number((Number(r.top_fraction) * 100).toFixed(1)), Number((Number(r.cumulative_positive_share) * 100).toFixed(1))]),
        },
        {
          name: "Uniform Reference (y = x)",
          type: "line",
          symbol: "none",
          lineStyle: { width: 1.2, color: "#94A3B8", type: "dotted" },
          data: [
            [0, 0],
            [100, 100],
          ],
        },
      ],
    };
  }, [data.tail_concentration_seed42]);

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Model Fidelity & Dictionary Diagnostics</h1>
          <p className="text-xs text-[var(--text-secondary)] mt-1 max-w-2xl">
            Cohorts are strictly segregated: Reserved Confirmation (<span className="font-mono">Gate W</span>, 368 clusters), Paired Internal Validation (<span className="font-mono">benign_val_256</span> &amp; <span className="font-mono">s1a_val_256</span>), and Historical Benign Replication (Trials 40/140/150).
          </p>
        </div>
        <div className="px-3 py-1.5 rounded-xl border border-amber-500/30 bg-amber-500/10 text-xs text-amber-800 dark:text-amber-300 font-mono">
          Gate W: PASS (comparative) · Gate Q (&lt;5% ΔNLL / ≤0.05 KL / ≥85% Top-1): BLOCKED
        </div>
      </div>

      {/* SECTION 1: ONE-SHOT GATE W INDEPENDENT CONFIRMATION */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold">1. One-Shot Independent Behavioral Confirmation (Gate W)</h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Pre-registered single evaluation pass on the untouched 368-protein reserved cohort (B = 2,000 cluster bootstraps). Source: <span className="font-mono">gate_w_behavioral_confirmation.csv</span>.
            </p>
          </div>
          <div className="inline-flex rounded-xl border border-[var(--border)] bg-[var(--surface)] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setGwCohort("reserved_368_reps")}
              className={`px-3 py-1 rounded-lg font-medium ${gwCohort === "reserved_368_reps" ? "bg-[var(--accent)] text-white" : "text-[var(--text-secondary)]"}`}
            >
              368 Cluster Reps
            </button>
            <button
              type="button"
              onClick={() => setGwCohort("reserved_726_full_clusters")}
              className={`px-3 py-1 rounded-lg font-medium ${gwCohort === "reserved_726_full_clusters" ? "bg-[var(--accent)] text-white" : "text-[var(--text-secondary)]"}`}
            >
              726 Full Cluster Expansion
            </button>
          </div>
        </div>

        <EChartsBox
          option={gateWOption}
          height={330}
          title={`Gate W Full-Sequence [0..L+3] Patching (${gwCohort === "reserved_368_reps" ? "368 Reserved Reps" : "726 Reserved Seqs"})`}
          subtitle="All 3 m2a_s1a10 seeds pass pre-registered non-inferiority vs Trial 140 (2/3 strict paired CI superiority; max special-token drift 0.008 pp)"
          exportName={`gate_w_${gwCohort}`}
          csvRows={gwFiltered}
        />

        {/* Exact Gate W Summary Table */}
        <div className="atlas-card overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-[var(--surface-subtle)] border-b border-[var(--border)] text-[var(--text-secondary)]">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Model (Full-Seq [0..L+3])</th>
                <th className="px-3 py-2.5 font-semibold"><GlossaryLink termId="relative-nll-degradation">CW Rel ΔNLL</GlossaryLink> [95% CI]</th>
                <th className="px-3 py-2.5 font-semibold"><GlossaryLink termId="kl-divergence">CW KL (nats)</GlossaryLink></th>
                <th className="px-3 py-2.5 font-semibold"><GlossaryLink termId="top1-agreement">CW Top-1</GlossaryLink></th>
                <th className="px-3 py-2.5 font-semibold"><GlossaryLink termId="explained-variance">EV</GlossaryLink></th>
                <th className="px-3 py-2.5 font-semibold"><GlossaryLink termId="dictionary-utilization">Reserved Util.</GlossaryLink></th>
                <th className="px-3 py-2.5 font-semibold">Paired Δ vs Trial 140</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)] font-mono-tabular">
              {gwFiltered.map((r) => (
                <tr key={String(r.model)} className="hover:bg-[var(--surface-subtle)]/50">
                  <td className="px-4 py-2.5 font-medium text-[var(--text-primary)]">{String(r.model)}</td>
                  <td className="px-3 py-2.5">
                    {fmtFixed(Number(r.rel_delta_nll_pct_cw_mean), 3)}%{" "}
                    <span className="text-[var(--text-secondary)]">
                      [{fmtFixed(Number(r.rel_delta_nll_pct_cw_ci_low), 2)}, {fmtFixed(Number(r.rel_delta_nll_pct_cw_ci_high), 2)}]
                    </span>
                  </td>
                  <td className="px-3 py-2.5">{fmtFixed(Number(r.kl_cw_mean), 4)}</td>
                  <td className="px-3 py-2.5">{fmtPct(Number(r.top1_cw_mean), 1)}</td>
                  <td className="px-3 py-2.5">{fmtPct(Number(r.ev_cw_mean), 2)}</td>
                  <td className="px-3 py-2.5">{fmtPct(Number(r.reserved_utilization), 3)}</td>
                  <td className="px-3 py-2.5">
                    {r.paired_id_minus_ood_nll_cw != null
                      ? fmtSignedPct(Number(r.paired_id_minus_ood_nll_cw), 3, " pp")
                      : "Reference"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* SECTION 2: PAIRED BENIGN vs S1A & SPECIAL-TOKEN SAFETY */}
      <section className="grid lg:grid-cols-2 gap-6">
        <EChartsBox
          option={pairedComparisonOption}
          height={330}
          title="2. Paired Benign vs. S1A Fidelity & Special-Token Safety"
          subtitle="Internal non-reserved validation (benign_val_256 & s1a_val_256). Stage 2 [2:-2] training caused +33.66% full-seq collapse; full-seq AuxK fixed both."
          exportName="paired_benign_vs_s1a_fidelity"
          csvRows={data.m2b_3seed_fidelity}
          footer="Notice m2a_s1a10 achieves negative S1A ΔNLL (-0.32%, KL 0.0288 vs Trial 140 0.3816 — a 13.25× drop) while beating Trial 140 on benign."
        />

        <div className="space-y-3">
          <div className="flex items-center justify-end gap-1.5 text-xs">
            <span className="text-[var(--text-secondary)]">Trajectory metric:</span>
            {(["relative_delta_nll_pct", "kl_base_to_patched", "explained_variance", "nmse"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setTrajMetric(m)}
                className={`px-2 py-1 rounded-lg border font-mono text-[11px] ${
                  trajMetric === m ? "bg-[var(--accent)] text-white border-[var(--accent)]" : "border-[var(--border)] bg-[var(--surface)]"
                }`}
              >
                {m === "relative_delta_nll_pct" ? "ΔNLL%" : m === "kl_base_to_patched" ? "KL" : m === "explained_variance" ? "EV" : "NMSE"}
              </button>
            ))}
          </div>
          <EChartsBox
            option={convergenceOption}
            height={292}
            title="3. Historical Benign Convergence (33M → 268.4M Tokens)"
            subtitle="3-seed independent replication of Trial 140 (32K) vs Trial 40 (16K) on internal 256-protein benign validation."
            exportName={`convergence_${trajMetric}`}
            csvRows={data.benign_replication_trajectory}
          />
        </div>
      </section>

      {/* SECTION 3: DICTIONARY DIVERSITY DIVERGENCE & ERROR TAIL CONCENTRATION */}
      <section className="grid lg:grid-cols-2 gap-6">
        <EChartsBox
          option={diversityOption}
          height={330}
          title="4. Nonmonotonic Utilization Recovery vs. Declining Effective Diversity"
          subtitle="Raw slot utilization rises +17.5–19.5 pp (67M → 268M) while inverse-Simpson effective dictionary size drops -13% to -18%."
          exportName="utilization_vs_effective_diversity"
          csvRows={data.diversity_trajectories}
          footer="Source: exp3_dictionary_diversity_trajectories.csv (seed 42 shown; all 6 benign seeds exhibit identical divergence)."
        />

        <EChartsBox
          option={tailOption}
          height={330}
          title="5. Right-Skewed Error Concentration Across 256 Benign Proteins"
          subtitle="The worst 10% of proteins (26/256) account for 51.6–53.2% of all positive NLL degradation, while ~19% of proteins improve (ΔNLL < 0)."
          exportName="error_tail_concentration"
          csvRows={data.tail_concentration_seed42}
          footer="Source: exp1_cumulative_positive_contribution.csv & exp1_behavioral_error_distribution.csv."
        />
      </section>
    </div>
  );
}
