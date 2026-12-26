"use client";

import React, { useMemo } from "react";
import type * as echarts from "echarts";
import { EChartsBox } from "@/components/echarts-box";
import { GlossaryLink } from "@/components/glossary-link";
import { Gly193PocketComparator } from "@/components/gly193-pocket-comparator";
import { Milestone5ConditionCharts } from "@/components/milestone5-condition-charts";
import { Val213StrandComparator } from "@/components/val213-strand-comparator";
import { Milestone5bCharts } from "@/components/milestone5b-charts";
import { Phase2ValidationSections } from "@/components/phase2-validation-sections";
import { fmtFixed, fmtPct } from "@/lib/format";
import type {
  Milestone5Gly193Data,
  Milestone5bVal213Data,
  Milestone5cPgvytkData,
  Milestone5dS1MultilatentData,
  Phase2aL4SaeData,
  Phase2bL4L6Data,
} from "@/lib/schemas";

type AnyRow = Record<string, unknown>;

export type ValidationBundle = {
  stage1_concept_comparison: AnyRow[];
  stage1b_multiscale: AnyRow[];
  stage1b_reproducibility: AnyRow[];
  stage1b_model_summaries: Record<string, AnyRow>;
  stage1b_coverage_audit: Record<string, number>;
  m2b_cross_seed: AnyRow[];
  m3b_prospective_bio: AnyRow[];
  multilayer_probe_scan: AnyRow[];
  stage2_simulation_summary: Record<string, AnyRow>;
  stage2_api_spend: Record<string, number | boolean>;
  stage2_resolved_model: Record<string, string>;
  stage2_matched_points: Array<{ id: number; qgrp: string; llm: string; r: number; auc: number; f1: number; vstatus: string }>;
  stage2_shuffled_null_points: Array<{ pearson_r: number; binary_f1: number; auroc: number }>;
  stage2_final_atlas_summary: {
    total_dictionary_latents: number;
    verification_status_counts: Record<string, number>;
    milestone4_tier_counts: Record<string, number>;
  };
  gate_f?: {
    scorecard: AnyRow;
    frontier_scorecard: AnyRow;
    localized_knockout_16: AnyRow[];
    frontier_dose_sweep: AnyRow[];
    frontier_prefix_ablation: AnyRow[];
    frontier_offtarget_fluency: AnyRow[];
    teacher_forced_dose_rows_count: number;
  };
};

export function ValidationClient({
  data,
  milestone5 = null,
  milestone5b = null,
  milestone5c = null,
  milestone5d = null,
  phase2a = null,
  phase2b = null,
}: {
  data: ValidationBundle;
  milestone5?: Milestone5Gly193Data | null;
  milestone5b?: Milestone5bVal213Data | null;
  milestone5c?: Milestone5cPgvytkData | null;
  milestone5d?: Milestone5dS1MultilatentData | null;
  phase2a?: Phase2aL4SaeData | null;
  phase2b?: Phase2bL4L6Data | null;
}) {
  // Q1A: Multi-scale recovery across models (Residue / Motif / Domain / Global)
  const scaleRecoveryOption = useMemo<echarts.EChartsOption>(() => {
    const s = data.stage1b_model_summaries;
    const scales = ["residue", "motif", "domain", "protein_function"];
    const getArr = (m: string) => {
      const r = (s[m]?.recovered_by_scale_disc as Record<string, number>) ?? {};
      return scales.map((sc) => r[sc] ?? 0);
    };
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 48, right: 24, top: 38, bottom: 44 },
      xAxis: { type: "category", data: ["Residue (/32)", "Motif (/45)", "Domain (/90)", "Global (/5)"] },
      yAxis: { type: "value", name: "Unique Concepts (F1≥0.3, q<0.01)" },
      series: [
        { name: "m2a_s1a10 Seed 137 (126)", type: "bar", data: getArr("m2a_s1a10_seed137"), itemStyle: { color: "#635BFF", borderRadius: [4, 4, 0, 0] } },
        { name: "m2a_s1a10 Seed 42 (127)", type: "bar", data: getArr("m2a_s1a10_seed42"), itemStyle: { color: "#06B6D4", borderRadius: [4, 4, 0, 0] } },
        { name: "Frozen Trial 140 (120)", type: "bar", data: getArr("trial_140_ood_benign"), itemStyle: { color: "#F59E0B", borderRadius: [4, 4, 0, 0] } },
        { name: "Random 32K 10% Norm (100)", type: "bar", data: getArr("random_32k_s1a10_norm_seed1001"), itemStyle: { color: "#94A3B8", borderRadius: [4, 4, 0, 0] } },
      ],
    };
  }, [data.stage1b_model_summaries]);

  // Q1B: 11-Layer ProGen-3 Probe Scan (Why Layer 6!)
  const probeLayerOption = useMemo<echarts.EChartsOption>(() => {
    const pick = (task: string, method: string) =>
      data.multilayer_probe_scan
        .filter((r) => r.task === task && r.method === method)
        .sort((a, b) => Number(a.layer_index) - Number(b.layer_index))
        .map((r) => [Number(r.layer_index), Number(Number(r.cw_oof_auprc ?? r.cw_oof_auroc).toFixed(3))]);

    const pickAuroc = (task: string, method: string) =>
      data.multilayer_probe_scan
        .filter((r) => r.task === task && r.method === method)
        .sort((a, b) => Number(a.layer_index) - Number(b.layer_index))
        .map((r) => [Number(r.layer_index), Number(Number(r.cw_oof_auroc).toFixed(3))]);

    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 10.5 } },
      grid: { left: 52, right: 24, top: 38, bottom: 42 },
      xAxis: { type: "value", name: "ProGen-3 112M Layer Index", min: 0, max: 10, interval: 1, nameLocation: "middle", nameGap: 26 },
      yAxis: { type: "value", name: "CW Metric (AUPRC / AUROC)", min: 0.1, max: 1.02 },
      series: [
        { name: "His57 1-AA Linear Probe (AUPRC)", type: "line", data: pick("act_site_his_exact", "linear_probe"), itemStyle: { color: "#635BFF" }, lineStyle: { width: 2.3 } },
        { name: "His57 Best Single Neuron (AUPRC)", type: "line", data: pick("act_site_his_exact", "best_single_neuron"), itemStyle: { color: "#94A3B8" }, lineStyle: { width: 1.8, type: "dashed" } },
        { name: "Tryp vs Chym Linear Probe (AUROC)", type: "line", data: pickAuroc("ec_trypsin_vs_chymotrypsin", "linear_probe"), itemStyle: { color: "#10B981" }, lineStyle: { width: 2.3 } },
        { name: "Basic vs Hyd S1 Probe (AUROC)", type: "line", data: pickAuroc("ec_basic_vs_hydrophobic_s1", "linear_probe"), itemStyle: { color: "#06B6D4" }, lineStyle: { width: 2.0 } },
      ],
    };
  }, [data.multilayer_probe_scan]);

  // Q3: Discovery vs M3B Held-Out Retention Scatter (Seed 137 vs Random 32K)
  const retentionOption = useMemo<echarts.EChartsOption>(() => {
    const s137 = data.stage1b_multiscale.filter(
      (r) => r.model === "m2a_s1a10_seed137" && !r.is_clade_confounder && r.heldout_m3b_evaluable && r.recovered_disc_f1_ge_030_q_lt_001
    );
    const rnd = data.stage1b_multiscale.filter(
      (r) => r.model === "random_32k_s1a10_norm_seed1001" && !r.is_clade_confounder && r.heldout_m3b_evaluable && r.recovered_disc_f1_ge_030_q_lt_001
    );
    return {
      tooltip: {
        trigger: "item",
        formatter: (p: unknown) => {
          const item = p as { seriesName: string; data: [number, number, string] };
          return `<strong>${item.data[2]}</strong><br/>${item.seriesName}<br/>Discovery F1: ${item.data[0]}<br/>Held-Out M3B F1: ${item.data[1]}`;
        },
      },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 56, right: 24, top: 36, bottom: 44 },
      xAxis: { type: "value", name: "Discovery CW-F1 (8,022 seqs)", min: 0.25, max: 1.02, nameLocation: "middle", nameGap: 26 },
      yAxis: { type: "value", name: "Held-Out M3B CW-F1 (660 seqs, 0% overlap)", min: 0, max: 1.02 },
      series: [
        {
          name: `Seed 137 (52/83 confirmed)`,
          type: "scatter",
          symbolSize: 9,
          itemStyle: { color: "#635BFF", opacity: 0.85 },
          data: s137.map((r) => [Number(r.disc_cw_f1_best_q), Number(r.heldout_cw_f1_frozen_q), String(r.concept)]),
        },
        {
          name: `Random 32K (41/71 confirmed)`,
          type: "scatter",
          symbol: "diamond",
          symbolSize: 7,
          itemStyle: { color: "#94A3B8", opacity: 0.75 },
          data: rnd.map((r) => [Number(r.disc_cw_f1_best_q), Number(r.heldout_cw_f1_frozen_q), String(r.concept)]),
        },
        {
          name: "y = x",
          type: "line",
          symbol: "none",
          lineStyle: { type: "dashed", color: "#94A3B8", width: 1.2 },
          data: [
            [0.25, 0.25],
            [1.0, 1.0],
          ],
        },
      ],
    };
  }, [data.stage1b_multiscale]);

  // Q3B: Prospective Milestone 3B Frozen-Feature Confirmation Bar Chart
  const m3bBioOption = useMemo<echarts.EChartsOption>(() => {
    const tasks = [
      { key: "act_site_his_exact", label: "1-AA His57\n(CW-AUPRC)", col: "cw_auprc" },
      { key: "act_site_ser_exact", label: "1-AA Ser195\n(CW-AUPRC)", col: "cw_auprc" },
      { key: "k8_trypsin_vs_chymotrypsin", label: "k=8 Tryp/Chym\n(CW-AUROC)", col: "cw_auroc" },
      { key: "k8_basic_vs_hydrophobic_s1", label: "k=8 Basic/Hyd\n(CW-AUROC)", col: "cw_auroc" },
      { key: "sparse_lt1pct_bg_vs_bg", label: "<1% BG Nat F1\n(vs Rev BG)", col: "cw_f1" },
      { key: "sparse_lt1pct_bg_vs_s8", label: "<1% BG Nat F1\n(vs S8)", col: "cw_f1" },
    ];
    const findVal = (modelPrefix: string, task: string, col: string) => {
      const matching = data.m3b_prospective_bio.filter(
        (r) => String(r.model).startsWith(modelPrefix) && String(r.task) === task
      );
      if (!matching.length) return 0;
      const vals = matching.map((r) => Number(r[col] ?? r.primary_metric_cw ?? 0)).filter(Number.isFinite);
      if (!vals.length) return 0;
      return Number((vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(3));
    };
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 50, right: 20, top: 38, bottom: 52 },
      xAxis: { type: "category", data: tasks.map((t) => t.label), axisLabel: { fontSize: 10.5 } },
      yAxis: { type: "value", min: 0, max: 1.05, name: "Cluster-Weighted Metric" },
      series: [
        { name: "m2a_s1a10 (3-Seed Mean, Frozen)", type: "bar", data: tasks.map((t) => findVal("m2a_s1a10", t.key, t.col)), itemStyle: { color: "#635BFF", borderRadius: [4, 4, 0, 0] } },
        { name: "Frozen Trial 140 (OOD)", type: "bar", data: tasks.map((t) => findVal("trial_140", t.key, t.col)), itemStyle: { color: "#F59E0B", borderRadius: [4, 4, 0, 0] } },
        { name: "Random 32K (5-Seed Mean)", type: "bar", data: tasks.map((t) => findVal("random_32k", t.key, t.col)), itemStyle: { color: "#94A3B8", borderRadius: [4, 4, 0, 0] } },
      ],
    };
  }, [data.m3b_prospective_bio]);

  // Q4: Stage 2 Blinded Gemini Neon Simulation Pearson r Histogram vs Shuffled Negative Control
  const llmSimOption = useMemo<echarts.EChartsOption>(() => {
    const bins = [-0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9, 1.01];
    const binLabels = ["<-0.3", "-0.3..-0.1", "-0.1..0.1", "0.1..0.3", "0.3..0.5", "0.5..0.7", "0.7..0.9", "0.9..1.0"];
    const histPct = (vals: number[]) => {
      const counts = new Array(binLabels.length).fill(0);
      for (const v of vals) {
        let idx = binLabels.length - 1;
        for (let b = 0; b < binLabels.length; b += 1) {
          if (v < bins[b + 1]) {
            idx = b;
            break;
          }
        }
        counts[idx] += 1;
      }
      const n = Math.max(1, vals.length);
      return counts.map((c) => Number(((100 * c) / n).toFixed(1)));
    };
    const bgR = data.stage2_matched_points.filter((p) => p.qgrp?.startsWith("bg_")).map((p) => p.r);
    const protR = data.stage2_matched_points.filter((p) => !p.qgrp?.startsWith("bg_")).map((p) => p.r);
    const shufR = data.stage2_shuffled_null_points.map((p) => p.pearson_r).filter(Number.isFinite);

    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 50, right: 24, top: 38, bottom: 44 },
      xAxis: { type: "category", data: binLabels, name: "Blinded M3B Simulation Pearson r", nameLocation: "middle", nameGap: 26 },
      yAxis: { type: "value", name: "Share of Latents (%)" },
      series: [
        { name: `Unexplained BG (n=${bgR.length}, μ=0.616)`, type: "bar", data: histPct(bgR), itemStyle: { color: "#635BFF", borderRadius: [4, 4, 0, 0] } },
        { name: `Protease + Pos Ctrl (n=${protR.length}, μ=0.363)`, type: "bar", data: histPct(protR), itemStyle: { color: "#06B6D4", borderRadius: [4, 4, 0, 0] } },
        { name: `Shuffled-Desc Null (n=${shufR.length}, μ=-0.003)`, type: "bar", data: histPct(shufR), itemStyle: { color: "#94A3B8", borderRadius: [4, 4, 0, 0] } },
      ],
    };
  }, [data.stage2_matched_points, data.stage2_shuffled_null_points]);

  // Q5: Unexplained vs Verified Dictionary Coverage Breakdown
  const coverageOption = useMemo<echarts.EChartsOption>(() => {
    const vc = data.stage2_final_atlas_summary?.verification_status_counts ?? {};
    const items = [
      { name: "Statistically Verified (8,924)", value: vc.statistically_verified ?? 8924, itemStyle: { color: "#635BFF" } },
      { name: "LLM Held-Out Verified (239)", value: vc.llm_verified_heldout ?? 239, itemStyle: { color: "#06B6D4" } },
      { name: "Stat + LLM Verified (12)", value: vc.statistically_and_llm_verified ?? 12, itemStyle: { color: "#10B981" } },
      { name: "Provisional LLM (176)", value: vc.provisional_unverified ?? 176, itemStyle: { color: "#F59E0B" } },
      { name: "Unannotated Tail (23,417)", value: vc.unannotated ?? 23417, itemStyle: { color: "#CBD5E1" } },
    ];
    return {
      tooltip: { trigger: "item", formatter: "{b}: {c} ({d}%)" },
      legend: { bottom: 0, textStyle: { fontSize: 11 } },
      series: [
        {
          type: "pie",
          radius: ["48%", "74%"],
          center: ["50%", "44%"],
          label: { show: false },
          data: items,
        },
      ],
    };
  }, [data.stage2_final_atlas_summary]);

  // Q6A: Gate F Part 1 Localized Feature Knockout Across All 16 Curated Targets
  const gateFKnockoutOption = useMemo<echarts.EChartsOption>(() => {
    const rows = [...(data.gate_f?.localized_knockout_16 ?? [])].sort(
      (a, b) => Number(a.target_signed_dlogit ?? 0) - Number(b.target_signed_dlogit ?? 0)
    );
    const labels = rows.map((r) => `z[${String(r.latent_id)}] ${String(r.panel_role ?? "").replace(/_/g, " ").slice(0, 18)}`);
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 165, right: 24, top: 36, bottom: 38 },
      xAxis: { type: "value", name: "Signed suppression (−Δlogit at t+1..t+3)", nameLocation: "middle", nameGap: 24 },
      yAxis: { type: "category", data: labels, axisLabel: { fontSize: 10 } },
      series: [
        {
          name: "Target knockout (z_j → 0)",
          type: "bar",
          data: rows.map((r) => ({
            value: Number(Number(r.target_signed_dlogit ?? 0).toFixed(4)),
            itemStyle: { color: r.beats_both_controls_ci95 ? "#2563EB" : "#93C5FD", borderRadius: [0, 3, 3, 0] },
          })),
        },
        {
          name: "Matched orthogonal ctrl",
          type: "bar",
          data: rows.map((r) => Number(Number(r.orth_signed_dlogit ?? 0).toFixed(4))),
          itemStyle: { color: "#F59E0B", borderRadius: [0, 3, 3, 0] },
        },
      ],
    };
  }, [data.gate_f]);

  // Q6B: Gate F Part 2 Strict B=1 Autoregressive Controllability Frontier (-16s..+16s)
  const gateFFrontierOption = useMemo<echarts.EChartsOption>(() => {
    const rows = data.gate_f?.frontier_dose_sweep ?? [];
    const doses = [-16, -12, -8, -4, 0, 4, 8, 12, 16];
    const seriesFor = (tk: string, ctype: string, col: string) =>
      doses.map((d) => {
        const match = rows.find(
          (r) =>
            r.target_key === tk &&
            Number(r.dose_sigma) === d &&
            (d === 0 ? r.condition_type === "baseline" : r.condition_type === ctype)
        );
        return match ? Number((Number(match[col] ?? 0) * 100).toFixed(1)) : null;
      });
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 10.5 } },
      grid: { left: 48, right: 20, top: 46, bottom: 40 },
      xAxis: { type: "category", data: doses.map((d) => `${d > 0 ? "+" : ""}${d}σ`), name: "Steering Dose α (× σ_active, strict B=1)", nameLocation: "middle", nameGap: 25 },
      yAxis: { type: "value", min: 0, max: 100, name: "Generated Rate (%)" },
      series: [
        { name: "Gly193 z[22583] (GDSGG[PA])", type: "line", data: seriesFor("Gly193_z22583", "target", "gdsggp_rate"), itemStyle: { color: "#2563EB" }, lineStyle: { width: 2.5 } },
        { name: "Gly193 Matched Orth", type: "line", data: seriesFor("Gly193_z22583", "matched_orthogonal", "gdsggp_rate"), itemStyle: { color: "#F59E0B" }, lineStyle: { width: 1.8, type: "dashed" } },
        { name: "Tryp/Chym z[17315] (D189)", type: "line", data: seriesFor("TrypChym_z17315", "target", "d189_rate"), itemStyle: { color: "#7C3AED" }, lineStyle: { width: 2.0 } },
        { name: "Tryp/Chym Matched Orth", type: "line", data: seriesFor("TrypChym_z17315", "matched_orthogonal", "d189_rate"), itemStyle: { color: "#94A3B8" }, lineStyle: { width: 1.5, type: "dashed" } },
      ],
    };
  }, [data.gate_f]);

  return (
    <div className="space-y-9">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Biological Validation &amp; Causal Evidence</h1>
        <p className="text-xs text-[var(--text-secondary)] mt-1 max-w-3xl">
          Sections Q1–Q5 present <strong>observational and prospectively confirmed</strong> evidence (70%-ID cluster-weighted, Benjamini-Hochberg FDR). Section <strong>Q6</strong> presents <strong>Milestone 4 (`Gate F`)</strong> canonical additive causal interventions (<strong>PARTIAL</strong>: C1 Invariants PASS, C2 Teacher-Forced PASS, C3 AR Frontier PARTIAL).
        </p>
      </div>

      {/* QUESTION 1 & 2 */}
      <section className="space-y-4">
        <div className="atlas-card-subtle p-4 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div>
            <span className="font-mono font-semibold text-[var(--accent)] mr-2">Q1 &amp; Q2</span>
            <strong className="text-[var(--text-primary)]">
              Does the SAE recover recognizable multi-scale biological concepts — and beat matched random controls?
            </strong>
          </div>
          <span className="font-mono text-[11px] text-[var(--text-secondary)]">
            n = 8,022 discovery seqs (4,619 clusters) · 178 concepts · Shuffled Null FDR = 0.000000
          </span>
        </div>

        <div className="grid lg:grid-cols-2 gap-6">
          <EChartsBox
            option={scaleRecoveryOption}
            height={320}
            title="Multi-Scale Concept Discovery: 3-Seed ID SAE vs. Trial 140 vs. Random 32K"
            subtitle="m2a_s1a10 recovers 125–127/172 non-clade concepts (+21 named domains over Random 32K) and jumps BG coverage 186× (0.16% → 29.75%)."
            exportName="stage1b_multiscale_discovery"
            csvRows={data.stage1b_multiscale}
            footer="Takeaway: Learned SAE beats matched Random 32K (same 10% norm, 32K width, TopK=32) across all 3 seeds, with largest gains on named domains (GPCR, RRM, Ig-like, RING, Homeobox) and S1A catalytic/pocket sites."
          />

          <EChartsBox
            option={probeLayerOption}
            height={320}
            title="Why Layer 6? 11-Layer ProGen-3 Probing & Superposition Gap"
            subtitle="1-AA catalytic probes saturate at 0.993 CW-AUPRC by Layer 6 while single native neurons stay at 0.373 (superposition); S1-pocket peaks at L4–L6."
            exportName="multilayer_probe_scan"
            csvRows={data.multilayer_probe_scan}
            footer="Source: results/summaries/path_b_id_protease_sae/multilayer_probe_scan.csv (5-fold cluster-stratified CV)."
          />
        </div>
      </section>

      {/* QUESTION 3: CROSS-SEED REPRODUCIBILITY */}
      <section className="space-y-4">
        <div className="atlas-card-subtle p-4 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div>
            <span className="font-mono font-semibold text-[var(--accent)] mr-2">Q3</span>
            <strong className="text-[var(--text-primary)]">
              Are learned biological features reproducible across independent training seeds (42, 137, 256)?
            </strong>
          </div>
          <span className="font-mono text-[11px] text-[var(--text-secondary)]">
            119/126 concepts in 3/3 seeds (94.4%) · 75 exact 3-seed partner matches · Random null p99 ≈ 0.144
          </span>
        </div>

        <div className="atlas-card overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-[var(--surface-subtle)] border-b border-[var(--border)] text-[var(--text-secondary)]">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Mechanistic Concept</th>
                <th className="px-3 py-2.5 font-semibold">Seed Pair</th>
                <th className="px-3 py-2.5 font-semibold">Matched Latents</th>
                <th className="px-3 py-2.5 font-semibold"><GlossaryLink termId="cosine-similarity">Decoder Cosine</GlossaryLink></th>
                <th className="px-3 py-2.5 font-semibold"><GlossaryLink termId="spearman-correlation">Act. Spearman ρ</GlossaryLink></th>
                <th className="px-3 py-2.5 font-semibold">Exact Peak AA Match</th>
                <th className="px-3 py-2.5 font-semibold">Ser195 Offsets</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)] font-mono-tabular">
              {data.m2b_cross_seed.slice(0, 12).map((r, i) => (
                <tr key={i} className="hover:bg-[var(--surface-subtle)]/50">
                  <td className="px-4 py-2 font-medium text-[var(--text-primary)]">{String(r.concept)}</td>
                  <td className="px-3 py-2">{String(r.seed_pair)}</td>
                  <td className="px-3 py-2">
                    z[{String(r.latent_a)}] ↔ z[{String(r.latent_b)}]
                  </td>
                  <td className="px-3 py-2 text-[var(--accent)] font-semibold">{fmtFixed(Number(r.decoder_cosine), 4)}</td>
                  <td className="px-3 py-2">{fmtFixed(Number(r.act_clu_spearman_rho), 3)}</td>
                  <td className="px-3 py-2">{fmtPct(Number(r.peak_exact_match_rate), 1)}</td>
                  <td className="px-3 py-2">
                    {String(r.median_offset_vs_ser195_a)} / {String(r.median_offset_vs_ser195_b)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="px-4 py-2.5 border-t border-[var(--border)] text-[11px] text-[var(--text-secondary)]">
            Limitation: Single-latent (k=1) Trypsin/Chymotrypsin selection shows compositional degeneracy between seed 42 and seeds 137/256 (cos 0.03 vs 0.902 between 137 &amp; 256), whereas catalytic His/Ser and Val213 replicate cleanly across all 3 seeds. Source: <span className="font-mono">m2b_cross_seed_correspondence.csv</span>.
          </div>
        </div>
      </section>

      {/* QUESTION 4: OUT-OF-SAMPLE GENERALIZATION */}
      <section className="space-y-4">
        <div className="atlas-card-subtle p-4 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div>
            <span className="font-mono font-semibold text-[var(--accent)] mr-2">Q4</span>
            <strong className="text-[var(--text-primary)]">
              Do frozen associations generalize to unseen proteins (0% 70%-ID MMseqs2 overlap)?
            </strong>
          </div>
          <span className="font-mono text-[11px] text-[var(--text-secondary)]">
            Milestone 3B: 660 reviewed Swiss-Prot (159 S1A, 183 S8, 318 BG) + 400 segregated EC (G_eff = 190.5)
          </span>
        </div>

        <div className="grid lg:grid-cols-2 gap-6">
          <EChartsBox
            option={m3bBioOption}
            height={330}
            title="Prospective 0%-Overlap Confirmation (Zero Feature Re-Selection)"
            subtitle="Frozen m2a_s1a10 latents hold 0.989 His57, 0.816 Ser195, and 0.930 <1% BG F1 where Trial 140 (0.494) and Random (0.510) collapse."
            exportName="m3b_prospective_confirmation"
            csvRows={data.m3b_prospective_bio}
            footer="Caveat: 100% of reviewed Swiss-Prot EC 3.4.21.4/35/1/36 overlapped s1a70 at ≥70% ID, so the 0%-overlap k=8 EC panel uses explicitly segregated IPR001314-verified UniProtKB entries."
          />

          <EChartsBox
            option={retentionOption}
            height={330}
            title="Stage 1B Discovery → M3B Held-Out CW-F1 Retention"
            subtitle="Re-scoring discovery-selected (latent, quantile) pairs on 660 unseen Swiss-Prot proteins without re-tuning (52/83 confirmed, mean F1=0.693)."
            exportName="stage1b_discovery_vs_m3b_retention"
            csvRows={data.stage1b_multiscale}
            footer="Preserved negative diagnostic: Val213 z[6413] drops in rigid integer-offset F1 (0.759 → 0.047) because longer Swiss-Prot enzymes (396 AA) shift loop offsets (+14 → +15)."
          />
        </div>
      </section>

      {/* QUESTION 5: BLINDED LLM VERIFICATION & UNEXPLAINED DICTIONARY TAIL */}
      <section className="space-y-4">
        <div className="atlas-card-subtle p-4 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div>
            <span className="font-mono font-semibold text-[var(--accent)] mr-2">Q5</span>
            <strong className="text-[var(--text-primary)]">
              Can Gemini Neon auto-interpretation be verified blindly — and how much of the 32K dictionary remains unexplained?
            </strong>
          </div>
          <span className="font-mono text-[11px] text-[var(--text-secondary)]">
            431 latents + 80 shuffled null · MWU p = 1.54e-18 · 28.0% verified / 71.5% unannotated
          </span>
        </div>

        <div className="grid lg:grid-cols-12 gap-6">
          <div className="lg:col-span-7">
            <EChartsBox
              option={llmSimOption}
              height={320}
              title="Stage 2 Gemini Neon Blinded Held-Out Simulation vs. Shuffled Null"
              subtitle="Matched descriptions achieve r = 0.496 (Pos Controls 0.725, Unexplained BG 0.616 [73.8% verified], Protease 0.363) vs -0.003 shuffled null."
              exportName="stage2_llm_sim_vs_shuffled_null"
              csvRows={data.stage2_matched_points}
              footer={`Model: ${data.stage2_resolved_model?.model_id ?? "gemini-4-neon"} · 942 API calls · Conservative spend $${Number(data.stage2_api_spend?.estimated_total_usd ?? 25.51).toFixed(2)} (hard cap $50).`}
            />
          </div>
          <div className="lg:col-span-5">
            <EChartsBox
              option={coverageOption}
              height={320}
              title="Full 32,768-Feature Dictionary Coverage Accounting"
              subtitle="9,175 features (28.0%) are statistically or held-out LLM verified; 23,417 (71.5%) remain unannotated local/tail features."
              exportName="dictionary_coverage_breakdown"
              footer="Honest accounting: automated labels are hypotheses; causal specificity is evaluated directly in Section Q6 (Gate F) below."
            />
          </div>
        </div>
      </section>

      {/* QUESTION 6: CAUSAL INTERVENTIONS (GATE F) */}
      {data.gate_f && (
        <section id="gate-f" className="space-y-4">
          <div className="atlas-card-subtle p-4 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div>
              <span className="font-mono font-semibold text-[var(--accent)] mr-2">Q6 · Gate F</span>
              <strong className="text-[var(--text-primary)]">
                Causal Interventions (Gate F): Do learned SAE latents causally control ProGen-3 predictions and generations?
              </strong>
            </div>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded-full bg-sky-500/10 text-sky-700 dark:text-sky-300 border border-sky-500/25 font-semibold">
              Gate F: PARTIAL (C1 PASS · C2 PASS · C3 PARTIAL)
            </span>
          </div>

          <div className="grid lg:grid-cols-2 gap-6">
            <EChartsBox
              option={gateFKnockoutOption}
              height={390}
              title="Part 1: Teacher-Forced Localized Knockout (z_j → 0, n = 34 S1A Clusters)"
              subtitle="13/16 targets achieve strictly positive causal suppression beating both matched random & orthogonal controls (95% CI > 0, KL_off ≤ 0.10); 11/16 also keep S8 & BG KL < S1A KL."
              exportName="gate_f_part1_localized_knockout"
              csvRows={data.gate_f.localized_knockout_16}
              footer="Lead winner: Gly193 z[22583] (+0.637 signed Δlogit at KL_off = 3.9e-5, 152× S1A-vs-BG KL selectivity). Saturated WT anchors Ser195 z[14459] (+0.009) and SWG216 z[28803] (+0.005) fail knockout."
            />

            <EChartsBox
              option={gateFFrontierOption}
              height={390}
              title="Part 2: Strict B = 1 Autoregressive Controllability Frontier (−16σ..+16σ)"
              subtitle="Gly193 z[22583] achieves strict directional GDSGG[PA] suppression at −8σ (38.0% vs 57.8% orth, p=1.5e-4) & −12σ (0.0% vs 9.4% orth) plus +17..+30 pp bipolar protection at +8..+16σ."
              exportName="gate_f_part2_autoregressive_frontier"
              csvRows={data.gate_f.frontier_dose_sweep}
              footer="Honest negatives: Tryp/Chym z[17315] tracks matched orthogonal across all doses on D189 (all p_orth > 0.14); Cys191-220 orth over-suppressed target at −8..−16σ; 64/24 AA short prefixes collapse unsteered S1A fold priors (0.0% GDSGG[PA])."
            />
          </div>

          <div className="grid md:grid-cols-3 gap-3.5 text-xs">
            <div className="atlas-card p-4 space-y-1.5">
              <div className="font-semibold text-[var(--text-primary)]">C1 Invariant Integrity — PASS</div>
              <p className="text-[var(--text-secondary)] leading-relaxed">
                Exact <span className="font-mono text-[var(--text-primary)]">0.0</span> teacher-forced zero-delta, <span className="font-mono">0.0</span> Layer-6 suffix diff, and bit-identical strict <span className="font-mono">B = 1</span> KV-cache generation (greedy, sampled, and non-zero +8σ match vs <span className="font-mono">model.generate</span>).
              </p>
            </div>
            <div className="atlas-card p-4 space-y-1.5">
              <div className="font-semibold text-[var(--text-primary)]">C2 Teacher-Forced Specificity — PASS</div>
              <p className="text-[var(--text-secondary)] leading-relaxed">
                <span className="font-mono text-[var(--text-primary)]">65</span> strictly positive rows (<span className="font-mono">13/16</span> targets) beat random &amp; orthogonal controls at <span className="font-mono">KL_off ≤ 0.10</span>; <span className="font-mono">11/16</span> also satisfy <span className="font-mono">S8 &amp; BG KL &lt; S1A KL</span> (e.g., <span className="font-mono">Gly193</span>, <span className="font-mono">Cys191-220</span>, bidirectional <span className="font-mono">z[17315]</span>).
              </p>
            </div>
            <div className="atlas-card p-4 space-y-1.5">
              <div className="font-semibold text-[var(--text-primary)]">C3 Autoregressive Frontier — PARTIAL</div>
              <p className="text-[var(--text-secondary)] leading-relaxed">
                <span className="font-mono text-[var(--text-primary)]">1/3</span> frontier targets (<span className="font-mono">Gly193 z[22583]</span>) clears strict directional control with <span className="font-mono">3.6×</span> lower BG ΔFlu (<span className="font-mono">+0.041</span> vs <span className="font-mono">+0.150</span>), but local 35-AA suffix ΔNLL exceeds <span className="font-mono">+0.25</span> at <span className="font-mono">|α|≥8σ</span> and S1-pocket <span className="font-mono">D189</span> rewriting fails.
              </p>
            </div>
          </div>
        </section>
      )}

      {/* MILESTONE 5: 3D STRUCTURAL VALIDATION (GLY193 z[22583]) */}
      {milestone5 && (
        <section id="milestone-5" className="space-y-5 scroll-mt-20">
          <div className="atlas-card-subtle p-4 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div>
              <span className="font-mono font-semibold text-[var(--accent)] mr-2">Q7 · Milestone 5</span>
              <strong className="text-[var(--text-primary)]">
                Milestone 5: 3D Structural Validation (Gly193 z[22583]) — Does autoregressive steering selectively distort 3D oxyanion-hole geometry?
              </strong>
            </div>
            <span className="font-mono text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-500/25 font-semibold">
              COMPLETE · 84 MSA-Only AF3 Folds
            </span>
          </div>

          <Gly193PocketComparator data={milestone5} />
          <Milestone5ConditionCharts data={milestone5} />

          {/* Condition-Level Scorecard Table */}
          <div className="atlas-card p-5 space-y-3 overflow-x-auto">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                Condition-Level Structural Geometry Scorecard (n = 16 Paired Folds / Condition; WT n = 4)
              </h3>
              <span className="text-[11px] font-mono text-[var(--text-tertiary)]">
                PDB Refs: 1S0Q 193N–195N = 4.20 Å · 4CHA = 4.37 Å
              </span>
            </div>
            <table className="w-full text-xs border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] text-left text-[11px] font-mono text-[var(--text-tertiary)]">
                  <th className="py-2 pr-3">Condition</th>
                  <th className="py-2 px-2 text-right">GDSGG[PA]</th>
                  <th className="py-2 px-2 text-right">Ser195 Ret.</th>
                  <th className="py-2 px-2 text-right">Local pLDDT</th>
                  <th className="py-2 px-2 text-right">pTM</th>
                  <th className="py-2 px-2 text-right">Scaffold RMSD (Å)</th>
                  <th className="py-2 px-2 text-right">Local RMSD (Å)</th>
                  <th className="py-2 px-2 text-right">193N–195N (Å)</th>
                  <th className="py-2 pl-2 text-right">His57–Ser195 (Å, n)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)] font-mono-tabular">
                {(
                  [
                    ["wt_ref", "AF3 WT Ref (n=4)"],
                    ["alpha_0", "Baseline (α = 0)"],
                    ["target_minus8s", "Target −8σ"],
                    ["orth_minus8s", "Orthogonal −8σ"],
                    ["target_plus8s", "Target +8σ"],
                    ["orth_plus8s", "Orthogonal +8σ"],
                  ] as const
                ).map(([key, label]) => {
                  const row = milestone5.condition_summary[key];
                  if (!row) return null;
                  const isHighlight = key === "target_minus8s";
                  return (
                    <tr
                      key={key}
                      className={isHighlight ? "bg-rose-500/5 font-semibold" : ""}
                    >
                      <td className="py-2 pr-3 font-sans font-medium text-[var(--text-primary)]">{label}</td>
                      <td className="py-2 px-2 text-right">{(row.gdsggp_rate * 100).toFixed(1)}%</td>
                      <td className="py-2 px-2 text-right">{(row.ser195_retained_rate * 100).toFixed(1)}%</td>
                      <td className="py-2 px-2 text-right">{fmtFixed(row.local_window_plddt.median, 2)}</td>
                      <td className="py-2 px-2 text-right">{fmtFixed(row.ptm.median, 3)}</td>
                      <td className="py-2 px-2 text-right">{fmtFixed(row.scaffold_ca_rmsd_vs_wt.median, 2)}</td>
                      <td className="py-2 px-2 text-right">{fmtFixed(row.local_window_ca_rmsd_vs_wt.median, 2)}</td>
                      <td
                        className={`py-2 px-2 text-right ${
                          (row.oxyanion_n193_n195_dist_a.median ?? 0) > 5.0
                            ? "text-rose-600 dark:text-rose-400 font-semibold"
                            : ""
                        }`}
                      >
                        {fmtFixed(row.oxyanion_n193_n195_dist_a.median, 2)}
                      </td>
                      <td className="py-2 pl-2 text-right">
                        {fmtFixed(row.his57_ne2_ser195_og_dist_a.median, 2)} ({row.his57_ne2_ser195_og_dist_a.n})
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Honest Scientific Nuances */}
          <div className="grid md:grid-cols-2 gap-3.5 text-xs">
            <div className="atlas-card p-4 space-y-1.5">
              <div className="font-semibold text-[var(--text-primary)]">
                Multi-Domain Hinge Mobility Caveat (O19045 &amp; P25155)
              </div>
              <p className="text-[var(--text-secondary)] leading-relaxed">
                Full-length reviewed M3B backbones <span className="font-mono text-[var(--text-primary)]">O19045</span> (490 AA) and <span className="font-mono text-[var(--text-primary)]">P25155</span> (475 AA) include flexible N-terminal non-catalytic domains, yielding <span className="font-mono">8–15 Å</span> whole-scaffold Cα RMSD even at unsteered <span className="font-mono">α = 0</span> (<span className="font-mono">pTM = 0.61–0.66</span> matching WT). Single-domain <span className="font-mono text-[var(--text-primary)]">P00766</span> isolates scaffold preservation cleanly (<span className="font-mono">0.42–1.17 Å</span> scaffold RMSD across all 5 conditions vs. <span className="font-mono">10.33 Å</span> local 35-AA loop distortion under Target −8σ).
              </p>
            </div>
            <div className="atlas-card p-4 space-y-1.5">
              <div className="font-semibold text-[var(--text-primary)]">
                Protective-Preservation Nuance on the +8σ Arm
              </div>
              <p className="text-[var(--text-secondary)] leading-relaxed">
                Because <span className="font-mono text-[var(--text-primary)]">Orthogonal +8σ</span> retains native <span className="font-mono">193 N–195 N</span> backbone spacing (<span className="font-mono">4.24 Å</span>, paired perm <span className="font-mono">p = 0.979</span> vs. Target +8σ) even when mutating catalytic Ser195, the <span className="font-mono">+8σ</span> advantage of <span className="font-mono text-[var(--text-primary)]">Target +8σ</span> is specifically protective preservation of catalytic <span className="font-mono">Ser195</span> (<span className="font-mono">100.0%</span> vs. <span className="font-mono">37.5%</span>) and global <span className="font-mono">pTM</span> (<span className="font-mono">0.745</span> vs. <span className="font-mono">0.735</span>, <span className="font-mono">p = 0.0439</span>) rather than super-native tightening beyond <span className="font-mono">α = 0</span>.
              </p>
            </div>
          </div>
        </section>
      )}

      {/* MILESTONE 5B: VAL213 z[6413] STRUCTURAL REPLICATION (84 FOLDS) */}
      {milestone5b && (
        <section id="milestone-5b" className="space-y-5 scroll-mt-20">
          <div className="atlas-card-subtle p-4 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div>
              <span className="font-mono font-semibold text-[var(--accent)] mr-2">Q8 · Milestone 5B</span>
              <strong className="text-[var(--text-primary)]">
                Milestone 5B: Val213 z[6413] Structural Replication (84 Folds) — Does end-to-end steering replicate on a second S1A module?
              </strong>
            </div>
            <span className="font-mono text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-500/25 font-semibold">
              COMPLETE · Stage 1 PASS · 84 AF3 Folds
            </span>
          </div>

          <Milestone5bCharts data={milestone5b} />
          <Val213StrandComparator data={milestone5b} />

          {/* Biophysical Contrast Callout: Gly193 vs Val213/SWG216 */}
          <div className="atlas-card p-4 border-l-4 border-l-[var(--accent)] space-y-1.5 text-xs">
            <div className="font-semibold text-[var(--text-primary)]">
              Biophysical Contrast — Strained Oxyanion Hole (Gly193) vs. Disulfide-Pinned β-Strand (SWG216)
            </div>
            <p className="text-[var(--text-secondary)] leading-relaxed">
              Together, Milestone 5 and Milestone 5B span <span className="font-mono text-[var(--text-primary)]">168</span> identical MSA-only AlphaFold 3 folds across two independent Layer 6 latents and reveal why local structural geometry governs steering outcomes: ablating the strained left-handed <span className="font-mono text-[var(--text-primary)]">Gly193 z[22583]</span> oxyanion hole (<span className="font-mono">φ ≈ +100°, ψ ≈ −22°</span>) triggers a large <span className="font-mono text-rose-600 dark:text-rose-400">+1.85 Å</span> backbone expansion (<span className="font-mono">6.10 vs 4.23 Å</span> orth, <span className="font-mono">p = 0.0014</span>) and <span className="font-mono">−27</span> local pLDDT collapse, whereas fluent <span className="font-mono">±8σ</span> steering on <span className="font-mono text-[var(--text-primary)]">Val213 z[6413]</span> drives strong inverted bipolar <span className="font-mono">[S/T]WG</span> sequence control (<span className="font-mono">75.5%</span> vs <span className="font-mono">43.2%</span> orth, <span className="font-mono">p = 1.52e-10</span>; <span className="font-mono">ΔNLL_suffix = +0.0058</span>) while the rigid, <span className="font-mono">Cys191–Cys220</span> disulfide-pinned β-strand absorbs side-chain changes with only sub-Ångström backbone modulation (<span className="font-mono">0.120 vs 0.187 Å</span>, <span className="font-mono">p = 0.0288</span>; intact <span className="font-mono">1.95 Å</span> S–S bridge).
            </p>
          </div>
        </section>
      )}

      {/* MILESTONES 5C/5D + PHASE 2A/2B/2B-AF3 */}
      <Phase2ValidationSections
        milestone5c={milestone5c}
        milestone5d={milestone5d}
        phase2a={phase2a}
        phase2b={phase2b}
      />
    </div>
  );
}
