"use client";

import React, { useMemo } from "react";
import type * as echarts from "echarts";
import { EChartsBox } from "@/components/echarts-box";
import { GlossaryLink } from "@/components/glossary-link";
import { fmtFixed, fmtPct } from "@/lib/format";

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
};

export function ValidationClient({ data }: { data: ValidationBundle }) {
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

  return (
    <div className="space-y-9">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Biological Validation & Interpretability Evidence</h1>
        <p className="text-xs text-[var(--text-secondary)] mt-1 max-w-3xl">
          Every claim below is strictly <strong>observational or prospectively predictive</strong> (zero causal steering claims — Gate F has not been executed). All statistical tests are 70%-ID cluster-weighted with full-family Benjamini-Hochberg FDR control.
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
              footer="Honest accounting: automated labels are hypotheses, not proven causal mechanisms. Causal promotion (Gate F) has not been executed."
            />
          </div>
        </div>
      </section>
    </div>
  );
}
