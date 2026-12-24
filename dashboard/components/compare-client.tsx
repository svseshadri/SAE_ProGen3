"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { GitCompare, Plus, Sparkles, X } from "lucide-react";
import type * as echarts from "echarts";
import type { AtlasFeatureCompact, FeatureRich, LatentExemplars } from "@/lib/schemas";
import { EChartsBox } from "@/components/echarts-box";
import {
  fmtConceptName,
  fmtFixed,
  fmtMilestone4Tier,
  fmtOddsRatio,
  fmtOffset,
  fmtPValue,
  fmtPct,
  fmtVerificationBadge,
} from "@/lib/format";

export type ComparedFeatureBundle = {
  summary: AtlasFeatureCompact;
  rich: FeatureRich | null;
  partners: {
    partner_s42: number | null;
    max_cos_s42: number | null;
    partner_s256: number | null;
    max_cos_s256: number | null;
    n_firing_seqs: number | null;
    median_active_tok: number | null;
    top_residue_concept: string | null;
    top_residue_cw_f1: number | null;
  };
  exemplars: LatentExemplars | null;
};

const COMPARE_PRESETS = [
  {
    name: "S1A Catalytic Triad (His57 · Asp102 · Ser195)",
    ids: [14459, 23728, 23839],
    note: "Exact 1-AA catalytic base, acid, and nucleophile detectors.",
  },
  {
    name: "S1 Specificity Pocket (Asp189 · Val213 · PGVYTK · Oxyanion)",
    ids: [4021, 6413, 19863, 31870],
    note: "Determinants of Trypsin vs. Chymotrypsin substrate recognition.",
  },
  {
    name: "Catalytic Disulfides & Structural Anchors",
    ids: [12026, 22462, 17428, 5343],
    note: "Cys42–58, Cys191–220, and Trp141 conserved fold markers.",
  },
];

const FEATURE_COLORS = ["#635BFF", "#06B6D4", "#10B981", "#F59E0B"];

export function CompareClient({ features }: { features: ComparedFeatureBundle[] }) {
  const router = useRouter();
  const [addInput, setAddInput] = useState("");
  const [addError, setAddError] = useState<string | null>(null);

  const currentIds = features.map((f) => f.summary.id);

  function updateIds(nextIds: number[]) {
    const dedup = Array.from(new Set(nextIds.filter((n) => Number.isInteger(n) && n >= 0 && n <= 32767))).slice(0, 4);
    router.push(`/compare?ids=${dedup.join(",")}`);
  }

  function handleAdd(e: React.FormEvent) {
    e.preventDefault();
    setAddError(null);
    const cleaned = addInput.trim().replace(/^z\[(\d+)\]$/i, "$1");
    const parsed = Number(cleaned);
    if (!Number.isInteger(parsed) || parsed < 0 || parsed > 32767) {
      setAddError("Enter a valid feature index between 0 and 32767.");
      return;
    }
    if (currentIds.includes(parsed)) {
      setAddError(`z[${parsed}] is already in the comparison.`);
      return;
    }
    if (currentIds.length >= 4) {
      setAddError("Remove one feature first (maximum 4 side-by-side features).");
      return;
    }
    setAddInput("");
    updateIds([...currentIds, parsed]);
  }

  const barOption = useMemo<echarts.EChartsOption>(() => {
    const metrics = [
      "S1A Seq Fire",
      "S8 Seq Fire",
      "BG Seq Fire",
      "Top CW-F1",
      "M3B Held-Out F1",
      "3-Seed Cosine",
      "LLM Sim r",
    ];
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      legend: { bottom: 0, textStyle: { fontSize: 11 } },
      grid: { top: 24, left: 48, right: 20, bottom: 48 },
      xAxis: { type: "category", data: metrics, axisLabel: { fontSize: 11 } },
      yAxis: { type: "value", min: 0, max: 1, axisLabel: { fontSize: 11 } },
      series: features.map((f, idx) => ({
        name: `z[${f.summary.id}]`,
        type: "bar",
        barMaxWidth: 26,
        itemStyle: { color: FEATURE_COLORS[idx % FEATURE_COLORS.length], borderRadius: [4, 4, 0, 0] },
        data: [
          f.summary.s1a ?? 0,
          f.summary.s8 ?? 0,
          f.summary.bg ?? 0,
          f.summary.f1 ?? 0,
          f.summary.m3b_f1 ?? 0,
          f.summary.xcos ?? 0,
          Math.max(0, f.summary.llm_r ?? 0),
        ],
      })),
    };
  }, [features]);

  const csvRows = useMemo(
    () =>
      features.map((f) => ({
        latent_id: f.summary.id,
        concept: f.summary.concept ?? "",
        vstatus: f.summary.vstatus,
        scope: f.summary.scope,
        s1a_fire: f.summary.s1a ?? "",
        s8_fire: f.summary.s8 ?? "",
        bg_fire: f.summary.bg ?? "",
        top_cw_f1: f.summary.f1 ?? "",
        m3b_f1: f.summary.m3b_f1 ?? "",
        min_cross_seed_cos: f.summary.xcos ?? "",
        llm_sim_r: f.summary.llm_r ?? "",
        offset_ser195: f.summary.off_ser ?? "",
      })),
    [features]
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1.5">
          <div className="inline-flex items-center gap-2 text-xs font-medium text-[var(--accent)]">
            <GitCompare className="h-3.5 w-3.5" />
            <span>Side-by-Side Feature Comparison</span>
          </div>
          <h1 className="text-2xl font-semibold tracking-tight">Compare Learned SAE Features</h1>
          <p className="text-sm text-[var(--text-secondary)] max-w-3xl">
            Inspect up to 4 features from <code className="font-mono text-xs">m2a_s1a10_fullseq_auxk</code> (seed 137)
            side by side across firing selectivity, multi-scale enrichment, Ser195 coordinate alignment, 3-seed
            universality, and blinded Gemini Neon verification.
          </p>
        </div>

        {/* Add feature form */}
        <form onSubmit={handleAdd} className="flex flex-col items-end gap-1">
          <div className="flex items-center gap-2">
            <input
              type="text"
              value={addInput}
              onChange={(e) => setAddInput(e.target.value)}
              placeholder="Add ID (e.g. 4021)"
              className="w-40 px-3 py-1.5 text-xs font-mono rounded-lg bg-[var(--surface)] border border-[var(--border)] focus:outline-none focus:ring-2 focus:ring-[var(--accent)]"
            />
            <button
              type="submit"
              disabled={currentIds.length >= 4}
              className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium rounded-lg bg-[var(--accent)] text-white disabled:opacity-40"
            >
              <Plus className="h-3.5 w-3.5" />
              Add
            </button>
          </div>
          {addError && <span className="text-[11px] text-red-500">{addError}</span>}
        </form>
      </div>

      {/* Curated comparison presets */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
        {COMPARE_PRESETS.map((preset) => (
          <button
            key={preset.name}
            type="button"
            onClick={() => updateIds(preset.ids)}
            className="atlas-card p-3.5 text-left hover:border-[var(--accent)] transition space-y-1"
          >
            <div className="text-xs font-semibold flex items-center gap-1.5">
              <Sparkles className="h-3.5 w-3.5 text-[var(--accent)] shrink-0" />
              <span>{preset.name}</span>
            </div>
            <div className="text-[11px] text-[var(--text-secondary)]">{preset.note}</div>
            <div className="text-[10px] font-mono text-[var(--accent)]">
              {preset.ids.map((id) => `z[${id}]`).join(" · ")}
            </div>
          </button>
        ))}
      </div>

      {/* Selected Feature Chips */}
      <div className="flex flex-wrap items-center gap-2">
        {features.map((f, idx) => (
          <div
            key={f.summary.id}
            className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full border border-[var(--border)] bg-[var(--surface)] text-xs"
          >
            <span
              className="h-2.5 w-2.5 rounded-full"
              style={{ backgroundColor: FEATURE_COLORS[idx % FEATURE_COLORS.length] }}
            />
            <Link href={`/features/${f.summary.id}`} className="font-mono font-semibold hover:text-[var(--accent)]">
              z[{f.summary.id}]
            </Link>
            <span className="text-[var(--text-secondary)] max-w-[160px] truncate">
              {fmtConceptName(f.summary.concept)}
            </span>
            {features.length > 1 && (
              <button
                type="button"
                aria-label={`Remove z[${f.summary.id}]`}
                onClick={() => updateIds(currentIds.filter((id) => id !== f.summary.id))}
                className="text-[var(--text-secondary)] hover:text-red-500"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
        ))}
      </div>

      {/* Quantitative Profile Chart */}
      <div className="atlas-card p-5 space-y-3">
        <EChartsBox
          title="Normalized Selectivity, Validation & Cross-Seed Universality Profile"
          subtitle="Direct comparison across key [0, 1] metrics (missing metrics plot at 0 and are shown as — in the table below)."
          option={barOption}
          height={320}
          exportName={`compare_${currentIds.join("_")}`}
          csvRows={csvRows}
        />
      </div>

      {/* Side-by-side Aligned Table */}
      <div className="atlas-card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-left">
                <th className="py-3 px-4 font-semibold text-[var(--text-secondary)] w-48">Metric / Property</th>
                {features.map((f, idx) => (
                  <th key={f.summary.id} className="py-3 px-4 font-semibold min-w-[200px]">
                    <div className="flex items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: FEATURE_COLORS[idx % FEATURE_COLORS.length] }}
                      />
                      <Link href={`/features/${f.summary.id}`} className="font-mono text-sm text-[var(--accent)] hover:underline">
                        z[{f.summary.id}]
                      </Link>
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              <tr>
                <td className="py-2.5 px-4 font-medium text-[var(--text-secondary)]">Verification Status</td>
                {features.map((f) => {
                  const b = fmtVerificationBadge(f.summary.vstatus);
                  return (
                    <td key={f.summary.id} className="py-2.5 px-4 font-medium">
                      {b.label}
                    </td>
                  );
                })}
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-medium text-[var(--text-secondary)]">Milestone 4 Steering Tier</td>
                {features.map((f) => {
                  const t = fmtMilestone4Tier(f.summary.m4);
                  return (
                    <td key={f.summary.id} className="py-2.5 px-4">
                      {t.label}
                    </td>
                  );
                })}
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-medium text-[var(--text-secondary)]">Top Statistical Concept</td>
                {features.map((f) => (
                  <td key={f.summary.id} className="py-2.5 px-4">
                    <div className="font-medium">{fmtConceptName(f.summary.concept)}</div>
                    <div className="text-[11px] text-[var(--text-secondary)] font-mono">
                      {f.summary.scale ?? "—"} · BH q = {fmtPValue(f.summary.q)}
                    </div>
                  </td>
                ))}
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-medium text-[var(--text-secondary)]">Spatial Scope &amp; Peak AA</td>
                {features.map((f) => (
                  <td key={f.summary.id} className="py-2.5 px-4 font-mono">
                    {f.summary.scope} · AA={f.summary.aa ?? "—"}
                    {f.partners.median_active_tok != null
                      ? ` · med ${f.partners.median_active_tok.toFixed(1)} tok/seq`
                      : ""}
                  </td>
                ))}
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-medium text-[var(--text-secondary)]">Ser195 Coordinate Offset</td>
                {features.map((f) => (
                  <td key={f.summary.id} className="py-2.5 px-4 font-mono">
                    {fmtOffset(f.summary.off_ser)}
                    {f.summary.iqr_ser != null ? ` (IQR ${f.summary.iqr_ser.toFixed(1)} AA)` : ""}
                  </td>
                ))}
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-medium text-[var(--text-secondary)]">Cohort Firing (S1A / S8 / BG)</td>
                {features.map((f) => (
                  <td key={f.summary.id} className="py-2.5 px-4 font-mono">
                    {fmtPct(f.summary.s1a)} / {fmtPct(f.summary.s8)} / {fmtPct(f.summary.bg)}
                    <div className="text-[10px] text-[var(--text-secondary)]">
                      BG tok fire: {fmtPct(f.summary.tok_bg, 3)} · S1A OR: {fmtOddsRatio(f.summary.or_s1a)}
                    </div>
                  </td>
                ))}
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-medium text-[var(--text-secondary)]">Discovery CW-F1 / M3B F1</td>
                {features.map((f) => (
                  <td key={f.summary.id} className="py-2.5 px-4 font-mono">
                    {fmtFixed(f.summary.f1, 3)} / {fmtFixed(f.summary.m3b_f1, 3)}
                    {f.summary.m3b_ok != null ? (f.summary.m3b_ok ? " ✓" : " ✗") : ""}
                  </td>
                ))}
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-medium text-[var(--text-secondary)]">Cross-Seed Partners (42 / 256)</td>
                {features.map((f) => (
                  <td key={f.summary.id} className="py-2.5 px-4 font-mono">
                    <div>
                      s42: {f.partners.partner_s42 != null ? `z[${f.partners.partner_s42}]` : "—"} (cos{" "}
                      {fmtFixed(f.partners.max_cos_s42, 3)})
                    </div>
                    <div>
                      s256: {f.partners.partner_s256 != null ? `z[${f.partners.partner_s256}]` : "—"} (cos{" "}
                      {fmtFixed(f.partners.max_cos_s256, 3)})
                    </div>
                  </td>
                ))}
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-medium text-[var(--text-secondary)]">Gemini Neon Mechanism</td>
                {features.map((f) => (
                  <td key={f.summary.id} className="py-2.5 px-4 align-top space-y-1">
                    <div className="font-medium">{f.summary.llm ?? "Not evaluated in Stage 2 LLM pass"}</div>
                    {f.rich?.biochemical_mechanism && (
                      <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
                        {f.rich.biochemical_mechanism}
                      </p>
                    )}
                    {f.summary.llm_r != null && (
                      <div className="font-mono text-[11px] text-cyan-600 dark:text-cyan-400">
                        Held-out r = {fmtFixed(f.summary.llm_r, 3)} · AUROC = {fmtFixed(f.summary.llm_auc, 3)}
                      </div>
                    )}
                  </td>
                ))}
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
