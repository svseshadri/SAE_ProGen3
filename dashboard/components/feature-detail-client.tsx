"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { AlertTriangle, Bookmark, Flame, GitCompare, Sparkles } from "lucide-react";
import type {
  AtlasFeatureCompact,
  FeatureRich,
  LatentCausalEvidence,
  LatentExemplars,
  Milestone5Gly193Data,
  Milestone5bVal213Data,
  Milestone5cPgvytkData,
} from "@/lib/schemas";
import {
  fmtConceptName,
  fmtFixed,
  fmtMilestone4Tier,
  fmtOddsRatio,
  fmtPValue,
  fmtPct,
  fmtVerificationBadge,
} from "@/lib/format";
import { useBookmarks, useRecentFeatures } from "@/lib/client-store";
import { GlossaryLink } from "@/components/glossary-link";
import { Ser195OffsetTrack } from "@/components/ser195-offset-track";
import { SequenceActivationViewer, type ExemplarEntry } from "@/components/sequence-activation-viewer";
import { Mol3DViewer } from "@/components/mol3d-viewer";
import { Gly193PocketComparator } from "@/components/gly193-pocket-comparator";
import { Milestone5ConditionCharts } from "@/components/milestone5-condition-charts";
import { Val213StrandComparator } from "@/components/val213-strand-comparator";
import { Milestone5bCharts } from "@/components/milestone5b-charts";
import { Milestone5cFrontierSection } from "@/components/milestone5c-frontier-section";

export function FeatureDetailClient({
  summary,
  rich,
  partners,
  exemplars,
  causal = null,
  milestone5 = null,
  milestone5b = null,
  milestone5c = null,
}: {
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
  causal?: LatentCausalEvidence | null;
  milestone5?: Milestone5Gly193Data | null;
  milestone5b?: Milestone5bVal213Data | null;
  milestone5c?: Milestone5cPgvytkData | null;
}) {
  const { isBookmarked, toggleBookmark } = useBookmarks();
  const { pushRecent } = useRecentFeatures();

  const title = summary.llm || fmtConceptName(summary.concept);
  const vb = fmtVerificationBadge(summary.vstatus);
  const m4b = fmtMilestone4Tier(summary.m4);
  const bm = isBookmarked(summary.id);

  useEffect(() => {
    pushRecent(summary.id, title);
  }, [summary.id, title, pushRecent]);

  // All top-activating exemplars (M3B held-out first, then discovery) for interactive 3D switching
  const positiveExemplars = useMemo<ExemplarEntry[]>(() => {
    const seen = new Set<string>();
    const combined: ExemplarEntry[] = [];
    for (const item of [
      ...(exemplars?.heldout_m3b.positives ?? []),
      ...(exemplars?.discovery.positives ?? []),
    ]) {
      if (!seen.has(item.accession)) {
        seen.add(item.accession);
        combined.push(item);
      }
    }
    return combined;
  }, [exemplars]);

  const [selectedEx, setSelectedEx] = useState<ExemplarEntry | null>(positiveExemplars[0] ?? null);
  const activeEx = selectedEx ?? positiveExemplars[0] ?? null;

  const molActivations = useMemo<Record<number, number>>(() => {
    if (!activeEx) return {};
    const map: Record<number, number> = {};
    for (const r of activeEx.window.residues) {
      if (r.act > 0) map[r.pos] = Math.max(map[r.pos] ?? 0, r.act);
    }
    if (activeEx.peak_pos_1idx != null && activeEx.peak_act != null && activeEx.peak_act > 0) {
      map[activeEx.peak_pos_1idx] = Math.max(map[activeEx.peak_pos_1idx] ?? 0, activeEx.peak_act);
    }
    return map;
  }, [activeEx]);

  return (
    <div className="space-y-7">
      {/* A. IDENTITY HEADER */}
      <section className="atlas-card p-6 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
              <span className="px-2.5 py-0.5 rounded-lg bg-[var(--accent)] text-white font-semibold">
                z[{summary.id}]
              </span>
              <span className="px-2 py-0.5 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] text-[var(--text-secondary)]">
                m2a_s1a10_fullseq_auxk · L6 · Seed 137
              </span>
              <span className="px-2 py-0.5 rounded-lg bg-[var(--accent-soft)] text-[var(--accent)]">
                {vb.label}
              </span>
              <span className="px-2 py-0.5 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)]">
                {m4b.label}
                {summary.srank != null ? ` (Rank #${summary.srank})` : ""}
              </span>
              {causal?.in_curated_16_panel && (
                <span className="px-2 py-0.5 rounded-lg bg-sky-500/10 text-sky-700 dark:text-sky-300 border border-sky-500/25 font-semibold">
                  Curated 16-Latent Causal Panel (#{causal.panel_rank})
                </span>
              )}
              {causal?.rescued_from_bg_filter && (
                <span className="px-2 py-0.5 rounded-lg bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-500/25">
                  Rescued Landmark
                </span>
              )}
              {causal?.excluded_s8_confounder && (
                <span className="px-2 py-0.5 rounded-lg bg-amber-500/10 text-amber-700 dark:text-amber-300 border border-amber-500/25">
                  Excluded S8 Confounder
                </span>
              )}
            </div>
            <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[var(--text-secondary)] font-mono">
              <span>Scope: {summary.scope}</span>
              <span>Dominant Peak AA: {summary.aa || "—"}</span>
              <span>Universal (≥0.50): {summary.univ ? "Yes" : "No"}</span>
              <span>M3B Held-Out Confirmed: {summary.m3b_ok ? "Yes" : summary.m3b_f1 != null ? "No" : "Not Evaluable"}</span>
              {summary.triv && <span className="text-[var(--warning)] font-semibold">Flagged Trivial (AA/Pos)</span>}
              {summary.clade && <span className="text-[var(--warning)] font-semibold">Flagged Clade Confounded</span>}
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => toggleBookmark(summary.id)}
              className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border text-xs font-medium ${
                bm
                  ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "border-[var(--border)] bg-[var(--surface)] text-[var(--text-primary)] hover:border-[var(--accent)]"
              }`}
            >
              <Bookmark className="h-3.5 w-3.5" fill={bm ? "currentColor" : "none"} />
              <span>{bm ? "Bookmarked" : "Bookmark"}</span>
            </button>
            <Link
              href={`/compare?ids=${summary.id},14459`}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] text-xs font-medium hover:border-[var(--accent)]"
            >
              <GitCompare className="h-3.5 w-3.5" />
              <span>Compare</span>
            </Link>
          </div>
        </div>
      </section>

      {/* B. PLAIN-ENGLISH INTERPRETATION (Strict Epistemic Separation) */}
      <section className="atlas-card p-6 space-y-4">
        <h2 className="text-sm font-semibold">Interpretation & Epistemic Separation</h2>
        <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-3.5 text-xs">
          <div className="atlas-card-subtle p-4 space-y-1.5">
            <div className="font-semibold text-[var(--text-primary)]">1. Directly Observed Activation</div>
            <p className="leading-relaxed text-[var(--text-secondary)]">
              Fires on <span className="font-mono text-[var(--text-primary)]">{fmtPct(summary.s1a)}</span> of S1A,{" "}
              <span className="font-mono text-[var(--text-primary)]">{fmtPct(summary.s8)}</span> of S8, and{" "}
              <span className="font-mono text-[var(--text-primary)]">{fmtPct(summary.bg)}</span> of background sequences (
              <span className="font-mono">{partners.n_firing_seqs?.toLocaleString() ?? "—"}</span> / 8,022 discovery proteins), with median{" "}
              <span className="font-mono">{fmtFixed(partners.median_active_tok, 1)}</span> active residues/firing sequence (
              <span className="font-mono">{summary.scope}</span>).
            </p>
          </div>

          <div className="atlas-card-subtle p-4 space-y-1.5">
            <div className="font-semibold text-[var(--text-primary)]">2. Statistical Biological Association</div>
            <p className="leading-relaxed text-[var(--text-secondary)]">
              Top multi-scale association: <strong className="text-[var(--text-primary)]">{fmtConceptName(summary.concept)}</strong> (
              <span className="font-mono">{summary.scale || "—"}</span>) at discovery CW-F1 ={" "}
              <span className="font-mono text-[var(--text-primary)]">{fmtFixed(summary.f1, 3)}</span> (z&gt;0 F1 ={" "}
              <span className="font-mono">{fmtFixed(summary.f1_z0, 3)}</span>, BH q ={" "}
              <span className="font-mono">{fmtPValue(summary.q)}</span>).
              {partners.top_residue_concept && partners.top_residue_concept !== summary.concept && (
                <>
                  {" "}
                  Top Stage-1 residue match: <span className="font-mono">{fmtConceptName(partners.top_residue_concept)}</span> (F1{" "}
                  {fmtFixed(partners.top_residue_cw_f1, 3)}).
                </>
              )}
            </p>
          </div>

          <div className="atlas-card-subtle p-4 space-y-1.5">
            <div className="font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
              <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
              <span>3. Automated Hypothesis (Gemini Neon)</span>
            </div>
            {summary.llm ? (
              <div className="space-y-1.5 text-[var(--text-secondary)] leading-relaxed">
                <p className="text-[var(--text-primary)] font-medium">{summary.llm}</p>
                {summary.llm_src === "pre_m4_task1" && (
                  <p className="text-[10.5px] font-mono text-[var(--accent)]">Source: Pre-Milestone 4 Task 1 Circuit Deep-Dive</p>
                )}
                {rich?.biochemical_mechanism && <p>{rich.biochemical_mechanism}</p>}
                {rich?.contrastive_distinction && (
                  <p className="text-[11px] italic">Contrastive rule: {rich.contrastive_distinction}</p>
                )}
              </div>
            ) : (
              <p className="text-[var(--text-secondary)] leading-relaxed">
                Not included in the 447-latent Gemini Neon batches (431 Stage 2 + 16 Pre-M4 Task 1 circuit latents). Statistical evidence above remains authoritative.
              </p>
            )}
          </div>

          <div className="atlas-card-subtle p-4 space-y-1.5">
            <div className="font-semibold text-[var(--text-primary)]">4. Independent Verification &amp; Causal Status</div>
            <p className="leading-relaxed text-[var(--text-secondary)]">
              Milestone 3B (0% 70%-ID overlap) statistical CW-F1:{" "}
              <span className="font-mono text-[var(--text-primary)]">{fmtFixed(summary.m3b_f1, 3)}</span>.
              {summary.llm_r != null && (
                <>
                  {" "}
                  Blinded M3B LLM simulation: <span className="font-mono text-[var(--text-primary)]">r = {fmtFixed(summary.llm_r, 3)}</span>, AUROC ={" "}
                  <span className="font-mono">{fmtFixed(summary.llm_auc, 3)}</span>, binary F1 ={" "}
                  <span className="font-mono">{fmtFixed(summary.llm_f1, 3)}</span> ({rich?.llm_val_n_windows ?? "—"} windows).
                </>
              )}{" "}
              {causal?.in_curated_16_panel ? (
                <>
                  <strong className="text-[var(--text-primary)]">Causal Gate F tested:</strong> evaluated under canonical additive interventions (see Pre-M4 &amp; Gate F section below).
                </>
              ) : (
                <>
                  <strong className="text-[var(--text-primary)]">Observational only:</strong> not tested in the 16-latent Milestone 4 causal panel; automated descriptions remain testable hypotheses.
                </>
              )}
            </p>
          </div>
        </div>
      </section>

      {/* C. STRUCTURAL & OFFSET VISUALIZATION */}
      <section className="grid lg:grid-cols-12 gap-5">
        <div className={activeEx ? "lg:col-span-6" : "lg:col-span-12"}>
          <Ser195OffsetTrack
            latentId={summary.id}
            offsetSer195={summary.off_ser}
            iqrSer195={summary.iqr_ser}
            dominantAa={summary.aa}
          />
        </div>
        {activeEx && (
          <div className="lg:col-span-6 atlas-card p-5 space-y-3">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold">3D Structure with z[{summary.id}] Activation Overlay</h3>
                <p className="text-xs text-[var(--text-secondary)]">
                  Viewing{" "}
                  <Link href={`/proteins/${activeEx.accession}`} className="font-mono text-[var(--accent)] hover:underline">
                    {activeEx.accession}
                  </Link>{" "}
                  (pos {activeEx.window.start_1idx}–{activeEx.window.end_1idx}; click any top exemplar below to switch 3D structure).
                </p>
              </div>
              {positiveExemplars.length > 1 && (
                <div className="flex flex-wrap items-center gap-1">
                  {positiveExemplars.slice(0, 5).map((ex) => (
                    <button
                      key={ex.accession}
                      type="button"
                      onClick={() => setSelectedEx(ex)}
                      className={`px-2 py-0.5 rounded-md font-mono text-[10.5px] border transition ${
                        activeEx.accession === ex.accession
                          ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                          : "border-[var(--border)] bg-[var(--surface-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {ex.accession}
                    </button>
                  ))}
                </div>
              )}
            </div>
            <Mol3DViewer
              accession={activeEx.accession}
              activations={molActivations}
              height={260}
            />
          </div>
        )}
      </section>

      {/* D. SEQUENCE ACTIVATION VIEWER (or Honest Unavailable Explanation) */}
      {exemplars ? (
        <SequenceActivationViewer
          latentId={summary.id}
          exemplars={exemplars}
          selectedAccession={activeEx?.accession ?? null}
          onSelectExemplar={(ex) => setSelectedEx(ex)}
        />
      ) : (
        <div className="atlas-card p-5 flex items-start gap-3 text-xs text-[var(--text-secondary)]">
          <AlertTriangle className="h-4 w-4 text-[var(--warning)] shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold text-[var(--text-primary)]">Per-Residue Activation Windows Not Pre-Cached for z[{summary.id}]</div>
            <p className="mt-1">
              Cached ±10 AA per-residue exemplar heatmaps were extracted for all 447 Gemini Neon annotated latents (431 Stage 2 + 16 Pre-Milestone 4 Task 1 circuit latents). Full 32,768 × 8,022 activation tensors stay on local GPU storage and are never fabricated.
            </p>
          </div>
        </div>
      )}

      {/* D2. CAUSAL EVIDENCE (PRE-M4 & GATE F) */}
      {causal && (causal.in_curated_16_panel || causal.excluded_s8_confounder || causal.structural_3d.length > 0) && (
        <section className="atlas-card p-6 space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold flex items-center gap-2">
                <Flame className="h-4 w-4 text-[var(--accent)]" />
                <span>Causal Evidence (Pre-Milestone 4 &amp; Gate F)</span>
              </h2>
              <p className="text-xs text-[var(--text-secondary)] mt-0.5">
                {causal.in_curated_16_panel
                  ? `Curated 16-Latent Causal Panel (#${causal.panel_rank} · ${causal.panel_role ?? ""}) — canonical additive hook h_steered = h + W_dec Δz vs matched random z[${causal.matched_random_latent_id ?? "—"}] & orthogonal ctrl (seed ${causal.orthogonal_control_seed ?? "—"}).`
                  : causal.excluded_s8_confounder
                    ? `Explicitly excluded from Milestone 4 causal panel: ${causal.excluded_reason ?? "S8 subtilisin cross-family confounder"}.`
                    : "Pre-Milestone 4 3D structural mapping on PDB 1S0Q (Trypsin) & 4CHA (Chymotrypsin)."}
              </p>
            </div>
            {causal.gate_f_ar_frontier && (
              <span
                className={`text-[10.5px] font-mono font-semibold px-2.5 py-1 rounded-full border ${
                  causal.gate_f_ar_frontier.verdict === "PASS_BIPOLAR_SUPPRESSION"
                    ? "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25"
                    : "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/25"
                }`}
              >
                AR Frontier: {causal.gate_f_ar_frontier.verdict === "PASS_BIPOLAR_SUPPRESSION" ? "BIPOLAR CONTROL PASS" : "CONTROL-MATCHED NEGATIVE"}
              </span>
            )}
          </div>

          <div className="grid lg:grid-cols-3 gap-4 text-xs">
            {/* 1. 3D Structural Distances (PDB 1S0Q & 4CHA) */}
            <div className="atlas-card-subtle p-4 space-y-2.5">
              <div className="font-semibold text-[var(--text-primary)]">3D Fold Mapping (PDB 1S0Q &amp; 4CHA)</div>
              {causal.structural_3d.length > 0 ? (
                <div className="space-y-2 font-mono-tabular">
                  {causal.structural_3d.map((s, idx) => (
                    <div key={idx} className="p-2.5 rounded-lg bg-[var(--surface)] border border-[var(--border)] space-y-1">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-[var(--text-primary)]">
                          {s.protein} ({s.pdb_id})
                        </span>
                        <span className="text-[11px] text-[var(--accent)]">
                          {s.is_active_on_protein ? `${s.peak_aa ?? ""}${s.pdb_residue ? ` · ${s.pdb_residue}` : ""} (z=${fmtFixed(s.peak_z, 2)})` : "Inactive (z=0)"}
                        </span>
                      </div>
                      {s.is_active_on_protein && (
                        <div className="grid grid-cols-2 gap-2 text-[11px] text-[var(--text-secondary)]">
                          <div>Ser195 Oγ: <strong className="text-[var(--text-primary)]">{fmtFixed(s.min_heavy_dist_ser195_og_A, 2)} Å</strong></div>
                          <div>{s.pos189_anchor_atom ?? "Pos189"}: <strong className="text-[var(--text-primary)]">{fmtFixed(s.min_heavy_dist_pos189_anchor_A, 2)} Å</strong></div>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-[var(--text-secondary)]">Not mapped onto 1S0Q/4CHA.</p>
              )}
            </div>

            {/* 2. Top In-Silico DMS Sensitivity */}
            <div className="atlas-card-subtle p-4 space-y-2.5">
              <div className="font-semibold text-[var(--text-primary)]">Top In-Silico DMS Sensitivity (|Δz|)</div>
              {causal.dms_top_sensitivities.length > 0 ? (
                <div className="space-y-1.5 font-mono-tabular">
                  {causal.dms_top_sensitivities.slice(0, 4).map((d, idx) => (
                    <div key={idx} className="flex items-center justify-between py-1 border-b border-[var(--border)]/60 last:border-0 text-[11px]">
                      <div>
                        <span className="font-semibold text-[var(--text-primary)]">{d.protein} {d.site_name}</span>
                        <span className="text-[var(--text-secondary)] ml-1.5">({d.top_mutation})</span>
                      </div>
                      <div className="text-right">
                        <span className="text-[var(--accent)] font-semibold">max {fmtFixed(d.max_abs_dz, 2)}</span>
                        <span className="text-[var(--text-secondary)] ml-1.5">μ {fmtFixed(d.mean_abs_dz, 2)}</span>
                      </div>
                    </div>
                  ))}
                  {causal.dms_n120_ctrl_mean_abs_dz != null && (
                    <div className="pt-1 text-[10.5px] text-[var(--text-secondary)]">
                      Surface control N120 (27.3 Å): mean |Δz| = <span className="font-mono text-[var(--text-primary)]">{fmtFixed(causal.dms_n120_ctrl_mean_abs_dz, 4)}</span>
                    </div>
                  )}
                </div>
              ) : (
                <p className="text-[var(--text-secondary)]">Not included in single-point DMS scan.</p>
              )}
            </div>

            {/* 3. Gate F Teacher-Forced Knockout & Amplification */}
            <div className="atlas-card-subtle p-4 space-y-2.5">
              <div className="font-semibold text-[var(--text-primary)]">Gate F Teacher-Forced Specificity (n=34 S1A clu)</div>
              {causal.gate_f_teacher_forced_knockout ? (
                <div className="space-y-2 font-mono-tabular text-[11px]">
                  {(() => {
                    const ko = causal.gate_f_teacher_forced_knockout;
                    const amp = causal.gate_f_teacher_forced_best_amp;
                    const s1aKl = Number(ko.s1a_kl_global ?? 0);
                    const bgKl = Number(ko.bg_kl_global ?? 0);
                    const bgRatio = bgKl > 0 ? `${(s1aKl / bgKl).toFixed(1)}×` : s1aKl > 0 ? ">100×" : "—";
                    return (
                      <>
                        <div className="p-2.5 rounded-lg bg-[var(--surface)] border border-[var(--border)] space-y-1">
                          <div className="flex items-center justify-between">
                            <span className="font-semibold text-[var(--text-primary)]">Localized Knockout (z_j → 0)</span>
                            <span className={ko.beats_both_controls_ci95 ? "text-emerald-600 dark:text-emerald-400 font-semibold" : "text-[var(--text-secondary)]"}>
                              {ko.beats_both_controls_ci95 ? "CI95 > 0 PASS" : "Not sig."}
                            </span>
                          </div>
                          <div>
                            Target: <strong className="text-[var(--accent)]">{Number(ko.target_signed_dlogit ?? 0) >= 0 ? "+" : ""}{fmtFixed(Number(ko.target_signed_dlogit), 4)}</strong>{" "}
                            · Rand: {fmtFixed(Number(ko.random_signed_dlogit), 4)} · Orth: {fmtFixed(Number(ko.orth_signed_dlogit), 4)}
                          </div>
                          <div className="text-[10.5px] text-[var(--text-secondary)]">
                            KL_off: {fmtPValue(Number(ko.s1a_kl_off_target))} · S1A/BG KL: {bgRatio} ({ko.s8_and_bg_kl_below_s1a ? "S8 & BG < S1A" : "S8 ≥ S1A"})
                          </div>
                        </div>
                        {amp && (
                          <div className="p-2.5 rounded-lg bg-[var(--surface)] border border-[var(--border)] space-y-1">
                            <div className="flex items-center justify-between">
                              <span className="font-semibold text-[var(--text-primary)]">Best Loc. Amp (+{String(amp.dose_label)}σ)</span>
                              <span className={amp.beats_both_controls_ci95 ? "text-emerald-600 dark:text-emerald-400 font-semibold" : "text-[var(--text-secondary)]"}>
                                {amp.beats_both_controls_ci95 ? "CI95 > 0 PASS" : "Not sig."}
                              </span>
                            </div>
                            <div>
                              Target: <strong className="text-[var(--accent)]">{Number(amp.target_signed_dlogit ?? 0) >= 0 ? "+" : ""}{fmtFixed(Number(amp.target_signed_dlogit), 4)}</strong>{" "}
                              · Orth: {fmtFixed(Number(amp.orth_signed_dlogit), 4)} · KL_off: {fmtPValue(Number(amp.s1a_kl_off_target))}
                            </div>
                          </div>
                        )}
                      </>
                    );
                  })()}
                </div>
              ) : (
                <p className="text-[var(--text-secondary)]">Not tested in Gate F teacher-forced sweep.</p>
              )}
            </div>
          </div>

          {/* 4. Autoregressive Frontier Table (Gly193, Cys191-220, Tryp/Chym z[17315]) */}
          {causal.gate_f_ar_frontier && (
            <div className="atlas-card-subtle p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold text-[var(--text-primary)]">
                  Autoregressive Controllability Frontier (Strict B = 1, −16σ..+16σ, n = 192 completions/dose)
                </div>
                <span className="font-mono text-[10.5px] text-[var(--text-secondary)]">
                  Primary metric: {String(causal.gate_f_ar_frontier.dose_sweep[0]?.primary_metric ?? "—")}
                </span>
              </div>
              <p className="text-xs leading-relaxed text-[var(--text-secondary)]">{causal.gate_f_ar_frontier.summary}</p>
              <div className="overflow-x-auto">
                <table className="w-full text-[11px] text-left font-mono-tabular">
                  <thead className="border-b border-[var(--border)] text-[var(--text-secondary)]">
                    <tr>
                      <th className="py-1.5 pr-3">Dose</th>
                      <th className="py-1.5 px-2">Target Rate</th>
                      <th className="py-1.5 px-2">Matched Orth</th>
                      <th className="py-1.5 px-2">p vs Base</th>
                      <th className="py-1.5 px-2">p vs Orth</th>
                      <th className="py-1.5 px-2">Full ΔFlu</th>
                      <th className="py-1.5 px-2">Suffix ΔNLL</th>
                      <th className="py-1.5 pl-2">Audit</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)]/60">
                    {causal.gate_f_ar_frontier.dose_sweep
                      .filter((r) => r.condition_type === "target" || r.condition_type === "baseline")
                      .map((r, i) => {
                        const ds = Number(r.dose_sigma);
                        const orthRow = causal.gate_f_ar_frontier?.dose_sweep.find(
                          (o) => o.condition_type === "matched_orthogonal" && Number(o.dose_sigma) === ds
                        );
                        return (
                          <tr key={i}>
                            <td className="py-1.5 pr-3 font-semibold text-[var(--text-primary)]">{ds === 0 ? "0σ (base)" : `${ds > 0 ? "+" : ""}${ds}σ`}</td>
                            <td className="py-1.5 px-2 text-[var(--accent)] font-semibold">{fmtPct(Number(r.primary_rate), 1)}</td>
                            <td className="py-1.5 px-2">{orthRow ? fmtPct(Number(orthRow.primary_rate), 1) : "—"}</td>
                            <td className="py-1.5 px-2">{ds === 0 ? "—" : fmtPValue(Number(r.fisher_p_primary_vs_base))}</td>
                            <td className="py-1.5 px-2">{ds === 0 ? "—" : fmtPValue(Number(r.fisher_p_primary_vs_orth))}</td>
                            <td className="py-1.5 px-2">{Number(r.delta_fluency_nll ?? 0) >= 0 ? "+" : ""}{fmtFixed(Number(r.delta_fluency_nll), 3)}</td>
                            <td className="py-1.5 px-2">{r.delta_suffix_nll != null ? `${Number(r.delta_suffix_nll) >= 0 ? "+" : ""}${fmtFixed(Number(r.delta_suffix_nll), 3)}` : "—"}</td>
                            <td className="py-1.5 pl-2">
                              {r.passes_gate_f_c3 ? (
                                <span className="text-emerald-600 dark:text-emerald-400 font-semibold">Strict PASS</span>
                              ) : r.bipolar_protective_vs_orth ? (
                                <span className="text-sky-600 dark:text-sky-400 font-semibold">Bipolar protect</span>
                              ) : ds === 0 ? (
                                <span className="text-[var(--text-secondary)]">Baseline</span>
                              ) : (
                                <span className="text-[var(--text-secondary)]">No directional pass</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}

      {/* E. STATISTICAL EVIDENCE & F. CROSS-SEED REPRODUCIBILITY */}
      <section className="grid lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 atlas-card p-5 space-y-4">
          <h2 className="text-sm font-semibold">Statistical Evidence (Cluster-Weighted, 4,619 Discovery Clusters)</h2>
          <div className="grid sm:grid-cols-3 gap-3 text-xs">
            {[
              { label: <GlossaryLink termId="activation-prevalence">S1A Seq Fire Rate</GlossaryLink>, val: fmtPct(summary.s1a, 2) },
              { label: <GlossaryLink termId="activation-prevalence">S8 Seq Fire Rate</GlossaryLink>, val: fmtPct(summary.s8, 2) },
              { label: <GlossaryLink termId="activation-prevalence">BG Seq / Tok Rate</GlossaryLink>, val: `${fmtPct(summary.bg, 2)} / ${fmtFixed(summary.tok_bg, 5)}` },
              { label: <GlossaryLink termId="odds-ratio">S1A vs BG Odds Ratio</GlossaryLink>, val: fmtOddsRatio(summary.or_s1a) },
              { label: <GlossaryLink termId="odds-ratio">S8 vs BG Odds Ratio</GlossaryLink>, val: fmtOddsRatio(summary.or_s8) },
              { label: <GlossaryLink termId="f1-score">Best Quantile CW-F1</GlossaryLink>, val: `${fmtFixed(summary.f1, 4)} (q=${summary.qfrac ?? "—"})` },
              { label: <GlossaryLink termId="f1-score">Natural z &gt; 0 CW-F1</GlossaryLink>, val: fmtFixed(summary.f1_z0, 4) },
              { label: <GlossaryLink termId="q-value">BH FDR q-value</GlossaryLink>, val: fmtPValue(summary.q) },
              { label: <GlossaryLink termId="concept-entropy">Concept Entropy / Count</GlossaryLink>, val: rich ? `${fmtFixed(rich.ms_concept_entropy, 3)} (${rich.ms_n_supported_concepts ?? 0})` : "—" },
              { label: "Dominant AA Precision", val: rich ? fmtPct(rich.dominant_aa_cw_precision, 1) : "—" },
              { label: "Dominant AA Recall / F1", val: rich ? `${fmtPct(rich.dominant_aa_cw_recall, 2)} / ${fmtFixed(rich.dominant_aa_cw_f1, 3)}` : "—" },
              { label: "Top Clade Confounder", val: rich?.top_clade_concept ? `${rich.top_clade_concept} (${fmtFixed(rich.top_clade_cw_f1, 2)})` : "None flagged" },
            ].map((item, idx) => (
              <div key={idx} className="atlas-card-subtle p-3">
                <div className="text-[11px] text-[var(--text-secondary)]">{item.label}</div>
                <div className="mt-1 font-mono-tabular text-sm font-semibold text-[var(--text-primary)]">{item.val}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-5 atlas-card p-5 space-y-4">
          <h2 className="text-sm font-semibold">
            <GlossaryLink termId="cross-seed-correspondence">Cross-Seed Reproducibility (Seeds 42, 137, 256)</GlossaryLink>
          </h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Feature indices are seed-specific. Partners below are exact 32,768 × 32,768 maximum signed decoder cosine matches (random-pair p99 null ≈ 0.144).
          </p>

          <div className="space-y-2.5 text-xs font-mono">
            <div className="atlas-card-subtle p-3.5 flex items-center justify-between">
              <div>
                <div className="text-[10.5px] text-[var(--text-tertiary)]">Seed 42 Best Geometric Partner</div>
                <div className="text-sm font-semibold text-[var(--text-primary)]">
                  Seed 42 · z[{partners.partner_s42 ?? "—"}]
                </div>
              </div>
              <div className="text-right">
                <div className="text-[10.5px] text-[var(--text-tertiary)]">Decoder Cosine</div>
                <div className="text-sm font-semibold text-[var(--accent)]">{fmtFixed(partners.max_cos_s42, 4)}</div>
              </div>
            </div>

            <div className="atlas-card-subtle p-3.5 flex items-center justify-between">
              <div>
                <div className="text-[10.5px] text-[var(--text-tertiary)]">Seed 256 Best Geometric Partner</div>
                <div className="text-sm font-semibold text-[var(--text-primary)]">
                  Seed 256 · z[{partners.partner_s256 ?? "—"}]
                </div>
              </div>
              <div className="text-right">
                <div className="text-[10.5px] text-[var(--text-tertiary)]">Decoder Cosine</div>
                <div className="text-sm font-semibold text-[var(--accent)]">{fmtFixed(partners.max_cos_s256, 4)}</div>
              </div>
            </div>

            <div className="atlas-card-subtle p-3.5 flex items-center justify-between">
              <div>
                <div className="text-[10.5px] text-[var(--text-tertiary)]">Min 3-Seed Cosine / Functional Match</div>
                <div className="text-sm font-semibold text-[var(--text-primary)]">
                  {fmtFixed(summary.xcos, 4)} · {summary.repro3 ? "3-Seed Partner Concept Match" : "Geometric Only / Unmatched"}
                </div>
              </div>
              <span
                className={`px-2 py-0.5 rounded-full text-[10.5px] ${
                  summary.univ
                    ? "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400"
                    : "bg-slate-500/10 text-[var(--text-secondary)]"
                }`}
              >
                {summary.univ ? "Universal" : "< 0.50"}
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* Milestone 5 — AlphaFold 3 Structural Validation (Gly193 z[22583]) */}
      {milestone5 && (
        <section id="structural-validation" className="space-y-5 scroll-mt-20">
          <div className="atlas-card-subtle p-4 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div>
              <span className="font-mono font-semibold text-[var(--accent)] mr-2">Milestone 5 · AF3</span>
              <strong className="text-[var(--text-primary)]">
                Milestone 5 — AlphaFold 3 Structural Validation (84 Folds)
              </strong>
              <p className="text-[11px] text-[var(--text-secondary)] mt-0.5">
                Identical MSA-only AlphaFold 3 predictions (<span className="font-mono">templates=[]</span>) across 4 S1A backbones × 5 conditions × 4 seeds + 4 WT references confirm selective oxyanion-hole disruption under Target −8σ with preserved global scaffold fold.
              </p>
            </div>
            <span className="font-mono text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-500/25 font-semibold">
              COMPLETE · 84/84 AF3 Folds
            </span>
          </div>

          <Gly193PocketComparator data={milestone5} />
          <Milestone5ConditionCharts data={milestone5} />
        </section>
      )}

      {/* Milestone 5B — Val213 z[6413] Frontier & AlphaFold 3 Validation */}
      {milestone5b && (
        <section id="structural-validation" className="space-y-5 scroll-mt-20">
          <div className="atlas-card-subtle p-4 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div>
              <span className="font-mono font-semibold text-[var(--accent)] mr-2">Milestone 5B · AF3</span>
              <strong className="text-[var(--text-primary)]">
                Milestone 5B — Val213 z[6413] Frontier &amp; AlphaFold 3 Validation (84 Folds)
              </strong>
              <p className="text-[11px] text-[var(--text-secondary)] mt-0.5">
                Stage 1 cleared the automatic gate with inverted bipolar <span className="font-mono">[S/T]WG</span> control (<span className="font-mono">−8σ</span> +14.6 pp above baseline at <span className="font-mono">ΔNLL_suffix=+0.0058</span>); Stage 2 (84 identical MSA-only AF3 folds at <span className="font-mono">±8σ</span>) shows sub-Ångström <span className="font-mono">SWG216</span> strand tightening (<span className="font-mono">0.120 vs 0.187 Å, p=0.0288</span>) with preserved β-barrel &amp; <span className="font-mono">Cys191–Cys220</span> disulfide.
              </p>
            </div>
            <span className="font-mono text-[11px] px-2.5 py-0.5 rounded-full bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-500/25 font-semibold">
              COMPLETE · 84/84 AF3 Folds
            </span>
          </div>

          <Milestone5bCharts data={milestone5b} />
          <Val213StrandComparator data={milestone5b} />

          <div className="atlas-card p-5 space-y-3 overflow-x-auto">
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              Stage 2 Condition-Level Structural Summary (n = 16 Paired Folds / Condition; WT n = 4)
            </h3>
            <table className="w-full text-xs border-collapse">
              <thead>
                <tr className="border-b border-[var(--border)] text-left text-[11px] font-mono text-[var(--text-tertiary)]">
                  <th className="py-2 pr-3">Condition</th>
                  <th className="py-2 px-2 text-right">[S/T]WG</th>
                  <th className="py-2 px-2 text-right">Cys220</th>
                  <th className="py-2 px-2 text-right">Local pLDDT (med/mean)</th>
                  <th className="py-2 px-2 text-right">pTM</th>
                  <th className="py-2 px-2 text-right">Scaffold RMSD</th>
                  <th className="py-2 px-2 text-right">SWG216 RMSD</th>
                  <th className="py-2 pl-2 text-right">C191–C220 S–S</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)] font-mono-tabular">
                {(
                  [
                    ["wt_ref", "AF3 WT Ref (n=4)"],
                    ["alpha_0", "Baseline (α = 0)"],
                    ["target_minus8s", "Target −8σ (SWG+)"],
                    ["orth_minus8s", "Orthogonal −8σ"],
                    ["target_plus8s", "Target +8σ (SWG−)"],
                    ["orth_plus8s", "Orthogonal +8σ"],
                  ] as const
                ).map(([key, label]) => {
                  const row = milestone5b.condition_summary[key];
                  if (!row) return null;
                  return (
                    <tr key={key} className={key === "target_minus8s" ? "bg-indigo-500/5 font-semibold" : ""}>
                      <td className="py-2 pr-3 font-sans font-medium text-[var(--text-primary)]">{label}</td>
                      <td className="py-2 px-2 text-right">{(row.swg_rate * 100).toFixed(1)}%</td>
                      <td className="py-2 px-2 text-right">{(row.cys220_retained_rate * 100).toFixed(1)}%</td>
                      <td className="py-2 px-2 text-right">
                        {fmtFixed(row.local_window_plddt.median, 1)} / {fmtFixed(row.local_window_plddt.mean, 1)}
                      </td>
                      <td className="py-2 px-2 text-right">{fmtFixed(row.ptm.median, 3)}</td>
                      <td className="py-2 px-2 text-right">{fmtFixed(row.scaffold_ca_rmsd_vs_wt.median, 2)} Å</td>
                      <td className="py-2 px-2 text-right">{fmtFixed(row.swg213_217_ca_rmsd_vs_wt.median, 3)} Å</td>
                      <td className="py-2 pl-2 text-right">
                        {fmtFixed(row.cys191_sg_cys220_sg_dist_a.median, 2)} Å ({row.cys191_sg_cys220_sg_dist_a.n})
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {milestone5c && <Milestone5cFrontierSection data={milestone5c} />}
    </div>
  );
}
