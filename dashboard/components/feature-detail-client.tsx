"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { AlertTriangle, Bookmark, GitCompare, Sparkles } from "lucide-react";
import type { AtlasFeatureCompact, FeatureRich, LatentExemplars } from "@/lib/schemas";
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

export function FeatureDetailClient({
  summary,
  rich,
  partners,
  exemplars,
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
                {rich?.biochemical_mechanism && <p>{rich.biochemical_mechanism}</p>}
                {rich?.contrastive_distinction && (
                  <p className="text-[11px] italic">Contrastive rule: {rich.contrastive_distinction}</p>
                )}
              </div>
            ) : (
              <p className="text-[var(--text-secondary)] leading-relaxed">
                Not included in the 431-latent Stage 2 Gemini Neon auto-interpretation batch. Statistical evidence above remains authoritative.
              </p>
            )}
          </div>

          <div className="atlas-card-subtle p-4 space-y-1.5">
            <div className="font-semibold text-[var(--text-primary)]">4. Independent Verification & Limits</div>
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
              <strong className="text-[var(--text-primary)]">Observational only:</strong> causal steering (Gate F) has not been executed; automated descriptions are testable hypotheses, not proven mechanisms.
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
              Cached ±10 AA per-residue exemplar heatmaps were extracted for the 431 Stage 2 latents (16 positive-control landmarks, 190 unexplained local protease latents, and 225 cross-seed-universal background latents). Full 32,768 × 8,022 activation tensors stay on local GPU storage and are never fabricated.
            </p>
          </div>
        </div>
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
    </div>
  );
}
