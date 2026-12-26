import Link from "next/link";
import { ArrowRight, CheckCircle2, Clock, ShieldAlert, Sparkles } from "lucide-react";
import { getOverviewSummary } from "@/lib/data-loader";
import { OverviewHeroViewer } from "@/components/overview-hero-viewer";
import { SaeArchitectureDiagram } from "@/components/sae-architecture-diagram";
import { GlossaryLink } from "@/components/glossary-link";
import { fmtConceptName, fmtFixed, fmtOffset, fmtVerificationBadge } from "@/lib/format";

type OverviewData = {
  primary_model: {
    family: string;
    backbone: string;
    layer_index: number;
    input_dim: number;
    dictionary_width: number;
    top_k: number;
    training_tokens: number;
    training_mixture: string;
    replication_seeds: number[];
    primary_atlas_seed: number;
  };
  kpis: Record<string, number | Record<string, number>>;
  gates: Array<{ gate: string; name: string; status: string; summary: string }>;
  hero_protein: {
    accession: string;
    entry_name: string | null;
    organism: string | null;
    role: string;
    split: string;
    seq_len: number;
    alphafold_pdb_url: string;
    activations: Array<{
      latent_id: number;
      label: string;
      peak_pos_1idx: number | null;
      peak_aa: string | null;
      peak_act: number | null;
      window: { residues: Array<{ pos: number; aa: string; act: number }> };
    }>;
  };
  curated_gallery: Array<{
    id: number;
    llm: string | null;
    concept: string | null;
    vstatus: string;
    m4: string | null;
    scope: string;
    f1: number | null;
    xcos: number | null;
    llm_r: number | null;
    off_ser: number | null;
    biochemical_mechanism: string | null;
    s1a: number | null;
    bg: number | null;
  }>;
  timeline: Array<{ date: string; title: string; status: string; detail: string; href?: string }>;
  discrepancies: Array<{ id: string; severity: string; summary: string }>;
};

export default function OverviewPage() {
  const data = getOverviewSummary<OverviewData>();
  const k = data.kpis;

  const badgeTone = (status: string) => {
    if (status === "PASS" || status === "COMPLETE") return "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25";
    if (status === "PARTIAL") return "bg-sky-500/10 text-sky-700 dark:text-sky-300 border-sky-500/25";
    if (status === "BLOCKED") return "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/25";
    return "bg-slate-500/10 text-[var(--text-secondary)] border-[var(--border)]";
  };

  return (
    <div className="space-y-10">
      {/* Hero */}
      <section className="grid lg:grid-cols-12 gap-8 items-center">
        <div className="lg:col-span-6 space-y-5">
          <div className="inline-flex flex-wrap items-center gap-2 px-3 py-1 rounded-full border border-[var(--border)] bg-[var(--surface)] text-xs font-mono text-[var(--text-secondary)]">
            <span className="h-2 w-2 rounded-full bg-[var(--accent)]" />
            <span>ProGen-3 112M · Layer 6 · 32,768 Features · TopK 32</span>
          </div>

          <h1 className="text-3xl sm:text-4xl lg:text-[42px] font-semibold tracking-tight leading-[1.12] text-[var(--text-primary)]">
            ProGen-3 Feature Atlas
          </h1>

          <p className="text-base leading-relaxed text-[var(--text-secondary)] max-w-xl">
            Exploring the biological concepts encoded within a generative protein language model through sparse autoencoders — uniting multi-scale statistical enrichment, 3-seed reproducibility, independent behavioral confirmation, and blinded prospective validation.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link
              href="/atlas"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[var(--accent)] text-white text-sm font-medium hover:opacity-92 transition-opacity shadow-sm"
            >
              <span>Explore 32,768 Features</span>
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              href="/validation"
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl border border-[var(--border-strong)] bg-[var(--surface)] text-sm font-medium text-[var(--text-primary)] hover:border-[var(--accent)] transition-colors"
            >
              <span>View Research Findings</span>
            </Link>
          </div>

          <div className="pt-2 text-xs text-[var(--text-secondary)] flex flex-wrap items-center gap-x-4 gap-y-1 font-mono">
            <span>Reference: {data.primary_model.family}</span>
            <span>Atlas Seed: {data.primary_model.primary_atlas_seed}</span>
            <span>Replicates: {data.primary_model.replication_seeds.join(", ")}</span>
          </div>
        </div>

        <div className="lg:col-span-6">
          {data.hero_protein && <OverviewHeroViewer protein={data.hero_protein} />}
        </div>
      </section>

      {/* Scientific Gate Status Bar */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
            Scientific Validation Gate Status (Reconciled Dec 26, 2026)
          </h2>
          <Link href="/validation#phase2b-synergy" className="text-xs text-[var(--accent)] hover:underline">
            Phase 2B L4+L6 &amp; Validation Details →
          </Link>
        </div>
        <div className="grid sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7 gap-3">
          {data.gates.map((g) => (
            <div key={g.gate} className="atlas-card p-3.5 flex flex-col justify-between gap-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-xs font-semibold text-[var(--text-primary)]">{g.gate}</span>
                <span className={`text-[10px] font-mono font-semibold px-2 py-0.5 rounded-full border ${badgeTone(g.status)}`}>
                  {g.status}
                </span>
              </div>
              <div className="text-xs font-medium text-[var(--text-primary)]">{g.name}</div>
              <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">{g.summary}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Reconciled Canonical Metrics Strip */}
      <section className="grid grid-cols-2 md:grid-cols-5 gap-3.5">
        <div className="atlas-card p-4">
          <div className="text-xs text-[var(--text-secondary)]">
            <GlossaryLink termId="feature-dictionary">Verified Dictionary Coverage</GlossaryLink>
          </div>
          <div className="mt-1.5 text-2xl font-semibold font-mono-tabular">
            {Number(k.verified_features).toLocaleString()} <span className="text-sm text-[var(--accent)]">({k.verified_coverage_pct as number}%)</span>
          </div>
          <div className="text-[11px] text-[var(--text-secondary)] mt-1">
            of {Number(k.dictionary_size).toLocaleString()} latents · LLM: {k.llm_stage2_verified_count as number}/{k.llm_stage2_evaluated_count as number} Stage 2 + {k.llm_task1_verified_r_auc_count as number}/{k.llm_task1_evaluated_count as number} Task 1 ({k.llm_task1_verified_strict_f1_count as number} F1≥0.6)
          </div>
        </div>

        <div className="atlas-card p-4">
          <div className="text-xs text-[var(--text-secondary)]">
            <GlossaryLink termId="matched-random-controls">Multi-Scale Concept Recovery</GlossaryLink>
          </div>
          <div className="mt-1.5 text-2xl font-semibold font-mono-tabular">
            {k.concepts_recovered_seed137 as number} / {k.concepts_nonclade_tested as number}
          </div>
          <div className="text-[11px] text-[var(--text-secondary)] mt-1">
            vs {k.concepts_recovered_random32k as number} Random 32K · 0.0000 null FDR
          </div>
        </div>

        <div className="atlas-card p-4">
          <div className="text-xs text-[var(--text-secondary)]">
            <GlossaryLink termId="cross-seed-correspondence">3-Seed Reproducibility</GlossaryLink>
          </div>
          <div className="mt-1.5 text-2xl font-semibold font-mono-tabular">
            {k.concepts_reproduced_3seeds as number} / {k.concepts_recovered_seed137 as number}
          </div>
          <div className="text-[11px] text-[var(--text-secondary)] mt-1">
            {k.concepts_exact_partner_3seeds as number} exact 3-seed partner matches · 100% util
          </div>
        </div>

        <div className="atlas-card p-4">
          <div className="text-xs text-[var(--text-secondary)]">
            <GlossaryLink termId="prospective-validation">Prospective 0%-Overlap Bio</GlossaryLink>
          </div>
          <div className="mt-1.5 text-2xl font-semibold font-mono-tabular">
            {fmtFixed(k.m3b_his57_cw_auprc_3seed_mean as number, 3)} / {fmtFixed(k.m3b_ser195_cw_auprc_3seed_mean as number, 3)}
          </div>
          <div className="text-[11px] text-[var(--text-secondary)] mt-1">
            His57 / Ser195 CW-AUPRC · Gate W ΔNLL {k.gate_w_cw_delta_nll_pct_3seed_mean as number}%
          </div>
        </div>

        <div className="atlas-card p-4 flex flex-col justify-between">
          <div>
            <div className="text-xs text-[var(--text-secondary)] flex items-center justify-between gap-1">
              <span>AF3 3D &amp; L4+L6 Circuit</span>
              <span className="font-mono text-[10px] text-emerald-600 dark:text-emerald-400 font-semibold">READY</span>
            </div>
            <div className="mt-1.5 text-2xl font-semibold font-mono-tabular text-[var(--text-primary)]">
              {Number(k.m5_combined_af3_folds ?? 220)}{" "}
              <span className="text-xs font-normal text-[var(--text-secondary)]">
                AF3 folds (84+84+52)
              </span>
            </div>
          </div>
          <div className="text-[11px] text-[var(--text-secondary)] mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5">
            <Link href="/features/22583#structural-validation" className="text-[var(--accent)] hover:underline font-mono">
              Gly193 →
            </Link>
            <Link href="/features/6413#structural-validation" className="text-[var(--accent)] hover:underline font-mono">
              Val213 →
            </Link>
            <Link href="/validation#phase2b-synergy" className="text-emerald-600 dark:text-emerald-400 hover:underline font-mono font-semibold">
              L4+L6 (p=6.4e-6) →
            </Link>
          </div>
        </div>
      </section>

      {/* Interactive SAE Architecture Diagram */}
      <SaeArchitectureDiagram />

      {/* 5-Point Scientific Explainer for Experimental Biologists */}
      <section className="atlas-card p-6 space-y-5">
        <div>
          <h2 className="text-base font-semibold">Scientific Narrative for Experimental Biologists</h2>
          <p className="text-xs text-[var(--text-secondary)] mt-0.5">
            A concise guide to what ProGen-3 encodes, why sparse decomposition is needed, and what remains unresolved.
          </p>
        </div>
        <div className="grid md:grid-cols-5 gap-4">
          {[
            {
              n: "01",
              t: "What PLMs Learn",
              body: "Trained to predict the next amino acid across millions of natural proteins, ProGen-3 implicitly internalizes catalytic geometry, disulfide bonds, binding pockets, and fold families without structural supervision.",
            },
            {
              n: "02",
              t: "Why Hidden States Are Opaque",
              body: "Layer 6 packs thousands of biological concepts into just 384 dimensions via superposition — so individual neurons are polysemantic (single neurons reach only 0.17–0.37 AUPRC on catalytic sites).",
            },
            {
              n: "03",
              t: "How SAEs Decompose Them",
              body: "Our TopK=32 AuxK SAE expands 384 dimensions to 32,768 sparse directions with at most 32 active per residue, isolating monosemantic detectors while preserving 100% dictionary utilization.",
            },
            {
              n: "04",
              t: "What We Discovered",
              body: "Single features isolate exact 1-AA catalytic His57 (0.989 M3B AUPRC), Asp102, Ser195 (0.816), Asp189, S1-pocket walls, convergent S8 triads, and 73 non-protease domains — beating matched random controls.",
            },
            {
              n: "05",
              t: "What Remains Unresolved",
              body: "Strict absolute benign NLL (<5% Gate Q) remains unmet (5.95% on Gate W), 72% of slots stay unannotated, and Gate F is PARTIAL: teacher-forced knockout passes (13/16 targets) and Gly193 shows bipolar AR control, while D189 specificity rewriting fails.",
            },
          ].map((card) => (
            <div key={card.n} className="atlas-card-subtle p-4 space-y-2">
              <div className="font-mono text-[11px] text-[var(--accent)] font-semibold">{card.n}</div>
              <h3 className="text-xs font-semibold text-[var(--text-primary)]">{card.t}</h3>
              <p className="text-xs leading-relaxed text-[var(--text-secondary)]">{card.body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Curated Discovery Gallery */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold">Curated Discovery Gallery (Seed 137)</h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Verified catalytic, S1-pocket, convergent S8 subtilisin, and non-protease background structural features.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <Link href="/atlas?preset=curated_16_causal" className="text-xs text-[var(--accent)] hover:underline inline-flex items-center gap-1">
              <span>Curated 16-Latent Causal Panel →</span>
            </Link>
            <Link href="/atlas?preset=gemini_verified" className="text-xs text-[var(--accent)] hover:underline inline-flex items-center gap-1">
              <Sparkles className="h-3.5 w-3.5" />
              Browse all {Number(k.llm_verified_count ?? 264)} Gemini Neon Verified features →
            </Link>
          </div>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {data.curated_gallery.map((f) => {
            const vb = fmtVerificationBadge(f.vstatus);
            return (
              <Link
                key={f.id}
                href={`/features/${f.id}`}
                className="atlas-card p-4 hover:border-[var(--accent)] transition-all duration-200 flex flex-col justify-between gap-3 group"
              >
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold text-[var(--accent)] group-hover:underline">
                      z[{f.id}]
                    </span>
                    <span className="text-[10.5px] font-mono px-2 py-0.5 rounded-full bg-[var(--surface-subtle)] border border-[var(--border)] text-[var(--text-secondary)]">
                      {vb.shortLabel}
                    </span>
                  </div>
                  <div className="text-sm font-semibold text-[var(--text-primary)] leading-snug">
                    {f.llm || fmtConceptName(f.concept)}
                  </div>
                  {f.biochemical_mechanism && (
                    <p className="text-xs text-[var(--text-secondary)] line-clamp-2 leading-relaxed">
                      {f.biochemical_mechanism}
                    </p>
                  )}
                </div>

                <div className="pt-2.5 border-t border-[var(--border)] grid grid-cols-3 gap-2 text-[11px] font-mono">
                  <div>
                    <div className="text-[var(--text-tertiary)] text-[10px]">CW-F1</div>
                    <div className="font-semibold">{fmtFixed(f.f1, 2)}</div>
                  </div>
                  <div>
                    <div className="text-[var(--text-tertiary)] text-[10px]">3-Seed Cos</div>
                    <div className="font-semibold">{fmtFixed(f.xcos, 2)}</div>
                  </div>
                  <div>
                    <div className="text-[var(--text-tertiary)] text-[10px]">
                      {f.llm_r != null ? "M3B Sim r" : "Offset"}
                    </div>
                    <div className="font-semibold">
                      {f.llm_r != null ? fmtFixed(f.llm_r, 2) : fmtOffset(f.off_ser)}
                    </div>
                  </div>
                </div>
              </Link>
            );
          })}
        </div>
      </section>

      {/* Research Timeline & Data Integrity Discrepancies */}
      <section className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 atlas-card p-5 space-y-4">
          <h2 className="text-sm font-semibold">Research Progression Timeline</h2>
          <ol className="space-y-3 border-l border-[var(--border)] pl-4 ml-1.5">
            {data.timeline.map((step, i) => (
              <li key={i} className="relative">
                <span
                  className={`absolute -left-[21px] top-1 h-2.5 w-2.5 rounded-full border-2 border-[var(--surface)] ${
                    step.status === "COMPLETE" ? "bg-[var(--success)]" : "bg-[var(--text-tertiary)]"
                  }`}
                />
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="font-mono text-[11px] text-[var(--text-tertiary)]">{step.date}</span>
                  <span className="font-semibold text-[var(--text-primary)]">{step.title}</span>
                  <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-[var(--surface-subtle)] text-[var(--text-secondary)]">
                    {step.status}
                  </span>
                </div>
                <p className="text-xs text-[var(--text-secondary)] mt-0.5 leading-relaxed">
                  {step.detail}
                  {step.href && (
                    <>
                      {" "}
                      <Link href={step.href} className="font-mono text-[11px] text-[var(--accent)] hover:underline">
                        Open 3D Comparator →
                      </Link>
                    </>
                  )}
                </p>
              </li>
            ))}
          </ol>
        </div>

        <div className="lg:col-span-5 atlas-card p-5 space-y-4">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-[var(--warning)]" />
            <h2 className="text-sm font-semibold">Reconciled Audit Notes & Caveats</h2>
          </div>
          <div className="space-y-3">
            {data.discrepancies.map((d) => (
              <div key={d.id} className="atlas-card-subtle p-3 text-xs leading-relaxed text-[var(--text-secondary)]">
                <div className="flex items-center gap-1.5 font-mono text-[10.5px] text-[var(--text-primary)] mb-1">
                  {d.severity === "info" ? (
                    <CheckCircle2 className="h-3 w-3 text-[var(--accent)]" />
                  ) : (
                    <Clock className="h-3 w-3 text-[var(--warning)]" />
                  )}
                  <span>{d.id}</span>
                </div>
                <p>{d.summary}</p>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
