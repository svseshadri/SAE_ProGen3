"use client";

import React, { useState } from "react";

const STAGES = [
  {
    id: "seq",
    title: "Protein Sequence",
    dim: "[L + 4] tokens",
    short: "Full [0..L+3]",
    detail: "Amino acid sequence wrapped with ProGen-3 special boundary tokens ([BOS, 1, 2, EOS]). Training on full sequences eliminates special-token patching fragility (drift ≤ 0.008 pp on Gate W).",
  },
  {
    id: "backbone",
    title: "ProGen-3 112M",
    dim: "Layers 0 → 5",
    short: "Frozen Backbone",
    detail: "Autoregressive protein language model kept 100% frozen. Layer 6 was selected after an 11-layer linear-probe scan showed S1-pocket specificity peaks at mid-layers L4–L6 while 1-AA catalytic probes saturate at 0.993 CW-AUPRC.",
  },
  {
    id: "h6",
    title: "Layer 6 Hidden State",
    dim: "h ∈ ℝ^(T × 384)",
    short: "384-D Superposed",
    detail: "Compact, dense residual stream representation where biological concepts (catalytic triads, folds, motifs) are packed in superposition across overlapping directions.",
  },
  {
    id: "enc",
    title: "Standardize & Encode",
    dim: "W_enc ∈ ℝ^(384×32768)",
    short: "85.3× Expansion",
    detail: "Standardizes h using the shared 90% benign / 10% S1A normalization tensor and projects into 32,768 candidate latent features with ReLU nonlinearity.",
  },
  {
    id: "topk",
    title: "TopK=32 Sparsity",
    dim: "z ∈ ℝ^(T × 32768)",
    short: "L0 ≈ 31.94 (0.1%)",
    detail: "Retains only the 32 strongest positive features per token (0.097% density). AuxK auxiliary loss (k_aux=512, α=1/32) prevents dead latents, yielding 100.00% held-out utilization.",
  },
  {
    id: "dec",
    title: "Linear Decoder",
    dim: "W_dec ∈ ℝ^(32768×384)",
    short: "Unit-Norm Columns",
    detail: "Reconstructs ĥ = SAE(h) for behavioral fidelity diagnostics. For future Milestone 4 causal steering, only the latent displacement Δh = W_dec(z_steered − z) is added to untouched h (never replacing h with ĥ).",
  },
];

export function SaeArchitectureDiagram() {
  const [activeId, setActiveId] = useState<string>("topk");
  const active = STAGES.find((s) => s.id === activeId) ?? STAGES[4];

  return (
    <div className="atlas-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold">Interactive Sparse Autoencoder Architecture</h3>
          <p className="text-xs text-[var(--text-secondary)]">
            Hover or click any stage to inspect tensor dimensions and methodological invariants (`m2a_s1a10_fullseq_auxk`).
          </p>
        </div>
        <span className="font-mono text-[11px] px-2.5 py-1 rounded-lg bg-[var(--surface-subtle)] border border-[var(--border)] text-[var(--text-secondary)]">
          384-D → 32,768-D (TopK=32, AuxK) → 384-D
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
        {STAGES.map((stage, idx) => {
          const isSelected = stage.id === activeId;
          return (
            <button
              key={stage.id}
              type="button"
              onMouseEnter={() => setActiveId(stage.id)}
              onClick={() => setActiveId(stage.id)}
              className={`relative text-left p-3 rounded-xl border transition-all duration-200 ${
                isSelected
                  ? "border-[var(--accent)] bg-[var(--accent-soft)] shadow-sm"
                  : "border-[var(--border)] bg-[var(--surface-subtle)] hover:border-[var(--border-strong)]"
              }`}
            >
              <div className="text-[10px] font-mono text-[var(--text-tertiary)] mb-1">0{idx + 1}</div>
              <div className="text-xs font-semibold text-[var(--text-primary)] leading-snug">{stage.title}</div>
              <div className="mt-1.5 font-mono text-[10.5px] text-[var(--accent)]">{stage.short}</div>
              <div className="mt-0.5 font-mono text-[10px] text-[var(--text-secondary)] truncate">{stage.dim}</div>
            </button>
          );
        })}
      </div>

      <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-[var(--text-primary)]">{active.title}</span>
            <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-[var(--surface)] border border-[var(--border)] text-[var(--accent)]">
              {active.dim}
            </span>
          </div>
          <p className="text-xs leading-relaxed text-[var(--text-secondary)]">{active.detail}</p>
        </div>
      </div>
    </div>
  );
}
