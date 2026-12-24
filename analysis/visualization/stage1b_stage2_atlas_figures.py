"""Generate 300-DPI PNG-only figures for Lean Stage 1B (Multi-Scale Ontology) & Stage 2 (Gemini Neon LLM)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _save_png(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def make_figure_3_stage1b_multiscale_ontology(
    ms_df: pd.DataFrame,
    repro_df: pd.DataFrame,
    audit_1b: dict[str, Any],
    fig_dir: Path,
) -> Path:
    """Figure 3: Stage 1B Multi-Scale BG + S1A Ontology Recovery, 3-Seed Reproducibility & M3B Held-Out Validation."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    fig.subplots_adjust(hspace=0.38, wspace=0.26, top=0.90)

    # Panel A: Unique Concepts Recovered by Spatial Scale (3-Seed ID vs Trial 140 vs Random 32K)
    ax = axes[0, 0]
    scales = ["residue", "motif", "domain", "protein_function"]
    scale_labels = ["Residue\n(1-AA / Ligand / SS)", "Motif\n(PROSITE / Sub-motif)", "Domain\n(Named FT / InterPro)", "Global\n(Family / EC)"]
    sums = audit_1b["model_summaries"]
    m_s137 = [sums["m2a_s1a10_seed137"]["recovered_by_scale_disc"][s] for s in scales]
    m_3mean = [
        np.mean([sums[f"m2a_s1a10_seed{sd}"]["recovered_by_scale_disc"][s] for sd in (42, 137, 256)])
        for s in scales
    ]
    m_3sd = [
        np.std([sums[f"m2a_s1a10_seed{sd}"]["recovered_by_scale_disc"][s] for sd in (42, 137, 256)], ddof=1)
        for s in scales
    ]
    m_t140 = [sums["trial_140_ood_benign"]["recovered_by_scale_disc"][s] for s in scales]
    m_rnd = [sums["random_32k_s1a10_norm_seed1001"]["recovered_by_scale_disc"][s] for s in scales]
    tested = [sums["m2a_s1a10_seed137"]["tested_by_scale"][s] for s in scales]

    x = np.arange(len(scales))
    w = 0.25
    b1 = ax.bar(x - w, m_3mean, w, yerr=m_3sd, capsize=3, color="#0B3D91", label="m2a_s1a10 (3-Seed Mean ± SD)")
    b2 = ax.bar(x, m_t140, w, color="#D97706", label="Frozen Trial 140 (OOD)")
    b3 = ax.bar(x + w, m_rnd, w, color="#94A3B8", label="Random 32K (10% Norm)")
    for i in range(len(scales)):
        ax.text(x[i] - w, m_3mean[i] + m_3sd[i] + 0.8, f"{m_3mean[i]:.1f}/{tested[i]}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0B3D91")
        ax.text(x[i] + w, m_rnd[i] + 0.8, f"{m_rnd[i]}", ha="center", va="bottom", fontsize=7.0, color="#475569")
    ax.set_xticks(x)
    ax.set_xticklabels(scale_labels)
    ax.set_ylabel("Unique Non-Clade Concepts Recovered\n(CW-F1 ≥ 0.30, BH q < 0.01)")
    ax.set_ylim(0, max(max(m_3mean), max(m_t140), max(m_rnd)) * 1.25 + 4)
    ax.set_title(
        f"A. Multi-Scale BG + S1A Concept Discovery Across Dictionaries\n"
        f"Seed 137: {sums['m2a_s1a10_seed137']['unique_nonclade_recovered_disc']} vs Random 32K: {sums['random_32k_s1a10_norm_seed1001']['unique_nonclade_recovered_disc']} | Shuffled Null FDR = {sums['m2a_s1a10_seed137']['shuffled_null_fdr']:.4f}",
        fontsize=8.6, loc="left",
    )
    ax.legend(frameon=True, facecolor="white", loc="upper right")
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Discovery vs Out-of-Sample Milestone 3B Held-Out CW-F1 Retention (Seed 137 vs Random 32K)
    ax = axes[0, 1]
    s137_ev = ms_df[(ms_df["model"] == "m2a_s1a10_seed137") & (~ms_df["is_clade_confounder"]) & ms_df["heldout_m3b_evaluable"] & ms_df["recovered_disc_f1_ge_030_q_lt_001"]].copy()
    rnd_ev = ms_df[(ms_df["model"] == "random_32k_s1a10_norm_seed1001") & (~ms_df["is_clade_confounder"]) & ms_df["heldout_m3b_evaluable"] & ms_df["recovered_disc_f1_ge_030_q_lt_001"]].copy()

    scale_colors = {"residue": "#0B3D91", "motif": "#059669", "domain": "#7C3AED", "protein_function": "#D97706"}
    for sc, col in scale_colors.items():
        sub = s137_ev[s137_ev["scale"] == sc]
        if len(sub):
            ax.scatter(sub["disc_cw_f1_best_q"], sub["heldout_cw_f1_frozen_q"], s=48, color=col, alpha=0.88, edgecolors="#0F172A", lw=0.4, label=f"Seed 137 — {sc} (n={len(sub)})")
    if len(rnd_ev):
        ax.scatter(rnd_ev["disc_cw_f1_best_q"], rnd_ev["heldout_cw_f1_frozen_q"], s=28, marker="x", color="#64748B", alpha=0.75, label=f"Random 32K (n={len(rnd_ev)})")
    ax.plot([0.25, 1.0], [0.25, 1.0], ls="--", color="#94A3B8", lw=1.0, label="Perfect Retention (y = x)")
    ax.axhline(0.30, ls=":", color="#DC2626", lw=0.9)
    ax.set_xlim(0.28, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Discovery CW-F1 (8,022 Seqs, Frozen Quantile)")
    ax.set_ylabel("Held-Out M3B CW-F1 (660 Seqs, 0% 70%-ID Overlap)")
    ax.set_title(
        f"B. Out-of-Sample Milestone 3B Held-Out Validation (Zero Re-Selection)\n"
        f"Seed 137 Confirmed: {sums['m2a_s1a10_seed137']['heldout_confirmed_count']}/{sums['m2a_s1a10_seed137']['heldout_evaluable_discovered']} (Mean Held-Out F1={sums['m2a_s1a10_seed137']['heldout_mean_cw_f1']:.3f}) vs Random: {sums['random_32k_s1a10_norm_seed1001']['heldout_confirmed_count']}/{sums['random_32k_s1a10_norm_seed1001']['heldout_evaluable_discovered']}",
        fontsize=8.6, loc="left",
    )
    ax.legend(frameon=True, facecolor="white", loc="lower right", fontsize=7.0)
    ax.grid(alpha=0.25, ls=":")

    # Panel C: Top Non-Protease Background Named Domains, Ligands, Secondary Structure & Motifs Recovered
    ax = axes[1, 0]
    s137_all = ms_df[(ms_df["model"] == "m2a_s1a10_seed137") & (~ms_df["is_clade_confounder"])].copy()
    rnd_map = ms_df[ms_df["model"] == "random_32k_s1a10_norm_seed1001"].set_index("concept")["disc_cw_f1_best_q"].to_dict()
    protease_ids = {
        "ipr_IPR001254", "ipr_IPR001314", "ipr_IPR009003", "ipr_IPR043504", "ipr_IPR018114",
        "ipr_IPR000209", "ipr_IPR015500", "ipr_IPR023828", "ipr_IPR022398", "ipr_IPR036852",
        "ipr_IPR008271", "prosite_PS50240", "prosite_PS00136", "prosite_PS00137", "prosite_PS00138",
        "dom_ft_peptidase_s1", "dom_ft_peptidase_s8_s53", "dom_ft_peptidase_s8_pro_domain",
        "dom_ft_peptidase_s53", "dom_ft_inhibitor_i9", "dom_ft_subtilisin_like_protease_fibronecti",
    }
    bg_cats = ["named_domain_ft", "ligand_binding", "uniprot_ptm", "uniprot_secondary_structure", "uniprot_motif", "uniprot_structure", "interpro_domain", "prosite_motif"]
    bg_sub = s137_all[
        s137_all["category"].isin(bg_cats)
        & (~s137_all["concept"].isin(protease_ids))
        & (~s137_all["concept"].str.contains("peptidase|subtilisin|s1a_|s8_", case=False))
        & s137_all["recovered_disc_f1_ge_030_q_lt_001"]
    ].copy()
    # Prioritize human-readable named domains / ligands / motifs first, then InterPro/PROSITE
    bg_sub["is_named"] = bg_sub["category"].isin(["named_domain_ft", "ligand_binding", "uniprot_secondary_structure", "uniprot_motif", "uniprot_structure", "uniprot_ptm"])
    bg_sub = bg_sub.sort_values(["is_named", "disc_cw_f1_best_q"], ascending=[False, False]).head(14)
    if len(bg_sub):
        y = np.arange(len(bg_sub))
        s_vals = bg_sub["disc_cw_f1_best_q"].to_numpy()
        r_vals = np.array([rnd_map.get(c, 0.0) for c in bg_sub["concept"]])
        lbls = [
            c.replace("dom_ft_", "Domain: ").replace("ipr_", "InterPro: ").replace("prosite_", "PROSITE: ")
             .replace("ligand_", "Ligand: ").replace("ft_", "UniProt: ").replace("_", " ")[:28]
            for c in bg_sub["concept"]
        ]
        ax.barh(y - 0.18, s_vals, 0.34, color="#0B3D91", label="m2a_s1a10_seed137 (ID)")
        ax.barh(y + 0.18, r_vals, 0.34, color="#94A3B8", label="Random 32K (10% Norm)")
        ax.set_yticks(y)
        ax.set_yticklabels(lbls, fontsize=7.2)
        ax.invert_yaxis()
        ax.axvline(0.30, ls="--", color="#DC2626", lw=0.8)
    ax.set_xlabel("Best Non-Trivial Latent CW-F1 (Discovery)")
    ax.set_title("C. Top Non-Protease Background Domains, Ligands & Motifs Recovered", fontsize=8.6, loc="left")
    ax.legend(frameon=True, facecolor="white", loc="lower right", fontsize=7.2)
    ax.grid(axis="x", alpha=0.25, ls=":")

    # Panel D: Activation-Quantile Calibration Gain (Best Quantile vs z > 0) & 3-Seed Functional Reproducibility
    ax = axes[1, 1]
    repro_rec = repro_df[repro_df["n_seeds_recovered_any_latent"] >= 1]
    counts_3s = [
        int((repro_rec["n_seeds_recovered_any_latent"] == 3).sum()),
        int(repro_rec["partner_3seed_functional_match"].sum()),
        int((repro_rec["n_seeds_recovered_any_latent"] == 2).sum()),
        int((repro_rec["n_seeds_recovered_any_latent"] == 1).sum()),
    ]
    labels_3s = ["Recovered in\nAll 3 Seeds\n(Any Latent)", "Exact Geometric\nPartner Match\nAcross 3 Seeds", "Recovered in\n2/3 Seeds", "Seed-Specific\n(1/3 Seeds)"]
    cols_3s = ["#059669", "#0B3D91", "#D97706", "#94A3B8"]
    bars = ax.bar(np.arange(4), counts_3s, color=cols_3s, width=0.58)
    for b, v in zip(bars, counts_3s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, str(v), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(labels_3s, fontsize=7.6)
    ax.set_ylabel("Number of Non-Clade Concepts")
    ax.set_ylim(0, max(counts_3s) * 1.25 + 4)
    q_gain = sums["m2a_s1a10_seed137"]["quantile_gain_mean_f1"]
    cov = audit_1b["coverage_and_3seed_audit"]
    ax.set_title(
        f"D. 3-Seed Functional Reproducibility & Quantile Calibration\n"
        f"Quantile Gain vs z>0: +{q_gain:.3f} Mean F1 | BG-Dom Specific Explained: {cov['bg_dominant_explained_specific']} ({cov['bg_dominant_explained_pct']:.1f}%)",
        fontsize=8.6, loc="left",
    )
    ax.grid(axis="y", alpha=0.25, ls=":")

    fig.suptitle(
        "Pre-Milestone 4 Feature Atlas (Lean Stage 1B): Multi-Scale Protease + Background Ontology & 3-Seed Held-Out Validation\n"
        "Named Domain [FT], InterPro, PROSITE, Ligand Binding & Secondary Structure | 4-Quantile Calibration | 0% 70%-ID Overlap M3B Verification",
        fontsize=9.8, fontweight="bold", y=0.98,
    )
    return _save_png(fig, fig_dir / "03_stage1b_multiscale_bg_and_s1a_ontology.png")


def make_figure_4_stage2_llm_and_steering_menu(
    ann_df: pd.DataFrame,
    t1_df: pd.DataFrame,
    shuf_df: pd.DataFrame,
    manifest_s2: dict[str, Any],
    fig_dir: Path,
) -> Path:
    """Figure 4: Stage 2 Gemini Neon Blinded M3B Held-Out Verification vs Shuffled Null & Milestone 4 Tier-1 Menu."""
    fig, axes = plt.subplots(1, 2, figsize=(17.2, 6.8), gridspec_kw={"width_ratios": [1.0, 1.08]})
    fig.subplots_adjust(wspace=0.44, top=0.84, bottom=0.14)

    # Panel A: Blinded M3B Held-Out Simulation Verification (Matched vs Shuffled Negative Control)
    ax = axes[0]
    llm_ev = ann_df[ann_df["llm_val_n_windows"].fillna(0) >= 4].copy()
    groups = [
        ("Positive Controls\n(Blinded Landmarks)", llm_ev[llm_ev["queue_group"] == "positive_control_landmark"]["llm_val_pearson_r"].dropna().to_numpy(), "#059669"),
        ("Protease\nUnexplained Local", llm_ev[llm_ev["queue_group"] == "protease_unexplained"]["llm_val_pearson_r"].dropna().to_numpy(), "#0B3D91"),
        ("Background\nUnexplained (1AA/Mot/Dom)", llm_ev[llm_ev["queue_group"].fillna("").str.startswith("bg_unexplained")]["llm_val_pearson_r"].dropna().to_numpy(), "#7C3AED"),
        ("Shuffled-Description\nNegative Control", shuf_df["pearson_r"].dropna().to_numpy(), "#94A3B8"),
    ]
    valid_g = [(lbl, arr, col) for lbl, arr, col in groups if len(arr) > 0]
    pos_x = np.arange(len(valid_g))
    bp = ax.boxplot(
        [arr for _, arr, _ in valid_g],
        positions=pos_x, widths=0.48, patch_artist=True, showfliers=False,
        medianprops=dict(color="#0F172A", lw=1.6),
    )
    rng = np.random.default_rng(42)
    for idx, (patch, (lbl, arr, col)) in enumerate(zip(bp["boxes"], valid_g)):
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
        patch.set_edgecolor(col)
        jit = rng.uniform(-0.14, 0.14, size=len(arr))
        ax.scatter(np.full(len(arr), idx) + jit, arr, s=14, color=col, alpha=0.65, edgecolors="none")
        ax.text(idx, 1.03, f"n={len(arr)}\nμ={np.mean(arr):.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)

    ax.axhline(0.40, ls="--", color="#DC2626", lw=1.0, label="Held-Out Verification Floor (r ≥ 0.40)")
    ax.axhline(0.0, ls=":", color="#475569", lw=0.8)
    ax.set_xticks(pos_x)
    ax.set_xticklabels([g[0] for g in valid_g], fontsize=7.8)
    ax.set_ylim(-0.65, 1.18)
    ax.set_ylabel("Blinded Held-Out M3B Simulation Pearson r")
    sim_info = manifest_s2["heldout_m3b_simulation_verification"]
    mwu_p = sim_info["matched_vs_shuffled_mwu_pvalue"]
    spend_usd = manifest_s2["api_spend"]["estimated_total_usd"]
    ax.set_title(
        f"A. Gemini Neon ({manifest_s2['resolved_gemini_model']['model_id']}) Blinded M3B Held-Out Simulation\n"
        f"Matched μ={sim_info['all_evaluated']['mean_pearson_r']:.3f} vs Shuffled Null μ={sim_info['shuffled_description_negative_control']['mean_pearson_r']:.3f} (MWU p={mwu_p:.1e}) | Spend=${spend_usd:.2f}",
        fontsize=8.5, loc="left",
    )
    ax.legend(frameon=True, facecolor="white", loc="lower left")
    ax.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Milestone 4 Tier-1 Prime Causal Steering Menu (Top 18 Mechanistically Named Targets!)
    ax = axes[1]
    has_mech_name = (
        t1_df["llm_label"].notna()
        | t1_df["ms_top_scale"].isin(["residue", "motif"])
    )
    top_t1 = t1_df[has_mech_name].head(18).copy()
    if len(top_t1) < 12:
        top_t1 = t1_df.head(18).copy()
    if len(top_t1):
        y = np.arange(len(top_t1))
        lbls = []
        for _, r in top_t1.iterrows():
            lid = int(r["latent_id"])
            ll = str(r["llm_label"]) if pd.notna(r["llm_label"]) and str(r["llm_label"]).strip() else str(r["ms_top_concept"]).replace("s1a_", "S1A ").replace("s8_", "S8 ").replace("_", " ")
            off = f"{r['s1a_median_offset_ser195']:+.0f}" if np.isfinite(r["s1a_median_offset_ser195"]) and r["seq_fire_rate_s1a"] >= 0.15 else "S8"
            lbls.append(f"z[{lid}] ({off}) {ll[:27]}")
        cos_v = top_t1["min_cross_seed_cos"].to_numpy()
        stat_v = np.maximum(top_t1["ms_top_cw_f1"].fillna(0.0).to_numpy(), top_t1["llm_val_auroc"].fillna(0.0).to_numpy())
        ax.barh(y - 0.17, cos_v, 0.32, color="#0B3D91", label="Min 3-Seed Decoder Cosine")
        ax.barh(y + 0.17, stat_v, 0.32, color="#059669", label="Best Verified CW-F1 / LLM AUROC")
        ax.set_yticks(y)
        ax.set_yticklabels(lbls, fontsize=6.9)
        ax.invert_yaxis()
        ax.axvline(0.50, ls="--", color="#DC2626", lw=0.9, label="Tier-1 Universality Floor (0.50)")
    ax.set_xlim(0.0, 1.06)
    ax.set_xlabel("Score (Cross-Seed Cosine / Verified Metric)")
    ax.set_title(
        f"B. Top {len(top_t1)} Mechanistically Named Tier-1 Steering Targets (of {len(t1_df)})\n"
        f"Local (1-AA/Motif), Non-Trivial, BG Tok <0.001, 3-Seed Cos ≥0.50 & Verified",
        fontsize=8.4, loc="left",
    )
    ax.legend(frameon=True, facecolor="white", loc="lower right", fontsize=7.2)
    ax.grid(axis="x", alpha=0.25, ls=":")

    fig.suptitle(
        "Pre-Milestone 4 Feature Atlas (Stage 2): Contrastive Gemini Neon Held-Out Verification & Milestone 4 Steering Menu\n"
        "Strict Cohort Separation (Discovery Exemplars -> Zero-Overlap M3B Blinded Scoring) | Ready for Gate F Review",
        fontsize=9.6, fontweight="bold", y=0.98,
    )
    return _save_png(fig, fig_dir / "04_stage2_llm_heldout_verification_and_steering_menu.png")


def main() -> None:
    sdir = Path("results/summaries/protease_feature_atlas")
    ldir = Path("results/20261224/protease_feature_atlas")
    fdir = Path("figures/protease_feature_atlas")

    ms_df = pd.read_csv(sdir / "stage1b_multiscale_concept_discovery.csv")
    repro_df = pd.read_csv(sdir / "stage1b_3seed_functional_reproducibility.csv")
    audit_1b = json.loads((sdir / "stage1b_gate_audit.json").read_text())
    f3 = make_figure_3_stage1b_multiscale_ontology(ms_df, repro_df, audit_1b, fdir)

    ann_df = pd.read_csv(sdir / "seed137_protease_and_bg_atlas_annotated.csv")
    t1_df = pd.read_csv(sdir / "milestone4_tier1_steering_menu.csv")
    manifest_s2 = json.loads((sdir / "stage2_api_spend_manifest.json").read_text())
    shuf_path = ldir / "stage2_shuffled_null_checkpoint.jsonl"
    shuf_df = pd.DataFrame([json.loads(ln) for ln in shuf_path.read_text().splitlines() if ln.strip()]) if shuf_path.exists() else pd.DataFrame(columns=["pearson_r"])
    f4 = make_figure_4_stage2_llm_and_steering_menu(ann_df, t1_df, shuf_df, manifest_s2, fdir)
    print(json.dumps({"figures": [str(f3), str(f4)]}, indent=2))


if __name__ == "__main__":
    main()
