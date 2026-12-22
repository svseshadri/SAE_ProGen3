"""Publication-quality figures for Trial 140 observational biological feature discovery.

Reads directly from saved experiment artifacts and exports 300-DPI PNG plus vector PDF/SVG
(explicitly requested for Phase 7.1; PDF/SVG remain git-ignored under figures/ per .gitignore).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colorblind-accessible Okabe-Ito + Duke Blue palette
PALETTE = {
    "duke_blue": "#003087",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "gray": "#7A7A7A",
    "light_gray": "#D9D9D9",
    "dark": "#1F2933",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _save_multi(fig: plt.Figure, fig_dir: Path, viz_dir: Path | None, stem: str) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext, kwargs in [("png", {"dpi": 300}), ("pdf", {}), ("svg", {})]:
        p = fig_dir / f"{stem}.{ext}"
        fig.savefig(p, **kwargs)
        saved.append(p)
        if viz_dir is not None:
            viz_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, viz_dir / p.name)
    plt.close(fig)
    return saved


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.14,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=PALETTE["dark"],
    )


def make_figure_1_landscape(
    assoc_df: pd.DataFrame,
    latent_summary_df: pd.DataFrame,
    fig_dir: Path,
    viz_dir: Path | None,
) -> dict[str, Any]:
    """Figure 1: Dictionary-wide biological association landscape (4 panels)."""
    s1a = assoc_df[assoc_df["concept_id"] == "s1a_class_label"].copy()
    rev = assoc_df[assoc_df["concept_id"] == "s1a_reviewed_only"].set_index("latent_id")

    active = s1a[s1a["p_cr1"].notna()].copy()
    active["neg_log10_q"] = -np.log10(np.clip(active["q_cr1_within_concept"].to_numpy(), 1e-300, 1.0))
    active["neg_log10_q_capped"] = np.minimum(active["neg_log10_q"], 60.0)
    active["rev_auroc"] = active["latent_id"].map(rev["auroc"])

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))
    fig.subplots_adjust(wspace=0.42, hspace=0.34)

    # Panel A: Volcano (AUROC vs capped -log10(q_CR1))
    ax = axes[0, 0]
    _panel_label(ax, "A")
    cat_colors = {
        "broad_family_associated": PALETTE["duke_blue"],
        "high_specificity": PALETTE["teal"],
        "low_prevalence_specialized": PALETTE["orange"],
        "negative_association": PALETTE["purple"],
        "requires_additional_evidence": PALETTE["sky"],
        "null_or_unassociated": PALETTE["light_gray"],
    }
    cat_labels = {
        "broad_family_associated": "Broad S1A family",
        "high_specificity": "High-specificity S1A",
        "low_prevalence_specialized": "Low-prev. specialized",
        "negative_association": "Negative S1A assoc.",
        "requires_additional_evidence": "Other sig. (needs evid.)",
        "null_or_unassociated": "Null / unassociated",
    }
    for cat in [
        "null_or_unassociated",
        "requires_additional_evidence",
        "negative_association",
        "low_prevalence_specialized",
        "high_specificity",
        "broad_family_associated",
    ]:
        sub = active[active["candidate_category"] == cat]
        if sub.empty:
            continue
        ax.scatter(
            sub["auroc"],
            sub["neg_log10_q_capped"],
            s=8 if cat == "null_or_unassociated" else 14,
            alpha=0.35 if cat == "null_or_unassociated" else 0.72,
            color=cat_colors[cat],
            edgecolors="none",
            label=f"{cat_labels[cat]} ({len(sub):,})",
            rasterized=True,
        )
    ax.axvline(0.5, color=PALETTE["gray"], ls=":", lw=0.9)
    ax.axvline(0.85, color=PALETTE["vermilion"], ls="--", lw=1.0, label="Provisional AUROC = 0.85")
    ax.axhline(-np.log10(0.01), color=PALETTE["dark"], ls="--", lw=0.9, label="Cluster-CR1 q = 0.01")
    # Annotate top 4 S1A latents cleanly in open space
    top4 = active.sort_values("auroc", ascending=False).head(4)
    for i, (_, r) in enumerate(top4.iterrows()):
        ax.annotate(
            f"L{int(r['latent_id'])} ({r['auroc']:.3f})",
            xy=(r["auroc"], r["neg_log10_q_capped"]),
            xytext=(0.56, 56.0 - i * 5.2),
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["duke_blue"],
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": PALETTE["duke_blue"], "alpha": 0.85, "lw": 0.5},
            arrowprops={"arrowstyle": "->", "lw": 0.65, "color": PALETTE["duke_blue"]},
        )
    ax.set_xlabel("Sequence-Max AUROC (S1A vs Verified Background)")
    ax.set_ylabel("Cluster-Robust $-\\log_{10}(q_{\\mathrm{BH}})$ (capped at 60)")
    ax.set_title("Dictionary-Wide S1A Association Volcano (32,768 Latents)")
    ax.set_xlim(0.0, 1.03)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.4, markerscale=1.3)

    # Panel B: AUPRC vs Positive Activation Prevalence colored by Activating Cluster Count
    ax = axes[0, 1]
    _panel_label(ax, "B")
    prev = float(active["prevalence"].iloc[0])
    pos_act = active[active["auroc"] >= 0.5].copy()
    sc = ax.scatter(
        pos_act["pos_act_freq"],
        pos_act["auprc"],
        c=np.log10(np.maximum(pos_act["n_pos_activating_clusters"].to_numpy(), 1)),
        cmap="viridis",
        s=10,
        alpha=0.65,
        edgecolors="none",
        rasterized=True,
    )
    ax.axhline(prev, color=PALETTE["gray"], ls="--", lw=1.0, label=f"Chance AUPRC (prev = {prev:.3f})")
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label("$\\log_{10}$(Activating S1A Clusters)")
    ax.set_xlabel("S1A Sequence Activation Prevalence")
    ax.set_ylabel("AUPRC (S1A vs Verified Background)")
    ax.set_title("AUPRC vs Activation Prevalence & Cluster Support")
    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(prev - 0.05, 1.03)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel C: Swiss-Prot Reviewed-Only Confounder Sensitivity Check
    ax = axes[1, 0]
    _panel_label(ax, "C")
    both_ok = active[active["rev_auroc"].notna()].copy()
    sig_s1a = both_ok["q_cr1_within_concept"] < 0.01
    ax.scatter(
        both_ok.loc[~sig_s1a, "auroc"],
        both_ok.loc[~sig_s1a, "rev_auroc"],
        s=7,
        alpha=0.25,
        color=PALETTE["light_gray"],
        edgecolors="none",
        label=f"Non-sig. ({int((~sig_s1a).sum()):,})",
        rasterized=True,
    )
    ax.scatter(
        both_ok.loc[sig_s1a, "auroc"],
        both_ok.loc[sig_s1a, "rev_auroc"],
        s=10,
        alpha=0.55,
        color=PALETTE["duke_blue"],
        edgecolors="none",
        label=f"CR1 q < 0.01 ({int(sig_s1a.sum()):,})",
        rasterized=True,
    )
    ax.plot([0, 1], [0, 1], color=PALETTE["vermilion"], ls="--", lw=1.0, label="Identity (y = x)")
    r_corr = float(np.corrcoef(both_ok["auroc"], both_ok["rev_auroc"])[0, 1])
    ax.text(
        0.04,
        0.92,
        f"Pearson r = {r_corr:.4f}\nReviewed S1A: 140 seqs (27 clu)\nReviewed BG: 4,569 seqs (2,746 clu)",
        transform=ax.transAxes,
        fontsize=8.2,
        va="top",
        bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": PALETTE["gray"], "alpha": 0.9},
    )
    ax.set_xlabel("Full-Cohort AUROC (3,059 S1A vs 4,569 BG)")
    ax.set_ylabel("Reviewed-Only AUROC (140 Swiss-Prot S1A vs 4,569 BG)")
    ax.set_title("Swiss-Prot vs TrEMBL Confounder Sensitivity")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel D: Dictionary Activity & Candidate Category Breakdown (S1A)
    ax = axes[1, 1]
    _panel_label(ax, "D")
    n_dead = int(latent_summary_df["is_dead"].sum())
    order_cats = [
        ("broad_family_associated", "Broad S1A family", PALETTE["duke_blue"]),
        ("high_specificity", "High-specificity S1A", PALETTE["teal"]),
        ("low_prevalence_specialized", "Low-prev. specialized", PALETTE["orange"]),
        ("negative_association", "Negative S1A assoc.", PALETTE["purple"]),
        ("requires_additional_evidence", "Other sig. (q < 0.01)", PALETTE["sky"]),
        ("null_or_unassociated", "Active, non-sig.", PALETTE["gray"]),
        ("dead_or_constant", "Dead / constant (0 fires)", PALETTE["light_gray"]),
    ]
    labels_d = [x[1] for x in order_cats]
    counts_d = [
        n_dead if x[0] == "dead_or_constant" else int((active["candidate_category"] == x[0]).sum())
        for x in order_cats
    ]
    colors_d = [x[2] for x in order_cats]
    y_pos = np.arange(len(labels_d))
    bars = ax.barh(y_pos, counts_d, color=colors_d, edgecolor=PALETTE["dark"], linewidth=0.4)
    ax.set_xscale("symlog", linthresh=10)
    for bar, cnt in zip(bars, counts_d):
        pct = 100.0 * cnt / 32768.0
        ax.text(
            max(cnt, 0.8) * 1.15,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.2,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_d)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Trial 140 Latents (symlog scale)")
    ax.set_title("Trial 140 Dictionary Partition (32,768 Latents)")
    ax.set_xlim(0, 120000)

    fig.suptitle(
        "Trial 140 Observational S1A Feature Discovery Landscape (Non-Reserved s1a70_val; N = 7,628 Seqs, 3,432 Clusters)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    paths = _save_multi(fig, fig_dir, viz_dir, "dictionary_biological_association_landscape")
    return {"figure": "dictionary_biological_association_landscape", "r_reviewed_vs_full": r_corr, "paths": [str(p) for p in paths]}


def make_figure_2_atlas(
    assoc_df: pd.DataFrame,
    profiles: list[dict[str, Any]],
    fig_dir: Path,
    viz_dir: Path | None,
) -> dict[str, Any]:
    """Figure 2: Multi-concept biological feature atlas heatmap across priority latents."""
    concept_order = [
        ("s1a_class_label", "S1A Family\n(verified)"),
        ("s1a_reviewed_only", "S1A Reviewed\n(control)"),
        ("ps00134_vs_verified_bg", "PS00134\nvs BG"),
        ("ps00135_vs_verified_bg", "PS00135\nvs BG"),
        ("within_s1a_ps00134", "Within-S1A\nPS00134*"),
        ("within_s1a_ps00135", "Within-S1A\nPS00135*"),
        ("within_s1a_ipr050127", "Within-S1A\nIPR050127*"),
        ("within_s1a_ipr050430", "Within-S1A\nIPR050430*"),
        ("within_s1a_ipr051487", "Within-S1A\nIPR051487*"),
        ("bg_ipr027417", "BG P-loop\nIPR027417*"),
        ("bg_ipr036291", "BG NAD(P)\nIPR036291*"),
        ("bg_ipr029063", "BG SAM-MT\nIPR029063*"),
        ("bg_ipr013785", "BG TIM-brl\nIPR013785*"),
    ]

    lat_ids = [int(p["latent_id"]) for p in profiles]
    lat_labels = [
        f"L{p['latent_id']} ({p['selection_reason'].replace('top_', '').replace('_', ' ')})"
        for p in profiles
    ]
    sub = assoc_df[assoc_df["latent_id"].isin(lat_ids)]
    piv_auc = sub.pivot(index="latent_id", columns="concept_id", values="auroc").reindex(
        index=lat_ids, columns=[c[0] for c in concept_order]
    )
    piv_q = sub.pivot(index="latent_id", columns="concept_id", values="q_cr1_within_concept").reindex(
        index=lat_ids, columns=[c[0] for c in concept_order]
    )

    fig = plt.figure(figsize=(13.6, max(6.2, 0.45 * len(lat_ids) + 1.8)))
    gs = fig.add_gridspec(1, 3, width_ratios=[4.6, 1.0, 1.0], wspace=0.14)
    ax_hm = fig.add_subplot(gs[0, 0])
    ax_prev = fig.add_subplot(gs[0, 1], sharey=ax_hm)
    ax_clu = fig.add_subplot(gs[0, 2], sharey=ax_hm)

    data = piv_auc.to_numpy(dtype=float)
    im = ax_hm.imshow(data, cmap="RdBu_r", vmin=0.0, vmax=1.0, aspect="auto")
    ax_hm.set_xticks(np.arange(len(concept_order)))
    ax_hm.set_xticklabels([c[1] for c in concept_order], rotation=35, ha="right", fontsize=8.3)
    ax_hm.set_yticks(np.arange(len(lat_ids)))
    ax_hm.set_yticklabels(lat_labels, fontsize=8.4)
    # Visual separator between verified cross-cohort, exploratory within-S1A, and exploratory BG
    ax_hm.axvline(3.5, color="black", lw=1.4)
    ax_hm.axvline(8.5, color="black", lw=1.4)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            qv = piv_q.iloc[i, j]
            if np.isnan(val):
                continue
            star = "*" if (pd.notna(qv) and qv < 0.01) else ""
            txt_color = "white" if (val >= 0.78 or val <= 0.22) else "black"
            ax_hm.text(j, i, f"{val:.2f}{star}", ha="center", va="center", fontsize=7.2, color=txt_color)

    cb = fig.colorbar(im, ax=ax_hm, location="top", pad=0.06, fraction=0.04, shrink=0.58)
    cb.set_label("Sequence-Max AUROC (* denotes cluster-CR1 q < 0.01)", labelpad=5, fontsize=8.8)
    ax_hm.set_title("A. Multi-Concept Association Atlas", loc="left", pad=8)
    fig.suptitle(
        "Trial 140 Biological Feature Atlas: Broad Family, Specialized, Motif, and Background Domain Latents",
        fontsize=11.0,
        fontweight="bold",
        y=1.03,
    )

    # Panel B: Sequence firing prevalence (overall)
    prevs = [p["seq_fire_freq"] for p in profiles]
    y_pos = np.arange(len(lat_ids))
    ax_prev.barh(y_pos, prevs, color=PALETTE["duke_blue"], alpha=0.85)
    ax_prev.set_xlabel("Seq. Fire Freq.")
    ax_prev.set_xlim(0, 1.08)
    ax_prev.set_title("B. Coverage", loc="left", pad=12)
    plt.setp(ax_prev.get_yticklabels(), visible=False)
    for y_i, v in enumerate(prevs):
        ax_prev.text(v + 0.02, y_i, f"{v:.2f}", va="center", fontsize=7.6)

    # Panel C: Activating cluster count
    clus = [p["n_activating_clusters"] for p in profiles]
    ax_clu.barh(y_pos, clus, color=PALETTE["teal"], alpha=0.85)
    ax_clu.set_xlabel("Activating Clusters")
    ax_clu.set_xlim(0, max(clus) * 1.25 if clus else 10)
    ax_clu.set_title("C. Cluster Support", loc="left", pad=12)
    plt.setp(ax_clu.get_yticklabels(), visible=False)
    for y_i, v in enumerate(clus):
        ax_clu.text(v + max(clus) * 0.02, y_i, f"{v:,}", va="center", fontsize=7.6)

    fig.text(
        0.01,
        -0.02,
        "Note: Columns left of first divider use verified reviewed background negatives; middle columns (*) are exploratory within-S1A presence vs unannotated; right columns (*) are exploratory within reviewed BG.",
        fontsize=7.8,
        color=PALETTE["gray"],
    )
    paths = _save_multi(fig, fig_dir, viz_dir, "biological_feature_atlas")
    return {"figure": "biological_feature_atlas", "n_latents": len(lat_ids), "paths": [str(p) for p in paths]}


def make_figure_3_profiles(
    profiles: list[dict[str, Any]],
    traces_df: pd.DataFrame,
    fig_dir: Path,
    viz_dir: Path | None,
) -> dict[str, Any]:
    """Figure 3: Representative latent activation profiles (broad vs specialized vs motif vs BG)."""
    # Pick 4 contrasting profiles: cysteine-rich broad S1A (25203), His-site broad S1A (31106),
    # within-S1A Ser-site (417), and BG Walker-A P-loop (5480), with fallback to selection_reason.
    preferred_ids = [25203, 31106, 417, 5480]
    by_id = {int(p["latent_id"]): p for p in profiles}
    chosen = [by_id[i] for i in preferred_ids if i in by_id]
    for p in profiles:
        if len(chosen) >= 4:
            break
        if p not in chosen:
            chosen.append(p)
    chosen = chosen[:4]

    fig, axes = plt.subplots(
        len(chosen), 2, figsize=(13.2, 2.9 * len(chosen)), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )
    fig.subplots_adjust(wspace=0.34, hspace=0.62)
    colors = [PALETTE["duke_blue"], PALETTE["teal"], PALETTE["vermilion"], PALETTE["purple"]]
    panel_letters = ["A", "B", "C", "D", "E", "F", "G", "H"]

    for row_i, p in enumerate(chosen):
        lid = int(p["latent_id"])
        col = colors[row_i % len(colors)]
        ax_tr = axes[row_i, 0]
        ax_dec = axes[row_i, 1]
        _panel_label(ax_tr, panel_letters[2 * row_i])
        _panel_label(ax_dec, panel_letters[2 * row_i + 1])

        sub_t = traces_df[(traces_df["latent_id"] == lid) & (traces_df["seq_rank"] == 1)].sort_values("residue_index_0based")
        if not sub_t.empty:
            pos = sub_t["residue_index_0based"].to_numpy()
            act = sub_t["activation"].to_numpy()
            ax_tr.fill_between(pos, 0.0, act, color=col, alpha=0.28)
            ax_tr.plot(pos, act, color=col, lw=1.1)
            top_rec = p["top_activating_sequences"][0]
            pk = top_rec["argmax_residue_index_0based"]
            pv = top_rec["max_activation"]
            ax_tr.scatter([pk], [pv], color=PALETTE["dark"], s=24, zorder=5)
            win_str = top_rec["sequence_window"]
            tx = max(5, pk - 95) if pk > max(pos) * 0.55 else min(pk + 18, max(pos) * 0.55)
            ax_tr.annotate(
                f"pos0={pk} ({top_rec['residue_at_argmax_hidden_state']})\n[{win_str}]",
                xy=(pk, pv),
                xytext=(tx, pv * 0.72),
                fontsize=7.6,
                family="monospace",
                bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": col, "alpha": 0.92},
                arrowprops={"arrowstyle": "->", "lw": 0.7, "color": PALETTE["dark"]},
            )
            pm = p["concept_associations"].get(p["primary_concept"], {})
            ax_tr.set_title(
                f"L{lid} ({p['primary_concept']}; AUROC={pm.get('auroc', np.nan):.3f}) — "
                f"Top: {top_rec['accession']} (cls={top_rec['class_label']}, med_frac={p['annotation_cooccurrence']['median_active_token_fraction_among_activating']:.3f})",
                fontsize=8.7,
                loc="left",
            )
        ax_tr.set_xlabel("0-Based Hidden-State Residue Position (No +1 Shift)")
        ax_tr.set_ylabel("Activation")

        # Right panel: 10-decile positional activation mass distribution across all activating tokens
        decs = [p["positional_decile_mass_fractions"].get(f"decile_{d}", 0.0) or 0.0 for d in range(10)]
        ax_dec.bar(np.arange(10), decs, color=col, alpha=0.82, edgecolor=PALETTE["dark"], linewidth=0.4)
        ax_dec.axhline(0.10, color=PALETTE["gray"], ls="--", lw=0.85, label="Uniform (0.10)")
        ax_dec.set_xticks(np.arange(10))
        ax_dec.set_xticklabels([f"{d*10}%" for d in range(10)], fontsize=7.5, rotation=30)
        ax_dec.set_xlabel("Normalized Position Decile")
        ax_dec.set_ylabel("Mass Share")
        ax_dec.set_title(
            f"Positional Mass (mean={p['mean_rel_position']:.2f}, clu={p['n_activating_clusters']:,})",
            fontsize=8.6,
            loc="left",
        )
        ax_dec.set_ylim(0, max(max(decs) * 1.25, 0.22))
        if row_i == 0:
            ax_dec.legend(loc="upper right", fontsize=7.5, frameon=False)

    fig.suptitle(
        "Representative Trial 140 Latent Activation Profiles (Exploratory; 0-Based Hidden-State Positions)",
        fontsize=11.3,
        fontweight="bold",
        y=0.995,
    )
    paths = _save_multi(fig, fig_dir, viz_dir, "representative_latent_activation_profiles")
    return {"figure": "representative_latent_activation_profiles", "latents": [int(p["latent_id"]) for p in chosen], "paths": [str(p) for p in paths]}


def make_figure_4_baselines(
    baselines_df: pd.DataFrame,
    fig_dir: Path,
    viz_dir: Path | None,
) -> dict[str, Any]:
    """Figure 4: Preliminary representation baseline comparison with paired cluster bootstrap CIs."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    rep_order = [
        ("trial_140_sae_max", "Trial 140 SAE (32,768; benign-only train)", PALETTE["duke_blue"]),
        ("random_32768_topk32_max", "Random TopK-32 (32,768; width-matched)", PALETTE["gray"]),
        ("historical_4k_sae_max", "Historical 4K SAE (4,096; S1A+BG train*)", PALETTE["vermilion"]),
        ("random_4096_relu_max", "Random ReLU (4,096; untrained)", PALETTE["gray"]),
        ("native_progen3_384_max", "Native ProGen-3 Layer 6 (384; max)", PALETTE["teal"]),
        ("native_progen3_384_mean", "Native ProGen-3 Layer 6 (384; mean)", PALETTE["sky"]),
        ("pca_384_train_only_max", "Train-Only PCA (384; max)", PALETTE["orange"]),
        ("pca_384_train_only_mean", "Train-Only PCA (384; mean)", PALETTE["orange"]),
        ("pca_32_train_only_max", "Train-Only PCA (top 32; max)", PALETTE["purple"]),
        ("random_384_max", "Random Projection (384; max)", PALETTE["light_gray"]),
    ]

    for ax_i, (cohort, title) in enumerate(
        [
            ("s1a_vs_verified_bg", "A. Full Eligible Cohort (3,059 S1A vs 4,569 BG; 3,432 Clusters)"),
            ("s1a_reviewed_only", "B. Reviewed-Only Sensitivity (140 Swiss-Prot S1A vs 4,569 BG)"),
        ]
    ):
        ax = axes[ax_i]
        sub = baselines_df[baselines_df["cohort"] == cohort].set_index("representation")
        y_pos = np.arange(len(rep_order))
        t140_auc = float(sub.loc["trial_140_sae_max", "cv5_oof_auroc"])
        t140_prc = float(sub.loc["trial_140_sae_max", "cv5_oof_auprc"])
        ax.axvline(t140_auc, color=PALETTE["duke_blue"], ls="--", lw=0.9, alpha=0.65, label="Trial 140 OOF AUROC")

        for idx, (rkey, rlab, col) in enumerate(rep_order):
            if rkey not in sub.index:
                continue
            r = sub.loc[rkey]
            # Plot AUROC (filled circle) and AUPRC (open diamond) slightly offset vertically
            auc = float(r["cv5_oof_auroc"])
            auc_lo = max(0.0, auc - float(r["cv5_oof_auroc_ci_low"]))
            auc_hi = max(0.0, float(r["cv5_oof_auroc_ci_high"]) - auc)
            prc = float(r["cv5_oof_auprc"])
            prc_lo = max(0.0, prc - float(r["cv5_oof_auprc_ci_low"]))
            prc_hi = max(0.0, float(r["cv5_oof_auprc_ci_high"]) - prc)
            ax.errorbar(
                auc,
                idx - 0.14,
                xerr=[[auc_lo], [auc_hi]],
                fmt="o",
                color=col,
                ecolor=col,
                markersize=6,
                capsize=2.5,
                lw=1.3,
                label="5-Fold Cluster-CV AUROC (95% CI)" if idx == 0 else None,
            )
            ax.errorbar(
                prc,
                idx + 0.14,
                xerr=[[prc_lo], [prc_hi]],
                fmt="D",
                mfc="white",
                mec=col,
                ecolor=col,
                markersize=5.2,
                capsize=2.5,
                lw=1.1,
                alpha=0.85,
                label="5-Fold Cluster-CV AUPRC (95% CI)" if idx == 0 else None,
            )
            txt_x = (max(auc, prc) + 0.004) if cohort == "s1a_vs_verified_bg" else min(max(auc, prc) + 0.015, 1.008)
            ax.text(
                txt_x,
                idx,
                f"{auc:.3f} / {prc:.3f}",
                va="center",
                ha="left",
                fontsize=7.6,
                color=PALETTE["dark"],
            )

        ax.set_yticks(y_pos)
        if ax_i == 0:
            ax.set_yticklabels([x[1] for x in rep_order], fontsize=8.4)
            ax.invert_yaxis()
        ax.set_xlabel("Single-Best-Direction 5-Fold Cluster-CV Score (AUROC ● / AUPRC ◇)")
        ax.set_title(title, fontsize=9.6, loc="left")
        ax.set_xlim(0.88 if cohort == "s1a_vs_verified_bg" else 0.15, 1.032 if cohort == "s1a_vs_verified_bg" else 1.13)
        ax.grid(axis="x", alpha=0.25, ls=":")
        if ax_i == 0:
            ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Preliminary Single-Direction Representation Baselines (Cluster-Bootstrap 95% CIs; Training-Fold Calibrated)",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.01,
        -0.02,
        "*Asymmetric training scope: Historical 4K SAE was trained on s1a70_train (which included S1A proteases), whereas Trial 140 was trained strictly on benign non-S1A proteins. Width-matched Random TopK-32 controls for 32,768-direction selection capacity.",
        fontsize=7.8,
        color=PALETTE["gray"],
    )
    paths = _save_multi(fig, fig_dir, viz_dir, "representation_baseline_comparison")
    return {"figure": "representation_baseline_comparison", "paths": [str(p) for p in paths]}


def generate_all_figures(
    exp_dir: Path = Path("results/20261222/trial_140_feature_discovery"),
    fig_dir: Path = Path("figures/biological_feature_discovery"),
) -> dict[str, Any]:
    _configure_style()
    viz_dir = exp_dir / "activation_visualizations"
    assoc_df = pd.read_csv(exp_dir / "feature_associations.csv.gz")
    latent_summary_df = pd.read_csv(exp_dir / "latent_activation_summary.csv")
    baselines_df = pd.read_csv(exp_dir / "preliminary_baseline_comparison.csv")
    profiles = json.loads((exp_dir / "candidate_feature_profiles/candidate_profiles.json").read_text())
    traces_df = pd.read_csv(exp_dir / "candidate_feature_profiles/representative_residue_traces.csv")

    r1 = make_figure_1_landscape(assoc_df, latent_summary_df, fig_dir, viz_dir)
    r2 = make_figure_2_atlas(assoc_df, profiles, fig_dir, viz_dir)
    r3 = make_figure_3_profiles(profiles, traces_df, fig_dir, viz_dir)
    r4 = make_figure_4_baselines(baselines_df, fig_dir, viz_dir)

    # Write manuscript-ready figure captions README.md in figures/biological_feature_discovery/
    captions = [
        "# Trial 140 Observational Biological Feature Discovery Figures",
        "",
        "Generated directly from canonical artifacts in `results/20261222/trial_140_feature_discovery/` and `results/summaries/trial_140_feature_discovery/` using `python -m analysis.visualization.trial_140_feature_discovery_figures`.",
        "",
        "## Figure 1 — `dictionary_biological_association_landscape.png`",
        "**Dictionary-wide observational association landscape of frozen Trial 140 SAE (32,768 latents, TopK=32, 268.4M benign tokens; SHA-256 `abe2278b...`) on non-reserved `s1a70_val` (N = 7,628 sequences, 3,432 70%-identity MMseqs2 clusters; 368 reserved confirmation clusters excluded).** "
        "(**A**) Volcano plot of sequence-maximum AUROC versus cluster-robust Liang-Zeger CR1 $-\\log_{10}(q_{\\mathrm{BH}})$ (capped at 60) across all active latents, colored by descriptive candidate category; dashed references indicate provisional prioritization ($\\mathrm{AUROC} = 0.85$) and cluster-aware FDR ($q = 0.01$). "
        "(**B**) AUPRC versus S1A sequence activation prevalence colored by $\\log_{10}$ activating S1A cluster count, relative to class-prevalence chance baseline. "
        "(**C**) Confounder sensitivity comparing full-cohort S1A AUROC (3,059 S1A, 95.4% TrEMBL, vs 4,569 reviewed Swiss-Prot background) against reviewed-only AUROC (140 Swiss-Prot S1A across 27 clusters vs 4,569 reviewed background; Pearson $r = " + f"{r1['r_reviewed_vs_full']:.4f}" + "$). "
        "(**D**) Partition of all 32,768 Trial 140 latents into dead/constant and descriptive association categories (symlog scale). All associations are observational and do not establish causal relevance or biochemical function.",
        "",
        "## Figure 2 — `biological_feature_atlas.png`",
        "**Multi-concept biological feature atlas across leading Trial 140 candidates.** "
        "(**A**) Sequence-maximum AUROC heatmap across verified cross-cohort S1A/PROSITE concepts (left of first divider), exploratory within-S1A motif and InterPro subfamily comparisons where unannotated entries represent annotation absence rather than verified biological absence (middle), and exploratory within-background InterPro domain comparisons across 100% reviewed non-S1A proteins (right); asterisks denote cluster-robust CR1 $q_{\\mathrm{BH}} < 0.01$ within concept. "
        "(**B**) Overall sequence firing frequency across the 7,628 eligible sequences. "
        "(**C**) Total number of activating 70%-identity clusters per latent.",
        "",
        "## Figure 3 — `representative_latent_activation_profiles.png`",
        "**Residue-level activation traces and positional distributions for four contrasting Trial 140 latents.** "
        "Left panels display per-residue activation trajectories along each latent's top-activating sequence using 0-based hidden-state residue indices (ProGen-3 layer 6; no automatic +1 next-token shift applied), annotating the peak index and $\\pm 10$-residue sequence window. "
        "Right panels show normalized 10-decile activation mass shares across all firing tokens in the eligible cohort relative to a 0.10 uniform reference. Profiles illustrate broad distributed family activity versus localized sparse positional patterns without implying exact catalytic-residue localization.",
        "",
        "## Figure 4 — `representation_baseline_comparison.png`",
        "**Preliminary single-best-direction representation baseline comparison with paired 70%-identity cluster-level bootstrap 95% confidence intervals (B = 1,000 resamples).** "
        "Five-fold cluster-stratified out-of-fold AUROC (filled circles) and AUPRC (open diamonds) on (**A**) the full eligible S1A vs verified background cohort and (**B**) the reviewed-only Swiss-Prot sensitivity cohort, using training-fold z-score calibration per fold. "
        "Width-matched untrained Random TopK-32 (32,768 directions) controls for multiple-direction selection capacity; Historical 4K SAE (4,096 directions) was trained on `s1a70_train` (including S1A proteases), whereas Trial 140 was trained strictly on benign non-S1A proteins.",
        "",
    ]
    (fig_dir / "README.md").write_text("\n".join(captions))
    return {"figures": [r1, r2, r3, r4], "captions_path": str(fig_dir / "README.md")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-dir", type=Path, default=Path("results/20261222/trial_140_feature_discovery"))
    p.add_argument("--fig-dir", type=Path, default=Path("figures/biological_feature_discovery"))
    args = p.parse_args()
    out = generate_all_figures(args.exp_dir, args.fig_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
