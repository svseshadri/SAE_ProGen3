"""Publication-quality 300-DPI PNG figures for the Pre-Milestone 4 Package.

Reads exclusively from canonical CSVs under results/summaries/pre_milestone4/
and exports PNG-only figures (>=300 DPI) under figures/pre_milestone4/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUMMARY_DIR = Path("results/summaries/pre_milestone4")
FIG_DIR = Path("figures/pre_milestone4")


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.22, linestyle="--", linewidth=0.6)


def make_figure_01_3d_and_circuit(summary_dir: Path = SUMMARY_DIR, fig_dir: Path = FIG_DIR) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    df3d = pd.read_csv(summary_dir / "s1a_3d_structural_mapping.csv")
    df_t1 = pd.read_csv(summary_dir / "circuit_deep_dive_annotations.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: 3D distance map on PDB 1S0Q (P00760 Trypsin)
    ax = axes[0]
    _style_ax(ax)
    s1 = df3d[(df3d["protein"] == "P00760") & (df3d["mapped_to_pdb"] == True)].copy()
    bg_pts = s1[(~s1["in_curated_panel"]) & (~s1["in_tryp_chym_k8"])]
    pan_pts = s1[(s1["in_curated_panel"]) & (~s1["in_tryp_chym_k8"])]
    tc_pts = s1[s1["in_tryp_chym_k8"]]

    ax.axvspan(0, 10, color="#EEF2FF", alpha=0.55, zorder=0)
    ax.axhspan(0, 10, color="#ECFEFF", alpha=0.55, zorder=0)
    ax.axvline(10.0, color="#635BFF", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.axhline(10.0, color="#06B6D4", linestyle=":", linewidth=1.0, alpha=0.8)

    ax.scatter(
        bg_pts["min_heavy_dist_ser195_og_A"], bg_pts["min_heavy_dist_pos189_anchor_A"],
        s=38, color="#94A3B8", alpha=0.7, edgecolors="white", linewidth=0.5, label=f"Other S1A latents (n={len(bg_pts)})", zorder=2,
    )
    ax.scatter(
        pan_pts["min_heavy_dist_ser195_og_A"], pan_pts["min_heavy_dist_pos189_anchor_A"],
        s=68, color="#635BFF", edgecolors="white", linewidth=0.7, label=f"Curated anchors (n={len(pan_pts)})", zorder=3,
    )
    ax.scatter(
        tc_pts["min_heavy_dist_ser195_og_A"], tc_pts["min_heavy_dist_pos189_anchor_A"],
        s=85, marker="D", color="#F59E0B", edgecolors="#1F2937", linewidth=0.7, label=f"Tryp/Chym k=8 circuit (n={len(tc_pts)})", zorder=4,
    )

    annot_map = {
        14459: ("Ser195", (6, 5)),
        4021: ("Asp189", (6, 4)),
        23839: ("His57", (6, 4)),
        23728: ("Asp102", (6, -11)),
        22583: ("Gly193", (6, 5)),
        6413: ("Val213", (-36, -15)),
        28803: ("SWG216 W", (10, 6)),
        13078: ("z[13078] K188\n(4.0 Å)", (-48, 8)),
        21821: ("z[21821] L184\n(8.8 Å)", (-45, 7)),
        6045: ("z[6045] G44\n(25.3 Å)", (-52, -16)),
        16928: ("z[16928] P36\n(21.4 Å)", (-50, -18)),
    }
    for _, r in s1.iterrows():
        lid = int(r["latent_id"])
        if lid in annot_map:
            txt, offset = annot_map[lid]
            ax.annotate(
                txt,
                (r["min_heavy_dist_ser195_og_A"], r["min_heavy_dist_pos189_anchor_A"]),
                xytext=offset, textcoords="offset points", fontsize=7.5, fontweight="bold" if lid in (13078, 6045, 16928, 4021, 14459) else "normal",
                color="#111827", arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.5),
            )

    ax.set_xlabel("Min heavy-atom distance to Ser195 Oγ (Å, PDB 1S0Q)", fontsize=9.5)
    ax.set_ylabel("Min heavy-atom distance to Asp189 Cγ (Å, PDB 1S0Q)", fontsize=9.5)
    ax.set_title("A. 3D Active-Site & S1-Pocket Shells (Trypsin 1S0Q)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-1.0, 26.0)
    ax.set_ylim(-1.0, 28.5)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)

    # Panel B: Sequence separation |Δseq| vs 3D fold proximity to Ser195 Oγ
    ax = axes[1]
    _style_ax(ax)
    s1["abs_seq_off"] = s1["seq_offset_from_ser195"].abs()
    bg_pts = s1[(~s1["in_curated_panel"]) & (~s1["in_tryp_chym_k8"])]
    pan_pts = s1[(s1["in_curated_panel"]) & (~s1["in_tryp_chym_k8"])]
    tc_pts = s1[s1["in_tryp_chym_k8"]]

    ax.axhline(10.0, color="#635BFF", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.scatter(bg_pts["abs_seq_off"], bg_pts["min_heavy_dist_ser195_og_A"], s=38, color="#94A3B8", alpha=0.7, edgecolors="white", lw=0.5)
    ax.scatter(pan_pts["abs_seq_off"], pan_pts["min_heavy_dist_ser195_og_A"], s=68, color="#635BFF", edgecolors="white", lw=0.7)
    ax.scatter(tc_pts["abs_seq_off"], tc_pts["min_heavy_dist_ser195_og_A"], s=85, marker="D", color="#F59E0B", edgecolors="#1F2937", lw=0.7)

    b_ann = {
        23839: ("His57 (-137)\n2.8 Å in 3D!", (-82, -14)),
        23728: ("Asp102 (-93)\n6.9 Å in 3D!", (-52, 12)),
        6761: ("Cys58 (-136)\n4.9 Å", (-82, 12)),
        6045: ("z[6045] (-156)\n15.9 Å (distal)", (-65, -16)),
        16928: ("z[16928] (-164)\n18.9 Å (distal)", (-68, 6)),
        29608: ("z[29608] (-59)\n13.0 Å", (-25, 9)),
        13078: ("z[13078] (-7)", (6, 5)),
    }
    for _, r in s1.iterrows():
        lid = int(r["latent_id"])
        if lid in b_ann:
            txt, offset = b_ann[lid]
            ax.annotate(
                txt, (r["abs_seq_off"], r["min_heavy_dist_ser195_og_A"]),
                xytext=offset, textcoords="offset points", fontsize=7.5,
                color="#111827", arrowprops=dict(arrowstyle="-", color="#6B7280", lw=0.5),
            )
    ax.set_xlabel("|Sequence Offset| from Ser195 (residues)", fontsize=9.5)
    ax.set_ylabel("3D Min Heavy-Atom Distance to Ser195 Oγ (Å)", fontsize=9.5)
    ax.set_title("B. Sequence Distance vs. 3D Fold Contact", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-6, 178)
    ax.set_ylim(-1.0, 26.0)

    # Panel C: Task 1 Gemini Neon Deep-Dive Held-Out M3B Simulation Verification
    ax = axes[2]
    _style_ax(ax)
    t1p = df_t1.copy()
    t1p["plot_r"] = t1p["llm_val_pearson_r"].fillna(0.0)
    t1p = t1p.sort_values("plot_r", ascending=True).reset_index(drop=True)
    y = np.arange(len(t1p))
    colors = [
        "#10B981" if bool(v) else ("#F59E0B" if pd.notna(r) and r >= 0.5 else "#94A3B8")
        for v, r in zip(t1p["llm_verified_heldout"], t1p["llm_val_pearson_r"])
    ]
    bars = ax.barh(y, t1p["plot_r"], color=colors, edgecolor="white", height=0.72)
    ax.axvline(0.40, color="#EF4444", linestyle="--", linewidth=1.0, label="Verification threshold (r ≥ 0.40)")
    labels = [
        f"z[{int(r['latent_id'])}] ({'TC' if r['in_tryp_chym_k8'] else ('BH' if r['in_basic_hyd_k8'] else 'LM')})"
        for _, r in t1p.iterrows()
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.8)
    for bi, (_, r) in enumerate(t1p.iterrows()):
        val = r["llm_val_pearson_r"]
        if pd.notna(val):
            ax.text(val + 0.015, bi, f"r={val:.2f} (AUC={r['llm_val_auroc']:.2f})", va="center", fontsize=6.9, color="#111827")
        else:
            ax.text(0.02, bi, "No silent negs (99.8% BG)", va="center", fontsize=6.9, color="#6B7280", style="italic")

    ax.set_xlim(0, 1.38)
    ax.set_xlabel("Blinded M3B Held-Out Simulation Pearson r", fontsize=9.5)
    ax.set_title("C. Task 1 Circuit Deep-Dive (10/16 Verified, $0.83)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Pre-Milestone 4 Structural Contact & Circuit Deep-Dive — m2a_s1a10_fullseq_auxk (Seed 137, Layer 6)",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    out_path = fig_dir / "01_s1a_3d_shell_and_circuit_mapping.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_figure_02_dms_and_logit_lens(summary_dir: Path = SUMMARY_DIR, fig_dir: Path = FIG_DIR) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    dms = pd.read_csv(summary_dir / "insilico_dms_sensitivity.csv")
    ll = pd.read_csv(summary_dir / "impulse_logit_lens_attribution.csv")

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.0), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: In-silico DMS Site x Latent sensitivity heatmap on P00760 (mean |Δz| over 19 substitutions)
    ax = axes[0]
    sp = dms[(dms["experiment_kind"] == "single_point_dms") & (dms["protein"] == "P00760")]
    site_order = [
        ("His57", "His57"),
        ("Asp102", "Asp102"),
        ("Asp189_Ser189", "Asp189"),
        ("Gly193", "Gly193"),
        ("Ser195", "Ser195"),
        ("Val213", "Val213"),
        ("Gly216", "Gly216"),
        ("Gly226", "Gly226"),
        ("SurfaceCtrl_N120_27.3A", "Surf N120\n(27.3 Å ctrl)"),
    ]
    lat_cols = [
        ("dz_z23839", "His57\nz[23839]"),
        ("dz_z23728", "Asp102\nz[23728]"),
        ("dz_z4021", "Asp189\nz[4021]"),
        ("dz_z22583", "Gly193\nz[22583]"),
        ("dz_z14459", "Ser195\nz[14459]"),
        ("dz_z6413", "Val213\nz[6413]"),
        ("dz_z28803", "SWG216\nz[28803]"),
    ]
    mat = np.zeros((len(site_order), len(lat_cols)), dtype=np.float64)
    for i, (sname, _) in enumerate(site_order):
        sub = sp[sp["site_name"] == sname]
        for j, (col, _) in enumerate(lat_cols):
            mat[i, j] = float(np.abs(sub[col]).mean())

    im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=0.0, vmax=3.6)
    ax.set_xticks(np.arange(len(lat_cols)))
    ax.set_xticklabels([x[1] for x in lat_cols], fontsize=7.8)
    ax.set_yticks(np.arange(len(site_order)))
    ax.set_yticklabels([x[1] for x in site_order], fontsize=8.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.0,
                    color="white" if v < 2.2 else "#111827", fontweight="bold" if v >= 0.8 else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Mean |Δz| (19 substitutions)", fontsize=8.5)
    ax.set_title("A. In-Silico DMS Sensitivity (P00760 Trypsin)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Monitored SAE Latent (Layer 6, Seed 137)", fontsize=9.2)
    ax.set_ylabel("Mutated Residue Site", fontsize=9.2)

    # Panel B: Hedstrom/Craik Specificity Swap on P00760
    ax = axes[1]
    _style_ax(ax)
    sw = dms[dms["experiment_kind"] == "hedstrom_craik_swap"].copy()
    swap_order = [
        ("WT_P00760_Trypsin", "WT\nTrypsin"),
        ("D189S_alone", "D189S\nalone"),
        ("D189S_plus_Loop2_217_223", "D189S +\nLoop 2"),
        ("D189S_plus_Loop1_185_195", "D189S +\nLoop 1"),
        ("D189S_plus_Loop1_and_Loop2_HedstromCraik", "D189S +\nL1 & L2"),
        ("WT_P00766_Chymotrypsin_ref", "WT\nChymo."),
    ]
    sw_idx = sw.set_index("site_name")
    x = np.arange(len(swap_order))
    k8_logits = [float(sw_idx.loc[k, "k8_tryp_chym_logit_mut"]) for k, _ in swap_order]
    z4021_wt = 4.996
    z4021_vals = [z4021_wt + float(sw_idx.loc[k, "dz_z4021"]) for k, _ in swap_order]

    l1 = ax.plot(x, k8_logits, marker="o", linewidth=2.3, markersize=7, color="#635BFF", label="k=8 Tryp/Chym circuit logit")
    l2 = ax.plot(x, z4021_vals, marker="s", linewidth=2.3, markersize=7, linestyle="--", color="#10B981", label="Asp189 z[4021] max act.")
    for xi, (kl, zv) in enumerate(zip(k8_logits, z4021_vals)):
        ax.text(xi, kl + 0.22, f"{kl:+.2f}", ha="center", fontsize=7.6, color="#4338CA", fontweight="bold")
        ax.text(xi, zv - 0.38 if xi > 0 else zv - 0.45, f"{zv:.2f}", ha="center", fontsize=7.6, color="#047857", fontweight="bold")

    ax.axhline(0.0, color="#6B7280", linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in swap_order], fontsize=8.0)
    ax.set_ylim(-0.7, 6.2)
    ax.set_ylabel("Activation / Decision Logit", fontsize=9.5)
    ax.set_title("B. Hedstrom/Craik D189S + S1-Loop Swap", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92)

    # Panel C: Causal-LM Impulse Logit-Lens (+2 sigma, Target Decoder vs Matched Orthogonal)
    ax = axes[2]
    _style_ax(ax)
    # Show exact WT next-token cumulative Δlogit sum across (t+1, t+2, t+3) for key motif pairs!
    cases = [
        ("P00766", 22583, "Gly193 z[22583]\n→ D-S-G (4CHA)"),
        ("P00766", 31870, "Asp194 z[31870]\n→ S-G-G (4CHA)"),
        ("P00760", 6413,  "Val213 z[6413]\n→ S-W-G (1S0Q)"),
        ("P00760", 29608, "VxGWG z[29608]\n→ S-G-W (1S0Q)"),
        ("P00760", 21821, "Leu184 z[21821]\n→ E-G-G (1S0Q)"),
        ("P00760", 13078, "K188 z[13078]\n→ D-S-C (1S0Q)"),
        ("P00760", 4021,  "Asp189 z[4021]\n→ S-C-Q (1S0Q)"),
        ("P00760", 14459, "Ser195 z[14459]\n→ G-G-P (1S0Q)"),
    ]
    sub2 = ll[ll["eps_sigma_mult"] == 2.0]
    tgt_vals, orth_vals, clabels = [], [], []
    for pname, lid, lbl in cases:
        rt = sub2[(sub2["protein"] == pname) & (sub2["latent_id"] == lid) & (sub2["condition"] == "target_decoder")].iloc[0]
        ro = sub2[(sub2["protein"] == pname) & (sub2["latent_id"] == lid) & (sub2["condition"] == "matched_orthogonal")].iloc[0]
        st_t = float(rt["t_plus_1_wt_dlogit"] + rt["t_plus_2_wt_dlogit"] + rt["t_plus_3_wt_dlogit"])
        st_o = float(ro["t_plus_1_wt_dlogit"] + ro["t_plus_2_wt_dlogit"] + ro["t_plus_3_wt_dlogit"])
        tgt_vals.append(st_t)
        orth_vals.append(st_o)
        clabels.append(lbl)

    yc = np.arange(len(cases))[::-1]
    h = 0.36
    ax.barh(yc + h / 2, tgt_vals, height=h, color="#635BFF", label="Target decoder (+2σ at t)")
    ax.barh(yc - h / 2, orth_vals, height=h, color="#CBD5E1", edgecolor="#475569", linewidth=0.6, label="Matched orthogonal (+2σ at t)")
    ax.axvline(0.0, color="#111827", linewidth=0.9)
    for y_i, tv, ov in zip(yc, tgt_vals, orth_vals):
        ax.text(tv + (0.04 if tv >= 0 else -0.04), y_i + h / 2, f"{tv:+.2f}", va="center",
                ha="left" if tv >= 0 else "right", fontsize=7.2, color="#4338CA", fontweight="bold")
        ax.text(ov + (0.04 if ov >= 0 else -0.04), y_i - h / 2, f"{ov:+.2f}", va="center",
                ha="left" if ov >= 0 else "right", fontsize=7.0, color="#475569")

    ax.set_yticks(yc)
    ax.set_yticklabels(clabels, fontsize=7.6)
    ax.set_xlabel("Cumulative WT Next-Motif Δlogit (t+1 + t+2 + t+3)", fontsize=9.2)
    ax.set_title("C. Causal-LM Impulse Logit-Lens (+2σ, Layer 6→11)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-2.6, 2.2)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Pre-Milestone 4 Mechanistic Sensitivity: In-Silico DMS, Specificity Swap & Causal Impulse Logit-Lens",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    out_path = fig_dir / "02_insilico_dms_and_impulse_logit_lens.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p1 = make_figure_01_3d_and_circuit()
    p2 = make_figure_02_dms_and_logit_lens()
    print(f"Generated 300-DPI PNG figures:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
