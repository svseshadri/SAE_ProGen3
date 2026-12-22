# Statistical Analysis Report — Trial 140 Observational Biological Feature Discovery

## 1. Cohort & Dependence Structure
- **Checkpoint:** `results/20261211/sprint5/convergence/trial_0140/milestone_268435456.pt` (SHA-256 `abe2278b734cf04f8db056e38430e27605fcdb2fe89bd3ea5ed772479c8d2c15`)
- **Eligible non-reserved sequences:** 7,628 sequences across 3,432 70%-identity MMseqs2 clusters.
- **Reserved Gate W confirmation exclusion:** 726 sequences across 368 clusters strictly excluded (0 accession/sequence/cluster leakage).
- **S1A vs Background:** 3,059 S1A (686 clusters) vs 4,569 verified non-S1A background (2,746 clusters).
- **Confounder note:** Background sequences are 100% reviewed Swiss-Prot (`4,569/4,569`), whereas S1A positives are 4.6% reviewed (`140/3,059` across `27` clusters) and 95.4% unreviewed TrEMBL (`2,919/3,059`). Dedicated `s1a_reviewed_only` sensitivity analysis is reported alongside full-cohort tests.

## 2. Cluster-Aware Statistical Methodology
- **Primary inference:** Liang-Zeger CR1 finite-sample-corrected cluster-robust sandwich `t`-test (`df = G - 1` clusters) on sequence-level `max_act`, accounting for arbitrary within-cluster correlation and unequal cluster sizes (1 to 322 sequences/cluster) as well as mixed-label clusters.
- **Nonparametric confirmation:** Two-sided cluster-block permutation test (`B = 1,000` cluster permutations across all 32,768 latents, permuting intact clusters on cluster-averaged activations).
- **Multiple-testing correction:** Benjamini-Hochberg FDR applied separately within each concept's estimable hypothesis family (`q_cr1_within_concept`, preserving `NaN` for dead/constant latents) AND jointly across all concepts (`q_cr1_all_concepts`).
- **Zero naive sequence-independent p-values:** Naive sequence-level Fisher/Mann-Whitney p-values are intentionally NOT used for FDR claims.

## 3. Summary Across Biological Concepts (Primary `max_act` Summary)

| Concept | Tier | Pos (Clu) | Neg/Comp (Clu) | `q < 0.01` & `p_perm < 0.05` | `AUROC >= 0.85 & q < 0.01` | Best AUROC | Best Latent | Best AUPRC (Lift) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `bg_ipr013785` | exploratory_bg_interpro | 137 (58) | 4432 (2688) | 3,175 | 15 | 0.9765 | 28986 | 0.5977 (19.93×) |
| `bg_ipr027417` | exploratory_bg_interpro | 255 (158) | 4314 (2588) | 8,790 | 33 | 0.9734 | 5480 | 0.9127 (16.35×) |
| `bg_ipr029063` | exploratory_bg_interpro | 141 (81) | 4428 (2665) | 5,132 | 201 | 0.9889 | 18364 | 0.8951 (29.00×) |
| `bg_ipr036291` | exploratory_bg_interpro | 162 (93) | 4407 (2653) | 7,716 | 123 | 0.9738 | 13693 | 0.8186 (23.09×) |
| `both_prosite_motifs_vs_verified_bg` | secondary_verified_vs_bg | 2173 (396) | 4569 (2746) | 22,879 | 569 | 0.9999 | 31106 | 0.9997 (3.10×) |
| `ipr001314` | primary_verified | 3059 (686) | 4569 (2746) | 23,846 | 488 | 0.9894 | 25203 | 0.9741 (2.43×) |
| `ps00134_vs_verified_bg` | secondary_verified_vs_bg | 2660 (543) | 4569 (2746) | 23,566 | 541 | 0.9998 | 29877 | 0.9998 (2.72×) |
| `ps00135_vs_verified_bg` | secondary_verified_vs_bg | 2349 (450) | 4569 (2746) | 23,134 | 543 | 0.9993 | 2723 | 0.9936 (2.93×) |
| `s1a_class_label` | primary_verified | 3059 (686) | 4569 (2746) | 23,855 | 488 | 0.9894 | 25203 | 0.9741 (2.43×) |
| `s1a_reviewed_only` | primary_verified | 140 (27) | 4569 (2746) | 3,648 | 580 | 0.9968 | 16688 | 0.8080 (27.18×) |
| `within_s1a_both_motifs` | exploratory_within_s1a | 2173 (396) | 886 (338) | 976 | 2 | 0.8793 | 1581 | 0.9385 (1.32×) |
| `within_s1a_ipr050127` | exploratory_within_s1a | 923 (95) | 2136 (602) | 606 | 4 | 0.9104 | 5437 | 0.8520 (2.82×) |
| `within_s1a_ipr050430` | exploratory_within_s1a | 682 (292) | 2377 (413) | 556 | 0 | 0.7921 | 1015 | 0.5066 (2.27×) |
| `within_s1a_ipr051487` | exploratory_within_s1a | 125 (75) | 2934 (623) | 128 | 0 | 0.7863 | 3662 | 0.1183 (2.90×) |
| `within_s1a_ps00134` | exploratory_within_s1a | 2660 (543) | 399 (181) | 1,466 | 6 | 0.9264 | 10625 | 0.9818 (1.13×) |
| `within_s1a_ps00135` | exploratory_within_s1a | 2349 (450) | 710 (267) | 447 | 15 | 0.9025 | 417 | 0.9600 (1.25×) |

## 4. Multi-Summary Sensitivity (`s1a_class_label`)

| Activation Summary | Estimable Latents | `q < 0.01` (`CR1`) | `AUROC >= 0.85 & q < 0.01` | Best AUROC | Best Latent | Top-20 Overlap vs `max_act` |
|---|---:|---:|---:|---:|---:|---:|
| `max_act` | 30,319 | 24,616 | 488 | 0.9894 | 25203 | 20/20 |
| `top3_mean_act` | 30,319 | 25,146 | 531 | 0.9924 | 2744 | 14/20 |
| `mean_act_incl_zeros` | 30,319 | 24,770 | 538 | 0.9941 | 6634 | 8/20 |
| `binary_firing` | 30,319 | 24,288 | 393 | 0.9711 | 11017 | 6/20 |

## 5. Preliminary Representation Baselines (5-Fold Cluster-CV OOF + Paired Cluster Bootstrap)

| Cohort | Representation | Dims | Training Scope | 5-Fold CV AUROC (95% CI) | ΔAUROC vs Trial 140 (95% CI) | 5-Fold CV AUPRC (95% CI) |
|---|---|---:|---|---|---|---|
| `s1a_vs_verified_bg` | `trial_140_sae_max` | 32,768 | benign_train_only_no_s1a | 0.9890 [0.9833, 0.9933] | +0.0000 [+0.0000, +0.0000] | 0.9774 [0.9619, 0.9881] |
| `s1a_vs_verified_bg` | `random_32768_topk32_max` | 32,768 | untrained_width_matched_k32 | 0.9915 [0.9873, 0.9946] | +0.0025 [-0.0016, +0.0071] | 0.9913 [0.9844, 0.9952] |
| `s1a_vs_verified_bg` | `historical_4k_sae_max` | 4,096 | s1a70_train_includes_s1a_asymmetric | 0.9976 [0.9963, 0.9985] | +0.0085 [+0.0046, +0.0136] | 0.9951 [0.9892, 0.9982] |
| `s1a_vs_verified_bg` | `random_4096_relu_max` | 4,096 | untrained_relu_4096 | 0.9965 [0.9942, 0.9982] | +0.0074 [+0.0038, +0.0124] | 0.9961 [0.9923, 0.9982] |
| `s1a_vs_verified_bg` | `native_progen3_384_max` | 384 | raw_hidden_signed_max | 0.9947 [0.9916, 0.9970] | +0.0057 [+0.0024, +0.0098] | 0.9943 [0.9892, 0.9972] |
| `s1a_vs_verified_bg` | `native_progen3_384_mean` | 384 | raw_hidden_signed_mean | 0.9830 [0.9759, 0.9888] | -0.0061 [-0.0129, +0.0001] | 0.9431 [0.8970, 0.9744] |
| `s1a_vs_verified_bg` | `pca_384_train_only_max` | 384 | train_residue_pca_384 | 0.9930 [0.9885, 0.9961] | +0.0040 [+0.0005, +0.0078] | 0.9933 [0.9872, 0.9968] |
| `s1a_vs_verified_bg` | `pca_384_train_only_mean` | 384 | train_residue_pca_384 | 0.9971 [0.9955, 0.9982] | +0.0081 [+0.0045, +0.0128] | 0.9963 [0.9927, 0.9981] |
| `s1a_vs_verified_bg` | `pca_32_train_only_max` | 32 | train_residue_pca_top32 | 0.9930 [0.9885, 0.9961] | +0.0040 [+0.0005, +0.0078] | 0.9933 [0.9872, 0.9968] |
| `s1a_vs_verified_bg` | `random_384_max` | 384 | untrained_signed_384 | 0.9956 [0.9930, 0.9975] | +0.0066 [+0.0027, +0.0114] | 0.9872 [0.9752, 0.9962] |
| `s1a_reviewed_only` | `trial_140_sae_max` | 32,768 | benign_train_only_no_s1a | 0.9951 [0.9828, 0.9992] | +0.0000 [+0.0000, +0.0000] | 0.8254 [0.4130, 0.9891] |
| `s1a_reviewed_only` | `random_32768_topk32_max` | 32,768 | untrained_width_matched_k32 | 0.9993 [0.9965, 1.0000] | +0.0042 [+0.0007, +0.0139] | 0.9927 [0.9499, 1.0000] |
| `s1a_reviewed_only` | `historical_4k_sae_max` | 4,096 | s1a70_train_includes_s1a_asymmetric | 0.9948 [0.9766, 0.9997] | -0.0003 [-0.0086, +0.0039] | 0.9711 [0.8132, 0.9939] |
| `s1a_reviewed_only` | `random_4096_relu_max` | 4,096 | untrained_relu_4096 | 0.9862 [0.9361, 1.0000] | -0.0088 [-0.0517, +0.0037] | 0.9764 [0.8668, 0.9989] |
| `s1a_reviewed_only` | `native_progen3_384_max` | 384 | raw_hidden_signed_max | 0.9937 [0.9697, 0.9999] | -0.0014 [-0.0131, +0.0041] | 0.9786 [0.8677, 0.9981] |
| `s1a_reviewed_only` | `native_progen3_384_mean` | 384 | raw_hidden_signed_mean | 0.9809 [0.9676, 0.9879] | -0.0142 [-0.0220, -0.0067] | 0.4478 [0.1672, 0.6675] |
| `s1a_reviewed_only` | `pca_384_train_only_max` | 384 | train_residue_pca_384 | 0.9982 [0.9913, 1.0000] | +0.0032 [-0.0018, +0.0122] | 0.9802 [0.8529, 0.9989] |
| `s1a_reviewed_only` | `pca_384_train_only_mean` | 384 | train_residue_pca_384 | 0.9988 [0.9943, 1.0000] | +0.0037 [+0.0006, +0.0117] | 0.9893 [0.9280, 1.0000] |
| `s1a_reviewed_only` | `pca_32_train_only_max` | 32 | train_residue_pca_top32 | 0.9982 [0.9913, 1.0000] | +0.0032 [-0.0018, +0.0122] | 0.9802 [0.8529, 0.9989] |
| `s1a_reviewed_only` | `random_384_max` | 384 | untrained_signed_384 | 0.9870 [0.9443, 0.9993] | -0.0081 [-0.0410, +0.0025] | 0.9017 [0.6075, 0.9816] |
