# SAE_ProGen3 Project Update — December 9, 2026

## Executive Summary

Sprint in progress. Historical records are immutable; all new analyses use date-specific outputs. No protease generation or functional optimization is authorized.

## Starting Project State

Read the August 29 historical report in full; no subsequent reports existed. The user had already moved the root status file into project_reports (Git showed a root deletion and untracked report directory). Preserve that change. Historical unsigned perturbation statistics do not establish localization or signed biological control. The 64-sequence cohort has recovered ScanProsite PS00134 coordinates, but signed localized steering remains unresolved.

## Objectives for Today

Audit and verify historical artifacts; characterize cached native activations; validate intervention and autoregressive indexing; audit grouped statistics; build an atlas smoke pipeline and reproducible figures. Final statuses and results follow below.

## Interim Finding — Layer and scoring semantics

A substantive mismatch was confirmed before downstream biological claims:
training/extraction uses `outputs.hidden_states[6]`, while the legacy
`get_layer_hidden_state(outputs, 6)` returns `hidden_states[7]` and patches after
zero-based block 6. The old corrected identity control verifies internal patch
alignment, but does not verify alignment with the trained SAE representation.
A one-sequence background-only live check now confirms the training cache is
much closer to tuple index 6 than index 7. New explicit hidden-index APIs
preserve the legacy APIs and allow separately versioned corrected experiments.
No historical scientific result was overwritten. The legacy localized score
also pairs logits with same-position labels, rather than autoregressive next
tokens; new scoring infrastructure corrects that convention separately.


---

## Executive Summary

Final sprint record; this section supersedes the provisional starting entry while
preserving it. Scientific reporting was required and this daily report was
created and appended. The historical `project_reports/PROJECT_STATUS.md` was
not edited and no root status file was recreated.

The checkpoint configuration and historical numeric summaries reproduce.
However, a training/intervention layer mismatch was confirmed: the SAE was
trained on hidden tuple index 6, whereas historical reconstruction/causal
runners used tuple index 7 through zero-based block argument 6. A new explicit
hidden-index API gives an exact identity-only live patch at the trained
representation on one background sequence. Historical causal and behavioral
claims must be qualified until separately versioned, correctly aligned
experiments exist. The old localized readout also uses same-position labels,
absolute changes, and an outcome-selected top-k position set including special
tokens. It is not a biological localization or signed autoregressive metric.

A residue-only atlas now covers all 4,096 features on 128 uniformly sampled
sequences per train/test split (67,029 residue tokens total). Feature 3256 retains
strong observational PS00134 cross-reference discrimination, but its native
activation was zero at all 324 recovered pattern residues in the selected
54-positive-sequence cohort. This negative input-position localization result
must not be converted into a signed output-directionality claim. No protease
generation, functional optimization, SAE retraining, or nonzero live steering
experiment was run today.

## Objectives for Today

| Objective | Final status | Evidence / limitation |
| --- | --- | --- |
| P0 reconnaissance and preservation | COMPLETE | Historical reports, sources, checkpoints, caches, outputs and environment inspected; hashes verified |
| P0 canonical artifact audit | PARTIAL | Numeric summaries/FDR/bootstrap draws verified; full original enrichment activations and temporary signed smoke outputs not regenerated |
| P1 native characterization | COMPLETE for sampled scope | Dictionary-wide token metrics, sequence/position summaries, annotation discrimination, class/length/extreme-value diagnostics |
| P1 intervention/scoring validation | PARTIAL | Synthetic invariants and trained-layer live identity pass; historical layer/scoring defects confirmed; no corrected nonzero experiment |
| P1 statistical audit | COMPLETE for available saved data | Refit clustered interactions; 20 bootstrap iterations replayed per candidate; all saved CI summaries recomputed; leave-one-sequence and homology sensitivity |
| P1 publication figures | COMPLETE for available data | Four main figures plus three supplements, PDF/SVG/300-DPI PNG, independent plotting data |
| P2 independent confirmation | BLOCKED | Train was discovery data and test was used in prior causal selection; split separation alone is not independent validation |
| P2 reusable statistical utilities | COMPLETE initial implementation | Sequence/homology group bootstrap, leave-one-group-out, missing-aware FDR |
| P2 atlas infrastructure | COMPLETE initial implementation | Small smoke passed before 4,096-feature run; full-cohort scaling remains future work |
| Directional biological control / generation | BLOCKED | Layer/scoring corrections and signed localized evidence prerequisites unresolved; generation outside scope |

## Experiments Completed

### 1. Canonical result and reproducibility audit

**Question/rationale:** Do the available artifacts reproduce historical summaries,
and what do their metrics actually estimate?

**Methods/inputs:** `analysis.sprint_audit` reads canonical reconstruction,
identity, residual, enrichment, causal, confirmatory, bootstrap and annotation
files, with producing source inspected separately. It refits the original
fixed-effects interaction unchanged, preserves feature-specific concepts,
recomputes sequence-clustered intervals and BH FDR across three estimable
biological candidates, and replays the first 20 bootstrap draws using stored
base seed 3256 plus feature ID. It does not rerun all 5,000 historical fits.
All 5,000 saved draws per candidate are used to verify percentile intervals,
means, medians and positive fractions; prefix endpoints provide a stability
diagnostic rather than proof of convergence.

**Controls/results:** Corrected identity artifact has zero delta NLL and KL.
The earlier `identity_patch_check.csv` is a preserved failed diagnostic
(max |delta NLL| 0.525619, max KL 0.509949), not the corrected control.
Reconstruction mean relative degradation is 36.00152% when averaging sequence
ratios, versus 24.32674% for the ratio of mean NLLs. These are distinct,
consistently calculable estimands, not interchangeable summaries. Checkpoint
normalized validation NMSE is 0.1175574, EV 0.8824387, dead fraction 0;
raw hidden-state diagnostic NMSE/EV use different normalization/cohort scope.
Global enrichment q-values match BH over stored Fisher p-values across the
whole table; alternative within-annotation/point-biserial correction hypotheses
do not match. Absence of a cross-reference remains annotation absence.

**Interpretation/limitations:** Numerical reproducibility preserves the stored
experiments; it does not validate their layer assignment or biological metric
meaning. Historical mixed-effects fits remain unstable/inconclusive and were
not forced to converge. Published matched-KL numbers lack a standalone canonical
matched-comparison artifact defining their exact calculation; no such result
was reconstructed from assumptions. Original transient signed-smoke outputs
were in /tmp and are not available as canonical artifacts for numeric replay.

**Artifacts:** `artifact_audit.csv`, `fidelity_summary.csv`, `residual_summary.csv`,
`refit_statistics.csv`, `legacy_response_with_explicit_names.csv`,
`bootstrap_prefix_stability.csv`, `next_token_scoring_regression.csv`.

### 2. Intervention infrastructure and layer alignment

**Question:** Does the intervention target the SAE's actual training
representation and preserve exact identity?

**Methods/inputs:** Read extraction notebook, memmap metadata, checkpoint,
upstream hidden-state collection, and historical helper call sites. Load the
local ProGen-3 snapshot on CUDA in bfloat16 for the first stored background
sequence (sequence ID 2693, accession Q8PV21); compare its cached states to
live tuple indices 6 and 7. No nonzero intervention was applied.

**Controls/results:** New explicit tuple-index 6 patch (post zero-based block 5)
has max absolute logit difference 0, delta NLL 0, KL 0. The cache comparison is
reported below. Cached fp16 states are not bitwise identical to live bfloat16
states. Existing legacy APIs retain their original zero-based block semantics
for reproducibility; the new API rejects cross-batch broadcasting and final
normalized/embedding tuple states. Optional residue masks in the additive
helper leave padding/special input positions unchanged when supplied. Legacy
runners still omit that mask; historical results must not be described as
residue-only interventions.

**Scoring correction:** New `next_token_signed_deltas` gathers token t+1 from
logit t and requires an explicit boolean residue target mask. A synthetic
fixture gives a positive correctly aligned score and a negative legacy
same-position score for the same changed logit; versioned regression data are
saved. No biological signed outcomes were inferred from this fixture.

**Limitations:** Corrected nonzero experiments were not run. Historical
reconstruction degradation and residual leverage are observations of an
SAE applied outside its training representation; they do not yet establish
behavioral fidelity of reconstruction at the trained hidden index. The previous
identity controls did not detect this scientific mismatch.

**Artifacts:** `layer_alignment_audit.csv`, `layer_alignment_metadata.json`,
`layer_alignment_run.log`; expanded unit tests.

### 3. Native residue activation atlas

**Question:** What observational structure is present in the trained SAE,
excluding special tokens/padding and distinguishing tokens from sequences?

**Methods/inputs:** `analysis.feature_atlas` memory-maps existing raw embedding
PT files, validates contiguous sequence IDs and all unpadded token-position
mappings, checks AA-length+4 contracts, and encodes each sampled sequence with
the unchanged trained SAE/normalization. Seed 42 chooses 128 uniform sequences
without replacement per split, without label stratification. Smoke scope was
four sequences per split and six requested features. Only after its schema and
metrics passed was the run expanded to all 4,096 latents. Sampling covered
33,500 train and 33,529 test residue tokens; each split excluded 512 special
tokens. There is no padding in these retained caches.

**Outputs:** Activation frequency/zero fraction, nonzero mean/max/quantiles,
sequence prevalence, relative-position deciles, sequence-mean length
correlations, sequence-max AUROC/AUPRC with missing-label/constant-score guards,
representative residue heatmaps, decoder cosine and sequence coactivation for
a manageable 26-prevalent-plus-candidates subset. These pair summaries are not
proof of feature absorption, splitting, redundancy or polysemanticity.

**Confounding/uncertainty:** Saved-data diagnostics stratify candidates by
broad class proxy, compare winsorized and raw sequence means, report
within-class length correlations and within-S1A annotation discrimination, and
bootstrap by homology cluster (500 replicates, seed 42). They do not identify
orthogonal protein families. Full split checks show zero cross-split shared
accessions, exact sequences, or recorded cluster IDs; homology beyond the
recorded clustering threshold is not ruled out. Test data already participated
in prior causal selection, so the comparison is descriptive, not independent
confirmation. Original caches lack per-sequence content hashes; alignment is
verified against saved IDs, positions, lengths, and source metadata.

**Limitations:** Dictionary-wide means all latents, not all sequences. Features
unobserved in this finite sample are not established dead latents. Extreme
activations and class confounding remain important even with high AUROC.
No biological cross-reference absence is treated as confirmed biochemical
absence. No hypothesis-testing p-values are attached to token-level atlas
observations.

**Artifacts:** `atlas/feature_atlas.csv`, `atlas/feature_summary.csv`,
`atlas/associations.csv`, `atlas/sequence_features.csv`, `atlas/position_profiles.csv`,
`atlas/representative_activations.csv`, `atlas/pair_diagnostics.csv`,
`atlas/candidate_similarity_pairs.csv`, `atlas/multiple_annotation_indicators.csv`,
`atlas/candidate_class_strata.csv`, `atlas/candidate_grouped_uncertainty.csv`,
`atlas/within_family_proxy_associations.csv`, and metadata/logs.

### 4. Native 3256 activation at externally recovered pattern positions

**Question:** Is feature 3256 natively active at the recovered PS00134 input
residues of the existing selected cohort?

**Methods/inputs:** Existing exact 64-sequence causal cohort, trained-layer cache,
checkpoint, recovered 1-based ScanProsite coordinates. Verify each annotated
residue identity against the stored sequence. Compare per-sequence mean
activation across six pattern residues versus other residues for each of the
54 pattern-positive sequences. Resample whole sequences or recorded homology
clusters (1,000 replicates, seed 42); retain complete groups. The six-residue
pattern is distinct from the single PRU10078 active-site residue.

**Results:** All 324 annotated input residues have zero activation. Mean paired
pattern-minus-nonpattern activation is negative, as tabulated below; sequence
and cluster bootstrap intervals both exclude zero in this selected cohort.
The full 64-sequence cohort contains 26 clusters; its 54 positives contain 24.
New trained-layer native means differ from the historical live tuple-index-7
summary even when both include all CLM tokens; do not merge these scopes.

**Interpretation:** This is a negative result for native activation at these
exact input pattern positions. It does not reject broader sequence-level
association, imply biochemical inactivity, establish causal inhibition, or
measure signed predicted-output effects. Causal inference remains blocked.

**Artifacts:** `native_3256_cohort_sequences.csv`, `native_3256_cohort_residues.csv`,
`native_3256_scope_comparison.csv`, `native_3256_localization_summary.csv`,
`native_3256_localization_bootstrap.csv`, `native_3256_leave_cluster_out.csv`,
`native_3256_metadata.json`.

### 5. Historical statistical sensitivity

**Question:** Are saved unsigned interactions robust to sequence influence and
recorded homology dependence?

**Methods/controls:** Preserve original formula and outcome; refit after omitting
each sequence. Separately replace sequence clustering with recorded homology
cluster-robust covariance (26 clusters) and apply BH across the same three
estimable biological features. Feature 727 and control feature 1 remain
nonestimable for interactions because they lack genuine matched negative
support. No artificial negatives were added.

**Interpretation:** Leave-one-sequence-out coefficients remain positive for
all three candidates, but this does not remove homology or selection bias.
Feature 3256's homology-clustered interval crosses zero. Features 1644/2942/3256
have homology-sensitivity q-values shown below; these are exploratory
sensitivity results for the legacy off-training-layer, unsigned outcome,
not newly validated biological effects.

**Artifacts:** `leave_one_sequence_out.csv`, `homology_robust_sensitivity.csv`,
`bootstrap_prefix_stability.csv`.

## Quantitative Results

### Reconstruction (historical observed diagnostic; layer mismatch applies)

| n_sequences | mean_base_nll | mean_patched_nll | mean_delta_nll | mean_sequence_relative_pct | relative_of_means_pct | mean_raw_hidden_nmse | mean_raw_hidden_explained_variance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7963 | 2.145108 | 2.666943 | 0.521835 | 36.00152 | 24.32674 | 0.01843607 | 0.9830474 |

### Layer alignment on one background sequence

| sequence_id | class_label | hidden_tuple_index | zero_based_block_index | cache_relative_mse | cache_max_absolute_difference | cache_mean_cosine |
| --- | --- | --- | --- | --- | --- | --- |
| 2693 | 0 | 6 | 5 | 1.136997e-06 | 2 | 0.9999539 |
| 2693 | 0 | 7 | 6 | 0.007304277 | 33.5 | 0.8896904 |

### Original sequence-clustered interactions reproduced

| feature_id | n_concept_positive_sequences | n_concept_negative_sequences | beta_dose_x_concept | interaction_ci_low | interaction_ci_high | interaction_p | interaction_q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1644 | 49 | 15 | 0.02066284 | 0.005129578 | 0.0361961 | 0.009943962 | 0.01491594 |
| 2942 | 49 | 15 | 0.03160493 | 0.015385 | 0.04782486 | 0.0002410863 | 0.000723259 |
| 3256 | 54 | 10 | 0.01182768 | 0.001336528 | 0.02231884 | 0.02775519 | 0.02775519 |

### Homology-cluster robust sensitivity (26 clusters; exploratory)

| feature_id | n_sequences | n_clusters | beta_dose_x_concept | ci_low | ci_high | p | q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1644 | 64 | 26 | 0.02066284 | 9.268459e-05 | 0.04123299 | 0.04905238 | 0.07357857 |
| 2942 | 64 | 26 | 0.03160493 | 0.008453527 | 0.05475633 | 0.009449736 | 0.02834921 |
| 3256 | 64 | 26 | 0.01182768 | -0.001445698 | 0.02510106 | 0.07839861 | 0.07839861 |

### Native activation prevalence and magnitudes (128 sequences per split)

| split | feature_id | activation_frequency | zero_fraction | conditional_mean_activation | sequence_prevalence |
| --- | --- | --- | --- | --- | --- |
| train | 1 | 0.002567164 | 0.9974328 | 1.104317 | 0.3828125 |
| train | 727 | 0.00480597 | 0.995194 | 1.317233 | 0.34375 |
| train | 1644 | 0.002537313 | 0.9974627 | 2.037753 | 0.3125 |
| train | 2942 | 0.009880597 | 0.9901194 | 1.093813 | 0.3203125 |
| train | 3256 | 0.009074627 | 0.9909254 | 1.296693 | 0.296875 |
| test | 1 | 0.003608816 | 0.9963912 | 1.534867 | 0.4140625 |
| test | 727 | 0.004145665 | 0.9958543 | 1.485676 | 0.3046875 |
| test | 1644 | 0.002535119 | 0.9974649 | 1.679701 | 0.3203125 |
| test | 2942 | 0.009096603 | 0.9909034 | 1.084522 | 0.34375 |
| test | 3256 | 0.0102896 | 0.9897104 | 1.351647 | 0.3125 |

### Feature 3256 PS00134 cross-reference discrimination (sequence maxima)

| split | n_labeled | n_positive | n_negative | auroc | auprc |
| --- | --- | --- | --- | --- | --- |
| train | 128 | 30 | 98 | 0.997619 | 0.9916238 |
| test | 128 | 31 | 97 | 0.9933489 | 0.9794685 |

### Feature 3256 discrimination within the broad S1A class proxy

| split | feature_id | annotation | stratum | n_labeled | n_positive | n_negative | auroc | auprc | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | 3256 | has_ps00134 | class_label=1 | 35 | 31 | 4 | 0.9354839 | 0.9917971 | descriptive |
| train | 3256 | has_ps00134 | class_label=1 | 36 | 30 | 6 | 0.9611111 | 0.9916238 | descriptive |

### Selected-cohort native activation scopes

| scope | n_tokens | n_sequences | mean | sd | fraction_zero | min | q25 | q50 | q75 | q95 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_CLM_tokens_legacy_scope | 16884 | 64 | 0.04752423 | 0.2871133 | 0.9639303 | 0 | 0 | 0 | 0 | 0 | 3.314675 |
| residues_only | 16628 | 64 | 0.0482559 | 0.289254 | 0.963375 | 0 | 0 | 0 | 0 | 0 | 3.314675 |

### Selected-cohort input-pattern activation difference

| resampling_unit | n_sequences | n_groups | mean_paired_activation_difference | ci_low | ci_high | n_bootstrap | seed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sequence_id | 54 | 54 | -0.05373129 | -0.05701072 | -0.04996041 | 1000 | 42 |
| cluster_id | 54 | 24 | -0.05373129 | -0.0576065 | -0.04996021 | 1000 | 42 |

### Machine-readable audit status counts

| status | n_checks |
| --- | --- |
| VERIFIED | 85 |
| DISCREPANCY | 5 |
| NOT_MATCHED | 3 |

`DISCREPANCY` includes the preserved old failed identity diagnostic (two metrics),
the layer mismatch, the same-position scoring mismatch, and the deliberately
separated native-layer mean. `NOT_MATCHED` rows are alternative enrichment FDR
hypotheses, not additional proven bugs.

## Scientific Conclusions

**Established:** Checkpoint dimensions/k and normalized validation metrics are
verified; old numerical summaries and fixed-effects statistics reproduce; cached
train/test metadata has recorded split separation; the explicit trained-index
identity patch and synthetic additive invariants pass. Native sequence-level
PS00134 annotation discrimination remains strong on this sampled dataset.

**Preliminary/descriptive:** Atlas associations, class/length sensitivity,
pair similarities, native input-position localization, and exploratory
homology-robust reanalysis. The selected-cohort lack of native pattern activation
is preserved as an unfavorable localization result.

**Inconclusive/blocked:** Correctly aligned reconstruction behavioral fidelity;
signed localized biological effects; homology-robust 3256 interaction; independent
confirmation; feature promotion; generative control and biochemical function.
The historical mixed-model failures, no-negative-support feature 727 limitation,
and sparse-latent symmetric-displacement stop condition are preserved. The
current strongest conclusion is an observationally informative feature with
recorded model sensitivity under a methodologically limited historical setup,
not a validated biological controller. Do not reuse the old ranking as a
causal promotion decision.

## Figures Generated

All seven figure sets are derived from saved real artifacts, with white
backgrounds, consistent feature colors, labeled units and uncertainty type.
Each is exported to vector PDF, SVG and 300-DPI PNG. Figure 1 labels the historical
layer limitation and distinguishes normalized checkpoint reconstruction metrics
from behavioral NLL. Figure 2 uses nonzero IQRs (not confidence intervals).
Figure 3 distinguishes sequence/homology clustered intervals, saved bootstrap
distributions and leave-one-sequence sensitivity for the legacy unsigned metric.
Figure 4 is a sampled observational atlas. Supplements show negative native
pattern localization, bootstrap-prefix/cohort support diagnostics, and a descriptive
discovery/test comparison that explicitly disclaims independent confirmation.

Plot script: `analysis/sprint_figures.py`; command:
`python -m analysis.sprint_figures`. Independent plotting tables are in
`figures/20261209/plot_data/`. No signed biological directionality figure was
fabricated from absent data.

| figure | sources | outputs | meaning |
| --- | --- | --- | --- |
| figure1_reconstruction_behavioral_fidelity | fidelity_summary;residual_summary;reconstruction;identity;checkpoint_validation_metrics | figures/20261209/figure1_reconstruction_behavioral_fidelity.pdf;figures/20261209/figure1_reconstruction_behavioral_fidelity.svg;figures/20261209/figure1_reconstruction_behavioral_fidelity.png | Full reconstruction is behaviorally disruptive; additive displacements are a separate operation. No new backbone run. |
| figure2_native_activation_characteristics | feature_atlas;sequence_features;position_profiles | figures/20261209/figure2_native_activation_characteristics.pdf;figures/20261209/figure2_native_activation_characteristics.svg;figures/20261209/figure2_native_activation_characteristics.png | Residue-only descriptive observations on 128 sampled test sequences; nonzero intervals are IQRs, not confidence intervals. |
| figure3_historical_unsigned_statistical_evidence | refit_statistics;historical_bootstrap;leave_one_sequence_out;homology_sensitivity | figures/20261209/figure3_historical_unsigned_statistical_evidence.pdf;figures/20261209/figure3_historical_unsigned_statistical_evidence.svg;figures/20261209/figure3_historical_unsigned_statistical_evidence.png | Historical interactions reproduced; homology-robust interval for 3256 crosses zero. Legacy readout uses same-position labels and unsigned changes. |
| figure4_observational_feature_atlas | feature_atlas;associations;representative_activations;pair_diagnostics | figures/20261209/figure4_observational_feature_atlas.pdf;figures/20261209/figure4_observational_feature_atlas.svg;figures/20261209/figure4_observational_feature_atlas.png | Dictionary-wide features, sampled sequences. Similarity does not establish redundancy or polysemanticity; annotation absence is not verified biological absence. |
| supplement_native_3256_pattern_localization | native_localization;native_cohort | figures/20261209/supplement_native_3256_pattern_localization.pdf;figures/20261209/supplement_native_3256_pattern_localization.svg;figures/20261209/supplement_native_3256_pattern_localization.png | Observational input-residue localization in selected historical cohort, not causal control or independent confirmation. |
| supplement_bootstrap_and_cohort_support | bootstrap_prefix_stability;refit_statistics | figures/20261209/supplement_bootstrap_and_cohort_support.pdf;figures/20261209/supplement_bootstrap_and_cohort_support.svg;figures/20261209/supplement_bootstrap_and_cohort_support.png | Prefix endpoint stability is a diagnostic, not proof of bootstrap convergence; cohorts are selected and imbalanced. |
| supplement_discovery_test_comparison | feature_atlas;associations;sequence_features | figures/20261209/supplement_discovery_test_comparison.pdf;figures/20261209/supplement_discovery_test_comparison.svg;figures/20261209/supplement_discovery_test_comparison.png | Train/test comparison without independent-validation claim; 128 uniformly selected sequences per split, not balanced by class. |

## Code and Infrastructure Changes

- `AGENTS.md`: reporting convention now points to immutable historical reports
  and cumulative daily files, as explicitly requested.
- `README.md`: remove unsupported generation/control claims; document the layer
  and scoring limitations and reproduction commands.
- `scripts/evaluate_reconstruction.py`: preserve additive displacement math;
  add optional residue input masking, feature/normalization/finite-target
  guards, per-batch/per-token target shape handling, and explicit hidden tuple
  indexing/patch APIs. Legacy block APIs retain their behavior.
- `analysis/autoregressive_metrics.py`: signed next-token deltas with explicit
  target masks and forward-CLM residue masks.
- `analysis/grouped_validation.py`: whole-group bootstrap, leave-one-group-out,
  missing-aware BH FDR. Group draws retain all repeated observations.
- `analysis/feature_atlas.py`: reusable cached-activation characterization CLI.
- `analysis/atlas_diagnostics.py`: class/length/extreme-value and grouped atlas
  diagnostics; conservative pair/multiple-label indicator tables.
- `analysis/native_cohort_validation.py`: observational coordinate-verified
  native activation localization with sequence/cluster resampling.
- `analysis/layer_alignment_audit.py`: single-background live cache alignment
  and trained-index identity-only validation.
- `analysis/sprint_audit.py`: read-only canonical audit, statistical replay and
  versioned sensitivity/scoring data.
- `analysis/sprint_figures.py`: seven reproducible figure sets with plot data.
- `analysis/sprint_report.py`: append this final data-derived record and manifests.
- `tests/test_reconstruction_eval.py`: repair malformed existing identity
  fixture; add masking/bias/normalization/index/shape invariants.
- `tests/test_sprint_validation.py`: grouped dependence/FDR, scoring alignment
  and sign, label edge cases, deterministic cache atlas integration.

No upstream `progen3/` edits, training, checkpoint writes, commits or pushes.

## Tests and Reproducibility

Final full suite: **60 passed, 3 warnings in 8.53s**.


Initial focused reconstruction suite found 1 failure / 2 passes: the old dummy
encoder returned five latents for a four-column decoder and used an arbitrary
non-native target in an identity test. The fixture was corrected, not used as
evidence of a production mathematical bug. New tests include exact no-op,
inactive-feature suppression/insertion distinction, bias/mean exclusion from
displacements, std scaling, special/padding masks, batch and feature indexing,
repeatability, signed next-token versus legacy same-position scoring, whole-group
resampling, missing labels, constant features, and end-to-end cache mapping.
An atlas integer-label coercion issue was caught during output inspection,
fixed before final output generation, and regression-tested. Only new outputs
were regenerated.

Warnings: two upstream flash-attention AMP deprecations and a statsmodels
covariance square-root warning in a synthetic confirmatory test. These were
not suppressed or interpreted as biological evidence. Historical mixed-effect
nonconvergence remains unresolved; it was not rerun.

Working interpreter, packages, GPU, CUDA visibility, backbone snapshot and Git
revision are recorded in `results/20261209/environment.json`; checkpoint SHA256,
seed, dataset hashes and sampled sequence IDs are in atlas metadata. Primary
commands and the initial failures are in `results/20261209/commands.txt`;
stdout/stderr/test logs are stored alongside. The default system Python has a
missing MKL library and `.venv` has no torch; neither was repaired or used for
scientific computation. The existing `sae` environment was used unchanged.

Environment: Python 3.10.20, torch 2.5.1+cu124, CUDA 12.4, GPU NVIDIA L40S; 1 visible device.


Backbone extraction was not repeated; only the single background identity audit
loaded the backbone. All other GPU work encoded cached states through the SAE,
sequentially. `/usr/bin/time -v` recorded atlas runtime and resident memory in
`atlas_run.log`. New atlas outputs are deterministic under the recorded seed,
subject to device/library numerical behavior; whole output bytes across GPU
architectures are not guaranteed. `git diff --check` passed.

## Blockers and Failed Experiments

- **Confirmed layer mismatch:** historical reconstruction and causal runs use
  the representation after one additional transformer block compared with SAE
  training. No corrected nonzero biological causal experiment was run today.
- **Legacy scoring defect:** same-position true-token lookup is not causal-LM
  next-token scoring. Global shifted NLL remains a separate valid readout.
  No signed localized result can be recovered by changing column names.
- **Interpretation failure:** legacy top-k absolute-change concentration has no
  biological coordinate mask and discards effect sign. Renamed versioned
  columns document it without altering history.
- **Homology dependence:** 3256's exploratory homology-robust 95% interval crosses
  zero and FDR does not pass; sequence support is not independent cluster support.
- **Negative native localization:** all recovered PS00134 input residues are
  inactive for feature 3256 in the exact selected cohort. This is not proof of
  absence of downstream causal effects.
- **Independent validation unavailable:** cross-split leakage checks pass for
  recorded IDs/sequences/clusters, but candidates were selected using available
  discovery/intervention data. An untouched external cohort is needed.
- **Incomplete provenance/replay:** original transient signed-smoke results and
  a canonical reproducible matched-KL comparison artifact are unavailable. Full
  enrichment input activations were not regenerated; stored support/FDR and new
  sampled associations are the executed audit scope.
- **Atlas limits:** sampled sequences, broad family proxies, exploratory label
  overlap and limited pair subset cannot establish monosemanticity, absorption,
  splitting, redundancy, or polysemanticity. Full-dataset atlas scaling remains
  unexecuted.

## Updated Project Status

The project is at methodological correction and observational characterization,
with causal promotion **BLOCKED**. Native atlas infrastructure is **COMPLETE**
for its sampled scope; independent confirmation and full-cohort characterization
are **NOT STARTED/BLOCKED** as specified above. Core additive/identity/indexing
infrastructure tests are **COMPLETE**, while corrected nonzero intervention
validation is **PARTIAL**. Historical biological directionality remains
**INCONCLUSIVE**. Historical report assertions of already-correct training-layer
alignment are superseded by the source and live audit evidence recorded here.

## Next Steps

1. **Reestablish trained-layer behavioral fidelity.** Freeze hidden tuple index
   6 and backbone/checkpoint revisions; run baseline, trained-index identity,
   full reconstruction, residual interpolation and matched random controls on
   a small prespecified benign cohort. Accept only exact/tolerance-documented
   identity and complete schema/provenance. Keep old off-layer outputs distinct.
2. **Validate corrected signed scoring before biological steering.** Use
   synthetic next-token fixtures, explicit residue target masks, batch-safe
   patching, and predetermined benign reference sequences. Acceptance: correct
   input/output correspondence, special-token exclusion, no-op identity and
   signed probabilities, without protease optimization or variant generation.
3. **Prespecify causal design only after those gates pass.** Distinguish
   suppression, amplification and insertion. Sparse nonnegative latents make
   the old symmetric negative displacement invalid; native scaling is a
   possible separately justified design, not an experiment completed today.
   Do not proceed under the old target-zero/no-op assumption.
4. **Acquire untouched, homology-aware confirmation data.** Freeze feature IDs,
   concept-specific annotation rules, unknown-label handling, family/length
   matching, cluster resampling and FDR family before evaluation. Require
   positive/negative support and no discovery-selection overlap. Absence of a
   database cross-reference alone does not establish biological negativity.
5. **Scale the atlas after resource review.** Keep streaming caches, retain
   sequence and cluster units, validate representative positional effects and
   family confounding, and quantify sample-size stability. Pair similarities
   only nominate hypotheses for additional validation. No generation gate has
   passed.

## Artifact Manifest

`results/20261209/artifact_manifest.csv` enumerates all new data, figures,
plotting tables, scripts, logs and this report with byte sizes (report size may
increase when later records are appended). Principal roots:

- `results/20261209/`: audit, sensitivity, layer/scoring, native localization,
  integrity, environment, command and test artifacts.
- `results/20261209/atlas_smoke/`: six-feature/four-sequence smoke outputs.
- `results/20261209/atlas/`: all-feature/sample-cohort atlas and diagnostics.
- `figures/20261209/`: 21 figure files, seven figure sets, manifest and plot data.
- `analysis/`, `scripts/`, `tests/`: source changes listed above.
- `project_reports/PROJECT_UPDATE_120926.md`: this cumulative daily report.

Generated results are intentionally ignored by the existing Git rules in some
locations. They exist on disk; none was committed, force-added or pushed.
Checkpoints, multi-GB activation caches, and embeddings were never added to Git.

## Historical Record Integrity

SHA256 before/after verification: **66 historical files checked; 0 changed**, including all pre-existing reports and scientific result artifacts/checkpoints under `results/`. No exceptions. The pre-existing root `PROJECT_STATUS.md` deletion and untracked `project_reports/` relocation were preserved. `project_reports/PROJECT_STATUS.md` was not updated, per the user's explicit immutable-history instruction. All new scientific state is recorded in today's daily file.


---

## Sprint 2 — Corrected Behavioral Fidelity and Representation Validation

### Sprint 2 Executive Summary

Completed the supported correct-layer reconstruction experiment and methodological
validation. **Gate C fails:** full SAE replacement gives mean sequence relative
NLL degradation **38.9131%** (95% whole-sequence / recorded
homology-cluster bootstrap CI [26.0483,
53.6809]) against the fixed **<5%** target.
Mean NLL rises from 1.882850 to 2.369162 nats/residue.
Numerical metrics at the correct representation are raw NMSE 0.054212,
raw EV 0.914753, and mean cosine 0.949044.
These are measurements, not an invented numerical pass criterion.

Gates A/B/D pass: the actual insertion boundary is verified, same-run identity
is exact on all 39 references, and all 15 signed-scoring checks pass.
The atlas was reproduced exactly and expanded to 640 new sequences from 640
clusters, with 168,771 residue observations. Gate E is PARTIAL; these are new
cluster-disjoint internal observations, not untouched external confirmation.
Gate F remains BLOCKED. Eight figure sets and machine-readable evidence/manifests
were produced. Current SAE is retained as a frozen observational/reference model,
not a behaviorally faithful full-state replacement. No new SAE training,
protease-specific nonzero steering, generation or functional optimization ran.

A supplementary matched-fit PCA reconstruction run stopped on a strict
cross-process unmodified-baseline NLL discrepancy of 0.000321150
(tolerance 1e-6). This incomplete comparison and its failure logs are preserved;
it is not presented as a successfully matched experiment. The primary benchmark
compares every condition with its own same-run baseline and retains exact
identity, so its large fidelity failure is not an artifact of this later
cross-process comparison. Cross-process bitwise/narrow-tolerance reproducibility
remains unresolved and must be investigated before pooling separate runs.

### Starting State

Read `project_reports/PROJECT_STATUS.md`, the complete prior December 9 report,
current source/tests/configurations/manifests and the full Sprint 2 instructions.
The originally attached instructions ended at “Distribution of”; the user supplied
the complete continuation before downstream work. Expected starting results
were checked against actual artifacts. Inherited findings remain preserved:
training tuple 6 versus legacy intervention tuple 7, unsigned same-position legacy
localized scoring, an initial 4,096-feature/256-sequence atlas, zero activation at
all 324 recovered pattern residues for feature 3256, and the prior homology-aware
interaction CI crossing zero. No attempt was made to rescue that causal hypothesis
through feature reselection or a changed localization definition.

Existing user changes, including the old root status deletion and report relocation,
were retained. Prior report bytes were frozen before writing; this section is
appended to the same December 9 report. All scientific outputs use separate
`results/20261209/sprint2/` and `figures/20261209/sprint2/` paths.

### Corrected Hidden-State Mapping

Actual ProGen-3 implementation: token embeddings plus sequence-ID embeddings
form tuple 0 / block 0 input. For an internal index i, tuple i is the input to
zero-based block i and the residual-stream output of block i−1. Thus **tuple 6
= block 5 output = block 6 input**, before block 6's internal input RMSNorm.
The raw block output includes its residual additions; it is not a normalized
SAE coordinate system. Tuple 10 is the final `model.norm` output after block 9,
not simply block 9's raw output. Internal input/post-attention RMSNorms remain
inside each block. SAE normalization is a separate saved coordinate transform:
`x=(h-input_mean)/input_std`, then `h_hat=SAE(x)*input_std+input_mean`.

`analysis.representation_validation.capture_boundaries` records embedding sums,
block inputs/outputs and final-normalization boundaries without altering the
forward return. Every hook is removed on exit, including exceptional exits.
The reconstruction is inserted through the existing tested explicit-index API;
a downstream block-6 pre-hook independently verifies the actual inserted tensor.
A total of **858** live boundary comparisons and **15**
first-reference condition insertion checks have max/mean absolute difference 0.
All 39 reference cache comparisons pass the predeclared fp16/bf16 tolerances.
Shape, dtype, eval state, max/mean absolute error, relative L2/MSE and cosine are
saved per comparison. Model is eval, backbone bf16, SAE and metric calculations
fp32, no cache during model forwards. Backbone revision is pinned to
`006a4f9bde532c0813d7b7d52838b24f9f3adfb1`; checkpoint SHA256 is
`4c7ffdc3d01a3cafc37385457d9a0d6021d96c3435e5623971998903dd990c9c`.

Cache/live relative L2 range: 0.0006732 to
0.0026285; minimum mean cosine
0.9998119. Live location equality is exact, while the cache
is not claimed bitwise identical. The independent tests distinguish tuple 6
from block 6, verify final normalization semantics, detect deliberately shifted
captured tensors, and check hook cleanup.

### Reconstruction Fidelity Results

**Prespecification and support.** Recovered the original approximately 5% target
from `repo_layout.txt:36`; the user specifies a strict <5% rule. No separate
original numerical threshold was recovered, so numerical success is not assigned
from an invented cutoff. The protocol JSON fixes this before outcomes. The
predeclared housekeeping entry-name whitelist and class-0 test partition were
used to define benign reference families (nucleotide kinases, reductases,
superoxide dismutases, ribosomal and other housekeeping references). These
family assignments are stored UniProt entry-name proxies, not fresh biochemical
annotation. The initial request for 64 clusters failed **before inference**:
only 39 eligible clusters exist. All 39 supported clusters were then evaluated,
one seeded member each, with no substitute proteins or broadened filter.
The separate two-reference smoke passed before this full supported run.

**Paired conditions.** Baseline, explicit identity, full SAE reconstruction,
a separately labeled residue-only SAE variant, residual restoration fractions
0.10/0.25/0.50/0.75/0.90/0.95/1.00, per-token L2-matched Gaussian perturbations,
a globally orthogonally rotated residual control, and conventional linear
reconstruction pilots. Primary replacement acts on all nonpadding CLM states;
all primary conditions use the same sequence, precision and evaluation target
mask. The secondary residue-only condition intentionally preserves special-token
input states and is never conflated with full replacement. Single-sequence
forwards contain no padding; target masks exclude BOS, both terminator tokens
and EOS. A residue at input position p is scored from logit p−1, including the
first residue from its preceding terminator-position logit.

**Primary estimand:** mean across sequences of 100*(patched NLL−base NLL)/base NLL.
NLL is mean true next-residue negative log probability. Sequence-weighted and
token-weighted means are both saved, as is the ratio of aggregate NLLs. They
are distinct estimands. Bootstrap uses 2,000 whole-sequence draws, seed 42;
because the cohort contains one sequence per cluster, these are also recorded
homology-cluster draws. Tokens are never treated as independent proteins.

| condition | n_sequences | n_residue_targets | base_nll | patched_nll | delta_nll | relative_nll_degradation_pct | relative_nll_degradation_pct_ci_low | relative_nll_degradation_pct_ci_high | relative_of_aggregate_nll_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 39 | 9172 | 1.88285 | 1.88285 | 0 | 0 | 0 | 0 | 0 |
| identity | 39 | 9172 | 1.88285 | 1.88285 | 0 | 0 | 0 | 0 | 0 |
| sae | 39 | 9172 | 1.88285 | 2.369162 | 0.4863119 | 38.91312 | 26.04831 | 53.68086 | 25.8285 |
| sae_residue_only | 39 | 9172 | 1.88285 | 2.369044 | 0.4861942 | 38.91138 | 26.0328 | 53.69977 | 25.82225 |

Representation metrics (sequence means, residue input positions only):

| mse | nmse | explained_variance | reconstruction_cosine | relative_error_l2 | mean_error_norm | mean_hidden_norm |
| --- | --- | --- | --- | --- | --- | --- |
| 1.3764 | 0.05421242 | 0.9147529 | 0.9490437 | 0.2296068 | 21.53381 | 73.24543 |

Behavioral metrics (fixed next-residue targets):

| kl_base_to_patched | top1_agreement | topk_set_overlap | entropy_difference | base_perplexity_from_aggregate_nll | patched_perplexity_from_aggregate_nll |
| --- | --- | --- | --- | --- | --- |
| 0.4734118 | 0.5551443 | 0.7090818 | 0.531264 | 6.572209 | 10.68843 |

KL is `KL(p_baseline || p_condition)` in nats per residue-prediction position.
Top-1 agreement is equality of argmax IDs; top-5 agreement is set intersection
size divided by five, averaged over those same positions. Entropy difference
is condition minus baseline. Perplexity reported here is exp(aggregate NLL),
not an arithmetic mean of per-sequence perplexities. MSE/NMSE use raw hidden
coordinates; EV uses centered residual/original variance and is **not clipped
below zero**, unlike the legacy reconstruction-report helper, so poor controls
remain visible. Normalized checkpoint validation NMSE/EV are different metrics
and are not directly substituted for these cohort-level raw metrics.

Mean sequence relative degradation and its whole interval exceed 5%; full
replacement fails. The token-weighted metrics also fail. Residue-only versus
all-CLM SAE replacement has nearly the same mean degradation in this cohort;
this observation does not establish special-token irrelevance in other settings.

Historical comparison is contextual only:

| scope | n_sequences | base_nll | patched_nll | delta_nll | mean_sequence_relative_pct |
| --- | --- | --- | --- | --- | --- |
| historical, tuple index 7; mixed test cohort; legacy special targets included | 7963 | 2.145108 | 2.666943 | 0.521835 | 36.00152 |
| new, tuple index 6; housekeeping cohort; residue targets only | 39 | 1.88285 | 2.369162 | 0.4863119 | 38.91312 |

The qualitative conclusion of behavioral non-faithfulness persists at the
correct training index. Cohort composition, masks and layer differ, so these
tables do **not** estimate a paired benefit or harm caused by indexing correction.
The earlier off-layer experiment remains valid only as that recorded diagnostic.

### Reconstruction Residual Analysis

Retained the historical interpolation convention:
`h_lambda = h_hat + lambda*(h-h_hat)`; lambda 0 is full reconstruction, lambda 1
is native identity. This is distinct from latent-feature displacement steering.
The lambda-1 endpoint is explicitly native h to preserve exact identity.
Generic controls perturb native h by norm-matched error directions. Norm matching
is exact before model-precision insertion within numerical tolerance; the actual
inserted bf16 representation errors are measured separately. The rotated control
preserves the residual vector norms and covariance spectrum but changes orientation.

| condition | restored_residual_fraction | delta_nll | relative_nll_degradation_pct | relative_nll_degradation_pct_ci_low | relative_nll_degradation_pct_ci_high | kl_base_to_patched |
| --- | --- | --- | --- | --- | --- | --- |
| sae | 0 | 0.4863119 | 38.91312 | 26.04831 | 53.68086 | 0.4734118 |
| residual_interpolation | 0.1 | 0.3983132 | 31.81109 | 21.22901 | 44.17842 | 0.3863393 |
| residual_interpolation | 0.25 | 0.2742226 | 21.89541 | 14.44312 | 30.71849 | 0.264334 |
| residual_interpolation | 0.5 | 0.1164028 | 9.297608 | 5.994133 | 13.28845 | 0.1115577 |
| residual_interpolation | 0.75 | 0.02799684 | 2.209009 | 1.336864 | 3.242149 | 0.02684489 |
| residual_interpolation | 0.9 | 0.004132013 | 0.3101905 | 0.08110308 | 0.5556041 | 0.005014652 |
| residual_interpolation | 0.95 | 0.001507868 | 0.112964 | 0.005675347 | 0.2356398 | 0.001760203 |
| residual_interpolation | 1 | 0 | 0 | 0 | 0 | 0 |
| gaussian_error_control | NA | 0.3320142 | 26.50696 | 17.49716 | 37.20578 | 0.337671 |
| rotated_residual_control | NA | 0.3328307 | 26.44848 | 17.76057 | 36.47482 | 0.3316495 |

At 75% residual restoration, mean relative degradation is
2.20901%.
This is not a pass for full SAE replacement: it explicitly restores native information.
Mean raw reconstruction relative L2 error is 0.229607;
the residual is about 23% of hidden-state L2 norm, not an arbitrarily “tiny” vector.
Raw residual covariance entropy effective dimension is
315.547/384; it is broad rather than
established low dimensional structure. Covariance uses fp32 pre-insertion residuals;
actual representation metrics use the bf16 inserted state.

Largest-error-position concentration (mean across sequences; ceiling-rounded
position counts are saved):

| top_position_fraction | fraction_total_squared_error |
| --- | --- |
| 0.01 | 0.0747094 |
| 0.05 | 0.1756247 |
| 0.1 | 0.261551 |

Descriptive correlation evidence:

| level | metric | response | n | spearman_r | ci_low | ci_high | bootstrap_replicates | seed | interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sequence (one per homology cluster) | mse | delta_nll | 39 | 0.7639676 | 0.5786272 | 0.8708023 | 1000 | 42 | descriptive, no multiple-tested significance claim |
| sequence (one per homology cluster) | nmse | delta_nll | 39 | 0.790081 | 0.600201 | 0.8896594 | 1000 | 42 | descriptive, no multiple-tested significance claim |
| sequence (one per homology cluster) | reconstruction_cosine | delta_nll | 39 | -0.8495951 | -0.9169423 | -0.7196062 | 1000 | 42 | descriptive, no multiple-tested significance claim |
| sequence (one per homology cluster) | relative_error_l2 | delta_nll | 39 | 0.790081 | 0.600201 | 0.8896594 | 1000 | 42 | descriptive, no multiple-tested significance claim |
| sequence (one per homology cluster) | mean_error_norm | delta_nll | 39 | 0.7688259 | 0.5801866 | 0.8744562 | 1000 | 42 | descriptive, no multiple-tested significance claim |
| token (descriptive only, correlated within sequence) | error_squared_norm | delta_nll_next_residue | 9133 | 0.3072004 | NA | NA | 0 | 42 | no iid-token p-value or confidence interval |

Numerical error and behavioral degradation are strongly associated across these
references (NMSE Spearman about 0.79), yet numerical fidelity does not guarantee
the <5% behavioral target. The native reconstruction direction is more disruptive
than the tested norm-matched controls; controls themselves are substantially
disruptive. This establishes neither biological localization nor concept specificity.
For positional analysis, error at input residue p is aligned to behavioral
change for the **next** residue p+1; same-residue pairs are not misrepresented
as local next-token effects. No iid-token p-value or token-level bootstrap CI
is reported. Position-profile uncertainty resamples full sequence profiles.

`ranked_residual_explanations.csv` orders explanations by directness of evidence:
(1) different Euclidean/predictive objectives, (2) orientation beyond size,
(3) sequence/position heterogeneity, (4) behavior-aware training as an **untested**
future hypothesis. No retraining was used to remove this negative result.

### Signed Scoring Validation

New metric: `log p_condition(x[t+1] | prefix through t) − log p_base(x[t+1] | prefix through t)`.
NLL change is its negative mean over a fixed residue-target mask. Absolute token
changes are computed before averaging and do not imply sign. Report the signed
mean **together with** mean absolute change and positive/negative/zero fractions,
so opposing effects cannot be hidden by cancellation. A balanced +0.2/−0.2
fixture has signed mean 0 and mean absolute 0.2.

Analytic fixtures use known probability ratios and an independently written
NumPy log-softmax calculation. Tests cover exact identity, positive/negative
responses, BOS/EOS/terminators/padding, unequal batches, missing annotations,
explicit target masks and out-of-vocabulary sentinels at masked positions.
The helper now gathers safe dummy labels only at excluded positions; invalid
**unmasked** labels still raise. Missing labels stay excluded, never negatives.
The synthetic legacy comparison deliberately shows that a same-position score
can have the opposite sign because it scores a different target. Renaming old
absolute metrics cannot recover lost sign or correct alignment.

| validation | expected | observed | absolute_error | tolerance | status |
| --- | --- | --- | --- | --- | --- |
| positive_target_probability | 0.2 | 0.2 | 4.768372e-08 | 1e-06 | PASS |
| negative_target_probability | -0.2 | -0.1999999 | 7.152557e-08 | 1e-06 | PASS |
| independent_second_batch_unequal_length | 0.2 | 0.2 | 4.768372e-08 | 1e-06 | PASS |
| exact_identity | 0 | 0 | 0 | 0 | PASS |
| BOS_EOS_terminator_padding_excluded | 0 | 0 | 0 | 0 | PASS |
| opposing_effects_signed_mean | 0 | 0 | 0 | 0 | PASS |
| opposing_effects_absolute_mean | 0.2 | 0.2 | 0 | 0 | PASS |
| opposing_effects_positive_fraction | 0.5 | 0.5 | 0 | 0 | PASS |
| missing_annotations_excluded | 2 | 2 | 0 | 0 | PASS |
| independent_numpy_logprob_batch0_logit1 | 0.2 | 0.2 | 4.578431e-08 | 1e-06 | PASS |
| independent_numpy_logprob_batch0_logit2 | -0.2 | -0.1999999 | 6.886562e-08 | 1e-06 | PASS |
| independent_numpy_logprob_batch1_logit1 | 0.2 | 0.2 | 4.578431e-08 | 1e-06 | PASS |
| benign_forward_signed_mean_equals_minus_delta_NLL | 0 | 2.642823e-07 | 2.642823e-07 | 2e-06 | PASS |
| benign_identity_exact_signed_zero | 0 | 0 | 0 | 0 | PASS |
| benign_magnitudes_do_not_conceal_cancellation | 0 | 0 | 0 | 0 | PASS |

The benign forward check verifies signed mean = −delta NLL within 2e-6, exact
identity signed zero, and mean absolute >= absolute signed mean. Gate D passes
for this methodological scope; no causal biological readout was evaluated.
Definitions and the validation table are saved separately under `scoring/`.

### Feature Atlas Progress

Reproduced all 8,192 original feature/split rows on the exact original 256-sequence
sample; every compared metric has max absolute difference 0. This rerun was
explicitly requested as a reproducibility check, not performed merely to confirm
files existed. The original atlas outputs were preserved.

After a five-cohort/four-cluster smoke, encoded five 128-cluster samples:
train A/B, test A/B, and validation A. Each uses one protein per recorded cluster.
Excluded prior atlas/smoke clusters, prior causal test clusters and the new
reconstruction test clusters. All 640 selected accessions and exact sequences
are distinct. The new coverage is 168,771 residue tokens; no backbone extraction
was repeated for atlas work. Train/test A+B pools increase support to 256 while
remaining explicitly nested, not a third independent replicate.

Metrics cover all 4,096 latents: frequency, conditional magnitude/quantiles,
maximum, sequence prevalence, position preference, between-sequence variance,
and activation-mass token entropy (nats and normalized by log token count).
Zero-support conditional quantities remain undefined. Prefixes 32/64/128
quantify sample-size sensitivity; exact nonzero quantiles are calculated at full
endpoints only, with prefix quantiles explicitly missing. No dense whole-cohort
token-by-feature matrix was stored. Sequence summaries and sparse active values
support the streaming computation; compressed sequence-by-feature summaries
are intermediate diagnostic artifacts, not checkpoints.

| comparison | metric | n_features | spearman_r | median_absolute_difference |
| --- | --- | --- | --- | --- |
| train_A_vs_B_disjoint_clusters | activation_frequency | 4096 | 0.8288886 | 0.0008312433 |
| train_A_vs_B_disjoint_clusters | conditional_mean_activation | 4000 | 0.6556348 | 0.1317952 |
| train_A_vs_B_disjoint_clusters | sequence_prevalence | 4096 | 0.9691647 | 0.03125 |
| test_A_vs_B_disjoint_clusters | activation_frequency | 4096 | 0.8605015 | 0.0007737027 |
| test_A_vs_B_disjoint_clusters | conditional_mean_activation | 4004 | 0.6670114 | 0.1273395 |
| test_A_vs_B_disjoint_clusters | sequence_prevalence | 4096 | 0.9686474 | 0.03125 |
| train_prior128_vs_new256_disjoint_clusters | activation_frequency | 4096 | 0.8767836 | 0.0008773382 |
| test_prior128_vs_new256_disjoint_clusters | activation_frequency | 4096 | 0.8566249 | 0.0009805345 |

Fixed historical feature 3256 (no reselection), PS00134 cross-reference discrimination:

| sample | feature_id | annotation | n_labeled | n_positive | n_negative | auroc | auprc | status | auroc_ci_low | auroc_ci_high | n_valid_bootstrap | seed | resampling_unit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_A | 3256 | has_ps00134 | 128 | 20 | 108 | 0.9972222 | 0.9836435 | descriptive | 0.9897804 | 1 | 500 | 42 | sequence = recorded homology cluster |
| train_B | 3256 | has_ps00134 | 128 | 12 | 116 | 0.9827586 | 0.7080729 | descriptive | 0.9572436 | 1 | 500 | 42 | sequence = recorded homology cluster |
| test_A | 3256 | has_ps00134 | 128 | 13 | 115 | 0.993311 | 0.9353299 | descriptive | 0.9807006 | 1 | 500 | 42 | sequence = recorded homology cluster |
| test_B | 3256 | has_ps00134 | 128 | 10 | 118 | 0.9983051 | 0.9833333 | descriptive | 0.992809 | 1 | 500 | 42 | sequence = recorded homology cluster |
| val_A | 3256 | has_ps00134 | 128 | 11 | 117 | 0.965812 | 0.6698854 | descriptive | 0.9334524 | 0.990678 | 500 | 42 | sequence = recorded homology cluster |

Feature prevalence/sequence prevalence are more stable than conditional magnitude
in the two independent cluster samples. The nested-prefix self-correlation
reaching 1 at its full size is tautological; the disjoint-cohort correlations are
the substantive stability evidence. Different class/annotation composition under
cluster sampling affects prevalence and AUPRC, which must not be conflated with
AUROC. All support counts are retained; annotation absence is not verified
biological negativity.

These results extend internal observational robustness. Test data had historical
global reconstruction/candidate use; validation data selected the SAE checkpoint.
Consequently Gate E is PARTIAL and no untouched external confirmation is claimed.
Feature 3256's original zero activation at recovered pattern residues, weakened
homology-aware interaction and layer-confounded causal evidence remain unchanged.
Strong sequence-level discrimination does not rescue motif localization or causality.

### Dictionary Structure and Representation Baselines

Geometry is evaluated in blocks, never an unnecessary full token-by-feature matrix.
All **8,386,560 unordered distinct pairs** contribute to each encoder/decoder
cosine histogram. Candidate activation comparisons use the top-five geometry
and top-five Jaccard neighbors of every feature, evaluated on 256 new test
clusters. Save sequence coactivation, both conditional coactivation directions,
Jaccard, activation correlation and active-sequence support. Constant/zero-support
correlations and conditional probabilities remain undefined.

| representation | n_directions | ambient_dimension | entropy_effective_rank | participation_ratio | numerical_rank |
| --- | --- | --- | --- | --- | --- |
| decoder_normalized_directions | 4096 | 384 | 321.3783 | 287.629 | 384 |
| encoder_normalized_directions | 4096 | 384 | 293.5784 | 115.7618 | 384 |

A graph edge requires decoder cosine >=0.8, activation correlation >=0.5,
and >=10 active sequences for both directions. **0 groups** meet these
prespecified conditions. An empty candidate group table is a result, not proof
that the dictionary has no redundancy. Geometry, activation overlap and semantic
identity remain separate; splitting, absorption and polysemanticity were not
established. Linear rank <=384 for 4,096 directions is an ambient-space bound.

**Conventional pilots.** PCA32/PCA128 and a random orthogonal 32-direction baseline
use training-only normalization/centering and fixed seed. The initial covariance
fit uses 256 training clusters and **residue-only** states; all-CLM reconstruction
therefore includes special-token inputs outside that PCA fit scope, unlike SAE
training. Those pilot numbers are saved, but not used to claim matched-capacity
or matched-fit superiority. A supplementary all-CLM fit on exactly the same
training sequence IDs was attempted; its behavioral evaluation stopped on the
strict repeatability gate described below. No incomplete supplementary metrics
were fabricated for a figure.

The separate benign family-proxy linear-probe pilot compares native dimensions,
PCA32/PCA128, random32 and SAE4096, using residue means. Fit scalers and L2 logistic
probes only on 64 training clusters (C=1, no tuning), and evaluate 39 test clusters.
The binary label is an explicit ribosomal entry-name proxy versus other
housekeeping references, not an experimental biochemical annotation. One test
sequence per cluster permits sequence/cluster bootstrap of AUROC.

| representation | dimensions | n_train_sequences_clusters | n_test_sequences_clusters | n_positive_train | n_positive_test | test_auroc | test_auroc_ci_low | test_auroc_ci_high | test_accuracy | test_token_nonzero_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native_384 | 384 | 64 | 39 | 39 | 18 | 1 | 1 | 1 | 0.974359 | 1 |
| pca_32 | 32 | 64 | 39 | 39 | 18 | 1 | 1 | 1 | 1 | 1 |
| pca_128 | 128 | 64 | 39 | 39 | 18 | 0.9973545 | 0.9842084 | 1 | 0.974359 | 1 |
| random_32 | 32 | 64 | 39 | 39 | 18 | 0.9814815 | 0.9251303 | 1 | 0.9230769 | 1 |
| sae_4096 | 4096 | 64 | 39 | 39 | 18 | 1 | 1 | 1 | 0.974359 | 0.0078125 |

Native, PCA32 and SAE reach AUROC 1.0 on this easy proxy; this is a ceiling-limited
pilot and no SAE-specific advantage is established. Widths/capacities differ.
Sparsity is the fraction |coefficient|>1e-8 across residue coefficients; SAE is
about 32/4096 while conventional representations are dense under this definition.
CPU transform/probe runtimes are saved, with native measured as a no-transform
reference, excluding disk I/O. They are pilot cost measurements, not optimized
throughput benchmarks. Probe weights/scalers and their exact cohort labels are
saved for replay.

### Scientific Validation Gates

| gate | status | criterion | evidence |
| --- | --- | --- | --- |
| A — Training activation/hook equivalence | PASS | exact live tuple/block-boundary equality; cache relative L2<=.01, cosine>=.999, max diff/max hidden<=.02 | 858 boundary checks and 15 insertion checks exact; all 39 cache comparisons pass |
| B — Identity preservation | PASS | same-run full logits max /difference/<=1e-6 | 39/39 reference identities exact: max /delta logit/=0; NLL/KL zero. Cross-process repeatability is a separate unresolved limitation. |
| C — Corrected reconstruction fidelity | FAIL | strictly <5% mean sequence relative NLL degradation; numeric metrics reported separately | 38.9131% [95% CI 26.0483, 53.6809]; raw NMSE 0.054212, EV 0.914753; no original numerical cutoff recovered |
| D — Signed scoring correctness | PASS | analytic signs/identity, masks, unequal batches, independent reference, benign forward and aggregation checks | 15/15 saved checks pass; regression suite also covers masked sentinel labels |
| E — Independent observational validation | PARTIAL | genuinely held-out observations and group-aware uncertainty without discovery leakage | 640 new cluster-disjoint sequences; test selection excludes prior atlas/causal/benchmark clusters. Test partition previously used globally; validation used for SAE selection; no external independent confirmation. |
| F — Causal promotion | BLOCKED | must remain blocked by scope; software validity is insufficient | No protease-specific nonzero steering, generation, functional optimization or candidate promotion. |

### Figures Generated

Eight figure sets, each PDF/SVG/300-DPI PNG, use real saved outputs. Each has
scientific purpose, input sources, plotting script/command, interpretation and
limitations in `figures/20261209/sprint2/figure_manifest.csv`. Independent plotting
tables are in its `plot_data/` directory. White backgrounds, colorblind-accessible
colors, axis units, panel lettering and sequence/cluster uncertainty are explicit.
Schematic numbers are token positions, not vocabulary IDs. Distribution/neighbor
selection and pilot limitations are labeled. No signed biological steering figure
or missing matched-fit baseline was invented.

| figure_title | output_paths | interpretation | limitations |
| --- | --- | --- | --- |
| Hidden-state indexing and validation | figures/20261209/sprint2/figure1_hidden_state_mapping.pdf;figures/20261209/sprint2/figure1_hidden_state_mapping.svg;figures/20261209/sprint2/figure1_hidden_state_mapping.png | Tuple 6 is post block 5, pre block 6; final tuple is normalized. | Cache tolerance accounts for fp16/bf16 differences; no assertion of bitwise cache equality. |
| Corrected reconstruction fidelity | figures/20261209/sprint2/figure2_corrected_reconstruction_fidelity.pdf;figures/20261209/sprint2/figure2_corrected_reconstruction_fidelity.svg;figures/20261209/sprint2/figure2_corrected_reconstruction_fidelity.png | Full reconstruction fails the fixed <5% target. | 95% whole-sequence/cluster percentile CIs. Raw metrics differ from normalized checkpoint validation. Historical 7,963-sequence results are contextual, not paired. |
| Residual interpolation and controls | figures/20261209/sprint2/figure3_residual_interpolation_controls.pdf;figures/20261209/sprint2/figure3_residual_interpolation_controls.svg;figures/20261209/sprint2/figure3_residual_interpolation_controls.png | Residual restoration recovers predictions; native residual direction is more disruptive than these controls. | One fixed seed/direction realization per sequence; no claim that controls exhaust generic perturbations. Shaded bands resample complete sequences. |
| Reconstruction residual characterization | figures/20261209/sprint2/figure4_residual_characterization.pdf;figures/20261209/sprint2/figure4_residual_characterization.svg;figures/20261209/sprint2/figure4_residual_characterization.png | Residuals are heterogeneous and high dimensional; sequence error correlates with behavioral disruption. | Token histograms have no iid-token inference. Covariance uses pre-insertion fp32 residual; actual representation metrics use bf16 inserted states. Correlations are descriptive. |
| Signed scoring validation | figures/20261209/sprint2/figure5_signed_scoring_validation.pdf;figures/20261209/sprint2/figure5_signed_scoring_validation.svg;figures/20261209/sprint2/figure5_signed_scoring_validation.png | Analytic, independent reference, and benign reconstruction checks pass. | Synthetic values illustrate metric semantics, not biological control. Legacy same-position comparison intentionally scores a different target. |
| Feature atlas stability | figures/20261209/sprint2/figure6_atlas_stability.pdf;figures/20261209/sprint2/figure6_atlas_stability.svg;figures/20261209/sprint2/figure6_atlas_stability.png | Measures stability across cluster-disjoint cohorts without reselection of the historical feature. | Nested prefixes are dependent; test partition had historical use, validation split used for SAE selection; absent cross-references are not verified biological negatives. |
| Dictionary structure | figures/20261209/sprint2/figure7_dictionary_structure.pdf;figures/20261209/sprint2/figure7_dictionary_structure.svg;figures/20261209/sprint2/figure7_dictionary_structure.png | Geometry and coactivation nominate hypotheses; effective rank is a linear property. | Candidate neighbor distributions are selected, not all-pair activation distributions. Similarity does not establish redundancy, splitting, absorption or polysemanticity. |
| SAE versus conventional baseline pilots | figures/20261209/sprint2/figure8_representation_baselines.pdf;figures/20261209/sprint2/figure8_representation_baselines.svg;figures/20261209/sprint2/figure8_representation_baselines.png | Simple representations also solve this easy proxy task; numerical and behavioral reconstruction need separate evaluation. | Small 64-train/39-test family proxy; no biochemical task. Initial PCA fit uses residue-only training states while SAE training includes special tokens; matched-scope supplement stopped at a cross-process repeatability gate. CPU timings are pilot measurements only. |

### Code Changes

New scientific modules:
- `analysis/representation_validation.py`: actual embedding/block/final-normalization
  boundary capture, mapping and quantitative equivalence.
- `analysis/fidelity_metrics.py`: residue-only representation/next-token behavior,
  cancellation-visible signed summaries, norm-matched controls.
- `scripts/corrected_fidelity_benchmark.py`: gated correct-layer benchmark,
  train-only linear baselines and sequence/cluster uncertainty.
- `analysis/reconstruction_residuals.py`: residual concentration, aligned positional,
  covariance and numerical/behavioral association diagnostics.
- `analysis/scoring_validation.py`: analytic/NumPy/benign validation artifacts.
- `analysis/atlas_stability.py`: cluster-disjoint cohorts, nested estimates,
  entropy/variance/quantiles and fixed-feature uncertainty.
- `analysis/dictionary_structure.py`: blockwise geometric/activity diagnostics,
  effective dimension and conservative candidate groups.
- `analysis/representation_baselines.py`: benign train-only probe/scaling pilot.
- `analysis/architecture_decision.py`: future evidence matrix; starts no training.
- `analysis/warning_audit.py`: reproduce/diagnose prior covariance warnings and
  check actual canonical covariance diagonals.
- `scripts/matched_linear_reconstruction.py`: incomplete supplementary matched-fit
  control with explicit stopping on failed baseline repeatability.
- `analysis/sprint2_figures.py` and `analysis/sprint2_report.py`: reproducible figures,
  append-only report, gates and manifests.

Modified pathways:
- `analysis/autoregressive_metrics.py`: masked sentinel labels are excluded safely;
  invalid unmasked labels still fail.
- `analysis/feature_atlas.py`: factor the same tested cached-residue encoding
  operation for reuse; old sample reproduces exactly.
- `scripts/evaluate_reconstruction.py`: explicitly retain the checkpoint's trusted
  `weights_only=False` deserialization behavior, without changing math/checkpoint.
- `tests/test_corrected_fidelity.py`, `tests/test_atlas_stability.py`: new numerical,
  boundary, mask, sampling, control, entropy, rank, fit-scope and aggregation regressions.
- `tests/test_confirmatory_causal_statistics.py`: give the synthetic fixture balanced
  sequence-specific dose slopes so known beta stays 0.7 but clustered uncertainty
  is nondegenerate and tested finite; production confirmatory implementation unchanged.
- `README.md`: current corrected findings, scopes, limitations and commands.

No upstream `progen3/` modification or SAE checkpoint write occurred.

### Tests and Reproducibility

Before: **60 passed, 3 warnings in 8.82s**. After: **72 passed, 2 warnings in 8.56s**.


Focused suites passed before the benchmark and atlas smoke/expansion. Regressions
cover actual module mapping/cleanup, exact identity, bias/normalization separation
through inherited tests, control norms, next-token signs/independent reference,
BOS/EOS/padding/sentinel masks, batch indexing, cancellation, constant/undefined
feature metrics, cluster selection with noncontiguous IDs, numerical rank,
training token-fit scopes and sequence versus token aggregate formulas.

Warnings were investigated rather than hidden:

| source | warning | min_covariance_diagonal | classification | action |
| --- | --- | --- | --- | --- |
| noiseless synthetic clustered OLS fixture | invalid sqrt(covariance diagonal) | -6.317046e-21 | degenerate slope uncertainty; roundoff-sized negative variance | Do not interpret its uncertainty. Add balanced deterministic sequence slope variation to the regression fixture; preserve known interaction coefficient. |
| canonical feature 1644 | covariance verification | 2.255419e-05 | finite positive diagonal | Historical numerical statistics unchanged; layer/metric limitations remain. |
| canonical feature 2942 | covariance verification | 5.059128e-05 | finite positive diagonal | Historical numerical statistics unchanged; layer/metric limitations remain. |
| canonical feature 3256 | covariance verification | 1.984635e-05 | finite positive diagonal | Historical numerical statistics unchanged; layer/metric limitations remain. |
| upstream flash_attn.ops.triton.layer_norm | torch.cuda.amp.custom_fwd deprecated | NA | API deprecation; current runtime still works, future compatibility risk | Leave visible; no upstream submodule or package change. Identity/control tests verify current numerical path. |
| upstream flash_attn.ops.triton.layer_norm | torch.cuda.amp.custom_bwd deprecated | NA | API deprecation; current runtime still works, future compatibility risk | Leave visible; no upstream submodule or package change. Identity/control tests verify current numerical path. |
| legacy checkpoint loader | implicit torch.load weights_only default | NA | future API default change | Existing trusted local checkpoint format requires optimizer/config metadata; make weights_only=False explicit, no checkpoint content change. |

The prior synthetic warning arises from a tiny negative clustered covariance
diagonal (about −6.3e-21) in a fixture with identical within-cohort dose slopes;
its slope uncertainty was degenerate. The revised fixture preserves beta=0.7
and adds deterministic balanced between-sequence slope variation, asserting finite
positive SE and a CI covering the coefficient. Canonical covariance diagonals
are finite and positive; no historical inference was rewritten. Two upstream
flash-attention AMP deprecation warnings remain visible and are future API
compatibility issues. A checkpoint-loader future-default warning was addressed
by explicitly specifying its existing behavior; no package/submodule changes.

Interpreter is the existing CUDA-enabled `sae` environment, Python 3.10.20,
PyTorch 2.5.1+cu124 / CUDA 12.4, one logical L40S exposed through
CUDA_VISIBLE_DEVICES=7. Full versions/revision are saved in `environment.json`.
Seeds are 42 except derived control seeds documented in protocol; PCA/random
fits use training only. Primary benchmark runtime was about 24.6 seconds wall
and ~1.94 GB host peak RSS; staged atlas about 204 seconds wall and ~1.42 GB
host peak RSS (see `/usr/bin/time -v` logs). GPU peak allocation is separately
recorded in benchmark metadata. No large GPU jobs ran concurrently.

`commands.txt` records actual commands, including failed support and repeatability
attempts. `input_manifest.csv` records dataset/checkpoint/target-source hashes;
multi-GB embedding payloads were not redundantly hashed, but metadata/token
mappings and cache/live comparisons were verified. Experiment and artifact
manifests separate completed outputs from failures. New compressed arrays are
sequence summaries/linear baseline fits/probes, not newly trained SAE or backbone
weights. They were not added to Git. No dependency versions were changed.

### Blockers and Limitations

1. Full SAE replacement fails the original behavioral threshold on the actual
   trained representation. No numerical threshold was recovered, so numeric
   metrics are not turned into an unsupported PASS.
2. Reference support is 39 clusters under the fixed housekeeping filter, not
   the initially requested 64. This small cohort limits external generalization;
   prefixes identify reference families without new biochemical validation.
3. The supplementary all-CLM-fit PCA comparison failed before accepting behavioral
   results: expected baseline NLL 2.33695817 versus observed 2.33727932 on sequence
   2693, absolute difference 0.00032115, exceeding its strict 1e-6 cross-process
   check. Diagnostic replay captured the same values. The root cause of this
   small cross-process difference is **unresolved**; bf16/sparse-kernel execution
   is a hypothesis, not an established diagnosis. Do not weaken the gate silently,
   pool those runs, or mark that supplement complete. Same-run primary identity
   remains exact; no cross-process bitwise reproducibility claim is made.
4. Initial conventional reconstruction pilots have a different training token
   scope and unequal representation capacities; they cannot establish SAE superiority.
   The benign classifier task is near ceiling and cannot demonstrate mechanistic
   or biological interpretability advantages.
5. New atlas samples are recorded-cluster-disjoint but do not supply untouched
   external confirmation. Recorded clustering is not a guarantee of independence
   beyond its threshold, and label absence is not verified biological absence.
6. High cosine/coactivation, or an empty thresholded candidate-group table,
   cannot adjudicate semantic redundancy, absorption, splitting or polysemanticity.
7. No feature-specific causal promotion, biochemical validation, autoregressive
   protease generation or functional optimization was performed.

### Research Decision

Retain the frozen k=32 Top-K SAE for observational characterization and as the
reference for future comparisons. Reject the claim that it is a behaviorally
faithful full hidden-state replacement on this benchmark. This conclusion follows
from the corrected experiment, not simply from the historical indexing failure.
Residual-preserving interventions remain a distinct, separately gated question;
full reconstruction failure does not automatically invalidate their mathematics.

`architecture_evaluation_matrix.csv` lists current Top-K, alternative k, BatchTopK,
JumpReLU, Matryoshka and behavior-aware candidates, the limitations each would
investigate, and required common numerical/behavioral/sparsity/dead-feature/
interpretability/stability/redundancy/cost evidence. All alternative architectures
are NOT RUN. No architecture replacement is recommended from this single pilot;
no training sweep was started. The future decision must include simpler baselines,
matched training/evaluation conditions and external observational tasks.

### Immediate Next Steps

1. Investigate and bound the cross-process baseline discrepancy before pooling
   or directly matching separate model runs: pin model/parameter fingerprints,
   tokenizer inputs, precision and execution settings; test repeated forwards and
   available deterministic kernels. Keep the failed 1e-6 check visible. Do not
   change packages or relax tolerance without an explicit numerical justification.
2. Complete the all-CLM-fit PCA reconstruction supplement only after its repeatability
   prerequisite is satisfied, then compare capacities/fit scopes honestly. Retain
   both initial and corrected pilots as separate versions.
3. Freeze the corrected <5% benchmark and uncertainty protocol before any future
   SAE architecture training. Test behavior-aware objectives/alternative sparsities
   prospectively; include native/PCA/random references and report unfavorable outcomes.
4. Acquire genuinely untouched homology-controlled observational confirmation with
   independently validated annotations and known missingness; freeze existing
   feature hypotheses and evaluate both AUROC and prevalence-sensitive AUPRC.
5. Continue residual/feature analysis with explicit input versus output semantics.
   Any future displacement experiment must pass trained-index identity/scoring
   controls and remain within its separately authorized benign scope. Causal
   promotion remains blocked; no protease generation is the next automatic step.

### Historical Artifact Integrity

Before appending, all **159** frozen historical artifacts matched their recorded hashes. Final verification permits only this authorized report append: all prior daily-report bytes are preserved as a prefix; every other historical report/result/figure is byte-identical. `PROJECT_STATUS.md` was not edited or recreated at root. The pre-existing root deletion/report relocation remains untouched. The previous sprint's manifest continues to describe its original report size; it was not rewritten to describe this later appendix. No commits, pushes, resets, forced additions or discarded user changes.

### Artifact Manifest

- `results/20261209/sprint2/experiment_manifest.csv`: completion/status/support,
  checkpoint hashes and output roots per experiment, including failed runs.
- `results/20261209/sprint2/artifact_manifest.csv`: every new artifact/source/report
  path, byte size, SHA256 and scientific purpose; excludes its own recursive hash.
- `results/20261209/sprint2/input_manifest.csv`: explicit source inputs and hashes.
- `results/20261209/sprint2/scientific_validation_gates.csv`: gates A–F and evidence.
- `results/20261209/sprint2/historical_integrity_before.json` and
  `historical_integrity_after.csv`: preservation and authorized append verification.
- `benchmark/`, `benchmark_smoke/`: live equivalence, conditions, representation/
  behavioral/residual data, bootstrap, linear fits, protocols and runtime.
- `scoring/`: validation table, metric definitions and synthetic position examples.
- `atlas_reproduction/`, `atlas_reproduction_verification.csv`: original sample replay.
- `atlas_stability_smoke/`, `atlas_stability/`: staged cohorts, all-feature metrics,
  prefix/stability/entropy outputs, associations, fixed-feature cluster uncertainty.
- `dictionary/`: geometry histograms, neighbor/coactivation/correlation/support,
  norms/rank/eigenspectrum and empty candidate-group outputs.
- `baseline_pilot/`: train/test cohorts/labels, representation probe/scaler fits,
  test predictions, held-out metrics, sparsity and CPU pilot timings.
- `linear_reconstruction_matched_fit/`: incomplete supplementary fit and precise
  repeatability failure JSON; its logs are stored separately at the Sprint 2 root.
- Architecture matrix/decision, warning audit, environment, command and test logs.
- `figures/20261209/sprint2/`: eight figure sets / 24 exports, independent plot tables,
  and a complete figure manifest.

Scientific reporting was required and completed by appending this Sprint 2
section. Historical `project_reports/PROJECT_STATUS.md` remains unchanged.
