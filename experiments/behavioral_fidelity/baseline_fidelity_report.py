"""Append a data-derived final daily record and write manifests; preserve history."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd

RESULTS=Path('results/20261209')
REPORT=Path('project_reports/PROJECT_UPDATE_120926.md')
CODE=['AGENTS.md','README.md','scripts/evaluate_reconstruction.py','tests/test_reconstruction_eval.py',
      'tests/test_sprint_validation.py','analysis/autoregressive_metrics.py','analysis/grouped_validation.py',
      'analysis/feature_atlas.py','analysis/atlas_diagnostics.py','analysis/native_cohort_validation.py',
      'analysis/layer_alignment_audit.py','analysis/sprint_audit.py','analysis/sprint_figures.py','analysis/sprint_report.py']


def table(frame):
    frame=frame.copy()
    def value(x):
        if pd.isna(x): return 'NA'
        if isinstance(x,float): return f'{x:.7g}'
        return str(x).replace('|','/').replace('\n',' ')
    return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join(
        '| '+' | '.join(value(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))+'\n'


def main():
    before=json.loads((RESULTS/'historical_integrity_before.json').read_text());after={}
    for name,old in before.items():
        p=Path(name);digest=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        after[name]={'bytes':p.stat().st_size if p.exists() else None,'sha256':digest,'unchanged':digest==old['sha256']}
    (RESULTS/'historical_integrity_after.json').write_text(json.dumps(after,indent=2))
    if not all(x['unchanged'] for x in after.values()): raise RuntimeError('Historical artifact integrity failed')
    f=pd.read_csv(RESULTS/'fidelity_summary.csv');a=pd.read_csv(RESULTS/'artifact_audit.csv')
    native=pd.read_csv(RESULTS/'native_3256_localization_summary.csv')
    scope=pd.read_csv(RESULTS/'native_3256_scope_comparison.csv')
    layer=pd.read_csv(RESULTS/'layer_alignment_audit.csv')
    homology=pd.read_csv(RESULTS/'homology_robust_sensitivity.csv')
    stats=pd.read_csv(RESULTS/'refit_statistics.csv')
    atlas=pd.read_csv(RESULTS/'atlas/feature_atlas.csv');assoc=pd.read_csv(RESULTS/'atlas/associations.csv')
    meta=json.loads((RESULTS/'atlas/metadata.json').read_text())
    env=json.loads((RESULTS/'environment.json').read_text())
    fig=pd.read_csv('figures/20261209/figure_manifest.csv')
    testlog=(RESULTS/'pytest_full.log').read_text()
    passed=[line for line in testlog.splitlines() if 'passed' in line][-1]
    manifest=[]
    for p in sorted(set([Path(x) for x in CODE]+[REPORT]+list(RESULTS.rglob('*'))+list(Path('figures/20261209').rglob('*')))):
        if p.is_file() and p.name!='artifact_manifest.csv':
            manifest.append({'path':str(p),'bytes':p.stat().st_size,'kind':'figure' if p.suffix in ['.pdf','.svg','.png'] else 'data/log/code/report'})
    pd.DataFrame(manifest).to_csv(RESULTS/'artifact_manifest.csv',index=False)
    candidates=atlas.loc[atlas.feature_id.isin([1,727,1644,2942,3256]),['split','feature_id','activation_frequency','zero_fraction','conditional_mean_activation','sequence_prevalence']]
    quantitative_association=assoc.loc[(assoc.feature_id==3256)&(assoc.annotation=='has_ps00134'),['split','n_labeled','n_positive','n_negative','auroc','auprc']]
    within=pd.read_csv(RESULTS/'atlas/within_family_proxy_associations.csv')
    strata=pd.read_csv(RESULTS/'atlas/candidate_class_strata.csv')
    text='''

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

**Methods/inputs:** `experiments.behavioral_fidelity.baseline_fidelity_audit` reads canonical reconstruction,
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

**Methods/inputs:** `analysis.interpretability.feature_atlas` memory-maps existing raw embedding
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

'''
    text+=table(f)
    text+='\n### Layer alignment on one background sequence\n\n'+table(layer)
    text+='\n### Original sequence-clustered interactions reproduced\n\n'+table(stats.loc[stats.estimable,['feature_id','n_concept_positive_sequences','n_concept_negative_sequences','beta_dose_x_concept','interaction_ci_low','interaction_ci_high','interaction_p','interaction_q']])
    text+='\n### Homology-cluster robust sensitivity (26 clusters; exploratory)\n\n'+table(homology[['feature_id','n_sequences','n_clusters','beta_dose_x_concept','ci_low','ci_high','p','q']])
    text+='\n### Native activation prevalence and magnitudes (128 sequences per split)\n\n'+table(candidates)
    text+='\n### Feature 3256 PS00134 cross-reference discrimination (sequence maxima)\n\n'+table(quantitative_association)
    text+='\n### Feature 3256 discrimination within the broad S1A class proxy\n\n'+table(within.loc[(within.feature_id==3256)&(within.annotation=='has_ps00134')])
    text+='\n### Selected-cohort native activation scopes\n\n'+table(scope)
    text+='\n### Selected-cohort input-pattern activation difference\n\n'+table(native.drop(columns='interpretation'))
    text+='\n### Machine-readable audit status counts\n\n'+table(a.verification_status.value_counts().rename_axis('status').reset_index(name='n_checks'))
    text+='''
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
`python -m experiments.behavioral_fidelity.baseline_fidelity_figures`. Independent plotting tables are in
`figures/20261209/plot_data/`. No signed biological directionality figure was
fabricated from absent data.

'''
    text+=table(fig[['figure','sources','outputs','meaning']])
    text+='''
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

'''
    text+=f'Final full suite: **{passed}**.\n\n'
    text+='''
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

'''
    text+=f"Environment: Python {env['version'].split()[0]}, torch {env['versions']['torch']}, CUDA {env['torch_cuda']}, GPU {env['device']}; {env['device_count']} visible device.\n\n"
    text+='''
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

'''
    text+=f"SHA256 before/after verification: **{len(after)} historical files checked; 0 changed**, including all pre-existing reports and scientific result artifacts/checkpoints under `results/`. No exceptions. The pre-existing root `PROJECT_STATUS.md` deletion and untracked `project_reports/` relocation were preserved. `project_reports/PROJECT_STATUS.md` was not updated, per the user's explicit immutable-history instruction. All new scientific state is recorded in today's daily file.\n"
    with REPORT.open('a') as stream: stream.write(text)
    # Refresh report size without recursive hashing or modifying report contents.
    manifest=[dict(r,bytes=Path(r['path']).stat().st_size) for r in manifest]
    pd.DataFrame(manifest).to_csv(RESULTS/'artifact_manifest.csv',index=False)
    print(f'Appended final report; {len(manifest)} artifacts in manifest; {len(after)} historical files unchanged.')

if __name__=='__main__':main()
