"""Append the Sprint 2 section, manifests and explicit gate/integrity records."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd
from experiments.behavioral_fidelity.baseline_fidelity_report import table

ROOT = Path('results/20261209/sprint2')
FIGURES = Path('figures/20261209/sprint2')
REPORT = Path('project_reports/PROJECT_UPDATE_120926.md')
TITLE = '## Sprint 2 — Corrected Behavioral Fidelity and Representation Validation'
SOURCES = [
    'analysis/representation_validation.py', 'analysis/fidelity_metrics.py', 'scripts/corrected_fidelity_benchmark.py',
    'analysis/autoregressive_metrics.py', 'analysis/feature_atlas.py', 'analysis/atlas_stability.py',
    'analysis/scoring_validation.py', 'analysis/reconstruction_residuals.py', 'analysis/dictionary_structure.py',
    'analysis/representation_baselines.py', 'analysis/architecture_decision.py', 'analysis/warning_audit.py',
    'scripts/matched_linear_reconstruction.py', 'scripts/evaluate_reconstruction.py', 'analysis/sprint2_figures.py',
    'analysis/sprint2_report.py', 'tests/test_corrected_fidelity.py', 'tests/test_atlas_stability.py',
    'tests/test_confirmatory_causal_statistics.py', 'README.md',
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def historical_integrity():
    before = json.loads((ROOT/'historical_integrity_before.json').read_text())
    records = []
    for name, old in before.items():
        path = Path(name)
        if not path.exists(): raise RuntimeError(f'Historical artifact missing: {name}')
        contents = path.read_bytes()
        if path == REPORT:
            prefix = hashlib.sha256(contents[:old['bytes']]).hexdigest()
            passed = prefix == old['sha256']
            status = 'APPEND_ONLY_PREFIX_PRESERVED' if len(contents)>old['bytes'] else 'UNCHANGED'
        else:
            passed = digest(path) == old['sha256']; status = 'UNCHANGED'
        records.append({'path':name,'bytes_before':old['bytes'],'bytes_after':len(contents),
                        'sha256_before':old['sha256'],'sha256_after':digest(path),'passed':passed,'status':status})
    frame = pd.DataFrame(records)
    if not frame.passed.all(): raise RuntimeError('Historical integrity failure')
    frame.to_csv(ROOT/'historical_integrity_after.csv',index=False)
    return frame


def purpose(path):
    name = str(path)
    if 'benchmark_smoke' in name: return 'Pre-scaling two-reference benchmark smoke output'
    if 'benchmark/' in name: return 'Correct-layer paired reconstruction/control and residual evidence'
    if 'linear_reconstruction_matched_fit' in name: return 'Incomplete supplementary control; strict repeatability gate failed'
    if 'atlas_reproduction' in name: return 'Original-sample atlas reproduction and verification'
    if 'atlas_stability' in name: return 'Cluster-disjoint observational atlas stability and sample-size evidence'
    if 'dictionary' in name: return 'Dictionary geometry/activity diagnostics, not semantic validation'
    if 'baseline_pilot' in name: return 'Training-only benign family-proxy representation pilot'
    if 'scoring' in name: return 'Analytic/benign signed-scoring validation and definitions'
    if name.startswith('figures/'): return 'Publication figure, independently saved plotting data, or figure manifest'
    if name.startswith(('analysis/','scripts/','tests/')): return 'Executable source or regression test'
    if path == REPORT: return 'Cumulative daily report with append-only Sprint 2 section'
    if 'integrity' in name or 'prior_report' in name: return 'Historical preservation evidence'
    return 'Experiment metadata, commands, logs, architecture decisions or documentation'


def write_artifact_manifest():
    paths = set([Path(p) for p in SOURCES] + [REPORT] + [p for p in ROOT.rglob('*') if p.is_file()] +
                [p for p in FIGURES.rglob('*') if p.is_file()])
    rows = [{'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p),'scientific_purpose':purpose(p)}
            for p in sorted(paths) if p.is_file() and p != ROOT/'artifact_manifest.csv']
    pd.DataFrame(rows).to_csv(ROOT/'artifact_manifest.csv',index=False)
    return len(rows)


def main():
    if TITLE in REPORT.read_text():
        raise RuntimeError('Sprint 2 final section already exists; append a separately labeled follow-up instead')
    integrity = historical_integrity()
    benchmark = ROOT/'benchmark'
    aggregate = pd.read_csv(benchmark/'aggregate_metrics.csv')
    primary = aggregate.loc[aggregate.weighting=='sequence']; sae = primary.loc[primary.condition=='sae'].iloc[0]
    sequence = pd.read_csv(benchmark/'sequence_metrics.csv'); native_sequences=sequence.loc[sequence.condition=='sae']
    identity = sequence.loc[sequence.condition=='identity']
    metadata = json.loads((benchmark/'run_metadata.json').read_text())
    cache = pd.read_csv(benchmark/'cache_equivalence.csv')
    boundaries = pd.read_csv(benchmark/'boundary_equivalence.csv'); insertions=pd.read_csv(benchmark/'insertion_equivalence.csv')
    score = pd.read_csv(ROOT/'scoring/scoring_validation.csv')
    atlas = json.loads((ROOT/'atlas_stability/metadata.json').read_text())
    stability=pd.read_csv(ROOT/'atlas_stability/feature_rank_stability.csv')
    fixed=pd.read_csv(ROOT/'atlas_stability/fixed_feature_cluster_uncertainty.csv')
    rank=pd.read_csv(ROOT/'dictionary/effective_rank.csv')
    groups=pd.read_csv(ROOT/'dictionary/candidate_feature_groups.csv')
    probe=pd.read_csv(ROOT/'baseline_pilot/representation_pilot.csv')
    figures=pd.read_csv(FIGURES/'figure_manifest.csv')
    correlation=pd.read_csv(benchmark/'residual_behavior_correlations.csv')
    warnings=pd.read_csv(ROOT/'warning_audit.csv')
    failure=json.loads((ROOT/'linear_reconstruction_matched_fit/repeatability_failure.json').read_text())
    reproduction=pd.read_csv(ROOT/'atlas_reproduction_verification.csv')
    gates = pd.DataFrame([
        {'gate':'A — Training activation/hook equivalence','status':'PASS',
         'criterion':'exact live tuple/block-boundary equality; cache relative L2<=.01, cosine>=.999, max diff/max hidden<=.02',
         'evidence':f'{len(boundaries)} boundary checks and {len(insertions)} insertion checks exact; all {len(cache)} cache comparisons pass'},
        {'gate':'B — Identity preservation','status':'PASS','criterion':'same-run full logits max |difference|<=1e-6',
         'evidence':f'39/39 reference identities exact: max |delta logit|={identity.full_max_abs_logit_difference.max():.1g}; NLL/KL zero. Cross-process repeatability is a separate unresolved limitation.'},
        {'gate':'C — Corrected reconstruction fidelity','status':'FAIL','criterion':'strictly <5% mean sequence relative NLL degradation; numeric metrics reported separately',
         'evidence':f'{sae.relative_nll_degradation_pct:.4f}% [95% CI {sae.relative_nll_degradation_pct_ci_low:.4f}, {sae.relative_nll_degradation_pct_ci_high:.4f}]; raw NMSE {sae.nmse:.6f}, EV {sae.explained_variance:.6f}; no original numerical cutoff recovered'},
        {'gate':'D — Signed scoring correctness','status':'PASS','criterion':'analytic signs/identity, masks, unequal batches, independent reference, benign forward and aggregation checks',
         'evidence':f'{len(score)}/{len(score)} saved checks pass; regression suite also covers masked sentinel labels'},
        {'gate':'E — Independent observational validation','status':'PARTIAL','criterion':'genuinely held-out observations and group-aware uncertainty without discovery leakage',
         'evidence':'640 new cluster-disjoint sequences; test selection excludes prior atlas/causal/benchmark clusters. Test partition previously used globally; validation used for SAE selection; no external independent confirmation.'},
        {'gate':'F — Causal promotion','status':'BLOCKED','criterion':'must remain blocked by scope; software validity is insufficient',
         'evidence':'No protease-specific nonzero steering, generation, functional optimization or candidate promotion.'},
    ])
    assert boundaries.passed.all() and insertions.passed.all() and cache.passed.all()
    assert score.status.eq('PASS').all()
    gates.to_csv(ROOT/'scientific_validation_gates.csv',index=False)
    experiments = pd.DataFrame([
        ['Pre-implementation regression','COMPLETE',60,0,'pytest_before.log','60 passed, 3 warnings'],
        ['Correct-layer benchmark smoke','COMPLETE',2,2,'benchmark_smoke/','All mapping/identity/schema prerequisites passed'],
        ['Requested 64-cluster benchmark','BLOCKED',0,0,'benchmark.log','Fixed housekeeping filter supports only 39 clusters; failed before inference'],
        ['Correct-layer supported benchmark','COMPLETE',39,39,'benchmark/','Scientific behavioral target FAIL; no replacement sequences'],
        ['Residual diagnosis','COMPLETE',39,39,'benchmark/residual_*','Sequence/bootstrap and descriptively aligned next-residue error analysis'],
        ['Signed scoring validation','COMPLETE',39,39,'scoring/','15 analytic/reference/benign checks PASS'],
        ['Original atlas reproduction','COMPLETE',256,240,'atlas_reproduction/','8192 feature/split rows reproduce exactly; original 125 train + 115 test clusters'],
        ['Staged atlas smoke','COMPLETE',20,20,'atlas_stability_smoke/','Five four-cluster cohorts'],
        ['Staged atlas expansion','COMPLETE',640,640,'atlas_stability/','Observational, not external independent confirmation'],
        ['Dictionary diagnostics','COMPLETE',256,256,'dictionary/','All unordered geometry pairs; supported neighbor activation diagnostics; no qualifying groups'],
        ['Benign representation/probe pilot','COMPLETE',103,103,'baseline_pilot/','64 train + 39 test clusters; easy family proxy; no superiority claim'],
        ['Matched-training-token PCA supplement','INCONCLUSIVE',0,0,'linear_reconstruction_matched_fit/','Fit completed, behavioral evaluation stopped on cross-process baseline NLL discrepancy'],
        ['Architecture decision framework','COMPLETE',0,0,'architecture_evaluation_matrix.csv','No new SAE training'],
        ['Post-implementation regression','COMPLETE',72,0,'pytest_after.log','72 passed, 2 upstream deprecations'],
    ],columns=['experiment','status','n_sequences_or_tests','n_clusters','output','interpretation'])
    experiments['seed']=42; experiments['checkpoint']=metadata['checkpoint']; experiments['checkpoint_sha256']=metadata['checkpoint_sha256']
    experiments.to_csv(ROOT/'experiment_manifest.csv',index=False)
    inputs=[]
    for path in [Path(metadata['checkpoint']), Path('repo_layout.txt')]+list(Path('data/processed/s1a70').glob('s1a70_*.csv')):
        inputs.append({'path':str(path),'bytes':path.stat().st_size,'sha256':digest(path)})
    for split in ['train','val','test']:
        path=Path(f'data/embeddings/s1a70_{split}_layer6_raw.pt')
        inputs.append({'path':str(path),'bytes':path.stat().st_size,'sha256':'not rehashed multi-GB cache; actual token mappings/metadata checked'})
    pd.DataFrame(inputs).to_csv(ROOT/'input_manifest.csv',index=False)
    reconstruction = primary.loc[primary.condition.isin(['baseline','identity','sae','sae_residue_only']),
        ['condition','n_sequences','n_residue_targets','base_nll','patched_nll','delta_nll','relative_nll_degradation_pct',
         'relative_nll_degradation_pct_ci_low','relative_nll_degradation_pct_ci_high','relative_of_aggregate_nll_pct']]
    representation = primary.loc[primary.condition=='sae',
        ['mse','nmse','explained_variance','reconstruction_cosine','mean_error_norm' if 'mean_error_norm' in primary else 'relative_error_l2']].copy()
    representation['mean_error_norm']=native_sequences.mean_error_norm.mean()
    representation['mean_hidden_norm']=native_sequences.mean_hidden_norm.mean()
    representation['relative_error_l2']=native_sequences.relative_error_l2.mean()
    behavior=primary.loc[primary.condition=='sae',['kl_base_to_patched','top1_agreement','topk_set_overlap','entropy_difference',
        'base_perplexity_from_aggregate_nll','patched_perplexity_from_aggregate_nll']]
    curves=primary.loc[primary.condition.isin(['sae','residual_interpolation','gaussian_error_control','rotated_residual_control']),
        ['condition','restored_residual_fraction','delta_nll','relative_nll_degradation_pct','relative_nll_degradation_pct_ci_low',
         'relative_nll_degradation_pct_ci_high','kl_base_to_patched']]
    historical=pd.read_csv('results/reconstruction_evaluation.csv')
    context=pd.DataFrame([
        {'scope':'historical, tuple index 7; mixed test cohort; legacy special targets included','n_sequences':len(historical),
         'base_nll':historical.base_nll.mean(),'patched_nll':historical.patched_nll.mean(),'delta_nll':historical.delta_nll.mean(),
         'mean_sequence_relative_pct':historical.relative_nll_degradation_pct.mean()},
        {'scope':'new, tuple index 6; housekeeping cohort; residue targets only','n_sequences':39,
         'base_nll':sae.base_nll,'patched_nll':sae.patched_nll,'delta_nll':sae.delta_nll,
         'mean_sequence_relative_pct':sae.relative_nll_degradation_pct}])
    concentration=pd.read_csv(benchmark/'residual_error_concentration.csv').groupby('top_position_fraction',as_index=False).fraction_total_squared_error.mean()
    after_summary=[line for line in (ROOT/'pytest_after.log').read_text().splitlines() if 'passed' in line][-1]
    before_summary=[line for line in (ROOT/'pytest_before.log').read_text().splitlines() if 'passed' in line][-1]
    section=f'''

---

{TITLE}

### Sprint 2 Executive Summary

Completed the supported correct-layer reconstruction experiment and methodological
validation. **Gate C fails:** full SAE replacement gives mean sequence relative
NLL degradation **{sae.relative_nll_degradation_pct:.4f}%** (95% whole-sequence / recorded
homology-cluster bootstrap CI [{sae.relative_nll_degradation_pct_ci_low:.4f},
{sae.relative_nll_degradation_pct_ci_high:.4f}]) against the fixed **<5%** target.
Mean NLL rises from {sae.base_nll:.6f} to {sae.patched_nll:.6f} nats/residue.
Numerical metrics at the correct representation are raw NMSE {sae.nmse:.6f},
raw EV {sae.explained_variance:.6f}, and mean cosine {sae.reconstruction_cosine:.6f}.
These are measurements, not an invented numerical pass criterion.

Gates A/B/D pass: the actual insertion boundary is verified, same-run identity
is exact on all 39 references, and all {len(score)} signed-scoring checks pass.
The atlas was reproduced exactly and expanded to 640 new sequences from 640
clusters, with 168,771 residue observations. Gate E is PARTIAL; these are new
cluster-disjoint internal observations, not untouched external confirmation.
Gate F remains BLOCKED. Eight figure sets and machine-readable evidence/manifests
were produced. Current SAE is retained as a frozen observational/reference model,
not a behaviorally faithful full-state replacement. No new SAE training,
protease-specific nonzero steering, generation or functional optimization ran.

A supplementary matched-fit PCA reconstruction run stopped on a strict
cross-process unmodified-baseline NLL discrepancy of {failure['absolute_difference']:.9f}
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

`analysis.fidelity.representation_validation.capture_boundaries` records embedding sums,
block inputs/outputs and final-normalization boundaries without altering the
forward return. Every hook is removed on exit, including exceptional exits.
The reconstruction is inserted through the existing tested explicit-index API;
a downstream block-6 pre-hook independently verifies the actual inserted tensor.
A total of **{len(boundaries)}** live boundary comparisons and **{len(insertions)}**
first-reference condition insertion checks have max/mean absolute difference 0.
All 39 reference cache comparisons pass the predeclared fp16/bf16 tolerances.
Shape, dtype, eval state, max/mean absolute error, relative L2/MSE and cosine are
saved per comparison. Model is eval, backbone bf16, SAE and metric calculations
fp32, no cache during model forwards. Backbone revision is pinned to
`{metadata['model_revision']}`; checkpoint SHA256 is
`{metadata['checkpoint_sha256']}`.

Cache/live relative L2 range: {cache.relative_l2_error.min():.7f} to
{cache.relative_l2_error.max():.7f}; minimum mean cosine
{cache.mean_cosine.min():.7f}. Live location equality is exact, while the cache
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

'''
    section+=table(reconstruction)
    section+='\nRepresentation metrics (sequence means, residue input positions only):\n\n'+table(representation)
    section+='\nBehavioral metrics (fixed next-residue targets):\n\n'+table(behavior)
    section+='''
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

'''
    section+=table(context)
    section+='''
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

'''
    section+=table(curves)
    section+=f'''
At 75% residual restoration, mean relative degradation is
{primary.loc[(primary.condition=='residual_interpolation') & (primary.restored_residual_fraction==.75),'relative_nll_degradation_pct'].iloc[0]:.5f}%.
This is not a pass for full SAE replacement: it explicitly restores native information.
Mean raw reconstruction relative L2 error is {native_sequences.relative_error_l2.mean():.6f};
the residual is about 23% of hidden-state L2 norm, not an arbitrarily “tiny” vector.
Raw residual covariance entropy effective dimension is
{metadata['residual_covariance_effective_rank']:.3f}/384; it is broad rather than
established low dimensional structure. Covariance uses fp32 pre-insertion residuals;
actual representation metrics use the bf16 inserted state.

Largest-error-position concentration (mean across sequences; ceiling-rounded
position counts are saved):

'''
    section+=table(concentration)
    section+='\nDescriptive correlation evidence:\n\n'+table(correlation)
    section+='''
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

'''
    section+=table(score)
    section+='''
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

'''
    section+=table(stability)
    section+='\nFixed historical feature 3256 (no reselection), PS00134 cross-reference discrimination:\n\n'+table(fixed.loc[fixed.feature_id==3256])
    section+='''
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

'''
    section+=table(rank)
    section+=f'''
A graph edge requires decoder cosine >=0.8, activation correlation >=0.5,
and >=10 active sequences for both directions. **{len(groups)} groups** meet these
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

'''
    section+=table(probe[['representation','dimensions','n_train_sequences_clusters','n_test_sequences_clusters','n_positive_train','n_positive_test',
        'test_auroc','test_auroc_ci_low','test_auroc_ci_high','test_accuracy','test_token_nonzero_fraction']])
    section+='''
Native, PCA32 and SAE reach AUROC 1.0 on this easy proxy; this is a ceiling-limited
pilot and no SAE-specific advantage is established. Widths/capacities differ.
Sparsity is the fraction |coefficient|>1e-8 across residue coefficients; SAE is
about 32/4096 while conventional representations are dense under this definition.
CPU transform/probe runtimes are saved, with native measured as a no-transform
reference, excluding disk I/O. They are pilot cost measurements, not optimized
throughput benchmarks. Probe weights/scalers and their exact cohort labels are
saved for replay.

### Scientific Validation Gates

'''
    section+=table(gates)
    section+='''
### Figures Generated

Eight figure sets, each PDF/SVG/300-DPI PNG, use real saved outputs. Each has
scientific purpose, input sources, plotting script/command, interpretation and
limitations in `figures/20261209/sprint2/figure_manifest.csv`. Independent plotting
tables are in its `plot_data/` directory. White backgrounds, colorblind-accessible
colors, axis units, panel lettering and sequence/cluster uncertainty are explicit.
Schematic numbers are token positions, not vocabulary IDs. Distribution/neighbor
selection and pilot limitations are labeled. No signed biological steering figure
or missing matched-fit baseline was invented.

'''
    section+=table(figures[['figure_title','output_paths','interpretation','limitations']])
    section+='''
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

'''
    section+=f'Before: **{before_summary}**. After: **{after_summary}**.\n\n'
    section+='''
Focused suites passed before the benchmark and atlas smoke/expansion. Regressions
cover actual module mapping/cleanup, exact identity, bias/normalization separation
through inherited tests, control norms, next-token signs/independent reference,
BOS/EOS/padding/sentinel masks, batch indexing, cancellation, constant/undefined
feature metrics, cluster selection with noncontiguous IDs, numerical rank,
training token-fit scopes and sequence versus token aggregate formulas.

Warnings were investigated rather than hidden:

'''
    section+=table(warnings)
    section+='''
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

'''
    section+=f"Before appending, all **{len(integrity)}** frozen historical artifacts matched their recorded hashes. Final verification permits only this authorized report append: all prior daily-report bytes are preserved as a prefix; every other historical report/result/figure is byte-identical. `PROJECT_STATUS.md` was not edited or recreated at root. The pre-existing root deletion/report relocation remains untouched. The previous sprint's manifest continues to describe its original report size; it was not rewritten to describe this later appendix. No commits, pushes, resets, forced additions or discarded user changes.\n"
    section+='''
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
'''
    with REPORT.open('a') as stream: stream.write(section)
    verified = historical_integrity()
    count = write_artifact_manifest()
    print(f'Appended Sprint 2 report; {len(verified)} historical artifacts preserved; {count} manifest entries.')

if __name__ == '__main__':
    main()
