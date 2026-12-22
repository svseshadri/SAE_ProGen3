# AGENTS.md

## Project

This repository investigates mechanistic interpretability and inference-time
control of ProGen-3 using sparse autoencoders (SAEs).

The current scientific workflow is approximately:

ProGen-3 hidden-state extraction
→ SAE training
→ biological feature enrichment
→ reconstruction-fidelity diagnostics
→ residual analysis
→ additive causal intervention
→ concept-specific causal validation
→ autoregressive feature steering
→ biological evaluation

The objective is not merely to produce working software. Changes must preserve
the scientific meaning, reproducibility, controls, and interpretability of the
experiments.

Before modifying analysis or experiment logic, inspect
`project_reports/PROJECT_STATUS.md` and all subsequent daily updates.
`AGENTS.md` contains stable project rules; reports contain experimental state
and should not be treated as permanent methodological specifications.

## Repository structure

- `analysis/`: statistical analysis and feature interpretation.
- `scripts/`: executable reconstruction, intervention, steering, and evaluation workflows.
- `topk_sae/`: SAE implementation and related utilities.
- `tests/`: regression and scientific-invariant tests.
- `data/`: source datasets and intermediate analysis inputs.
- `results/`: generated scientific outputs and canonical result tables.
- `progen3/`: upstream ProGen-3 dependency / Git submodule.

Avoid modifying the `progen3/` submodule unless the task explicitly requires it.
Prefer implementing project-specific behavior outside the upstream dependency.

Do not accidentally commit large checkpoints, activation tensors, embedding
memmaps, caches, or temporary GPU outputs. Inspect file size and Git status
before adding generated artifacts.

## Scientific invariants

1. Do not silently alter the mathematical definition of an intervention,
   reconstruction, steering operation, normalization, biological label, or
   evaluation metric.

2. The canonical causal SAE intervention is conceptually:

       delta_z = z_steered - z
       delta_h = W_dec @ delta_z
       h_steered = h + delta_h

   Exact tensor orientation depends on the implementation.

   Preserve these semantics unless explicitly asked to investigate an
   alternative.

3. For additive steering:
   - preserve the original ProGen-3 hidden state;
   - decode only the latent displacement;
   - do not add decoder bias to a displacement;
   - do not reinsert an SAE normalization mean into a displacement;
   - do not replace the full hidden state with the SAE reconstruction.

4. Full SAE reconstruction patching is a diagnostic experiment, not the
   default steering mechanism.

       h_reconstructed = SAE(h)

   and

       h_steered = h + W_dec @ (z_steered - z)

   are scientifically different operations and must never be conflated.

5. Identity/no-op interventions must reproduce the original hidden state and
   model behavior within numerical tolerance:

       z_steered == z
       => delta_z == 0
       => delta_h == 0
       => h_steered == h

   A zero-dose/additive identity test should be treated as a required
   regression invariant.

6. Reconstruction experiments must clearly distinguish, when applicable:
   - untouched ProGen-3 baseline
   - identity patch
   - full SAE reconstruction
   - residual interpolation
   - matched random/noise controls
   - additive feature intervention

7. Never treat statistical association as causal evidence.

   Preserve the distinction among:
   - feature enrichment / detection
   - causal sensitivity
   - concept-selective causal effects
   - generative steering
   - biological/function validation

8. Preserve the distinction between biological concepts including:
   - IPR001314
   - PS00134
   - PS00135
   - both catalytic motifs
   - concept-positive vs concept-negative cohorts
   - baseline feature-active vs feature-inactive cohorts
   - matched/random controls

9. "Concept-positive" is feature-specific. For example, PS00134-positive is
   appropriate for a PS00134-matched feature and must not be silently replaced
   with generic S1A membership.

10. Global perturbation metrics such as delta NLL or KL do not by themselves
    establish biological specificity. Concept-specific claims require the
    relevant localized/context-matched analysis.

11. Do not fabricate, infer, or backfill missing measurements, annotations,
    statistical results, support counts, or dashboard values.

12. Missing biological annotation must not automatically be interpreted as a
    confirmed biological negative unless the data contract explicitly defines
    it that way.

## Statistical analysis

Prefer effect sizes and uncertainty alongside significance.

For multiple-feature hypothesis testing, preserve the defined multiple-testing
correction, normally Benjamini-Hochberg FDR.

When observations contain repeated doses from the same sequence, do not treat
rows as independent.

If a mixed-effects model:
- fails to converge,
- has singular random-effects covariance,
- places the MLE on the parameter-space boundary,
- or otherwise has an unidentified variance structure,

report the model as numerically unstable/inconclusive.

Do not interpret non-convergence as evidence for absence of a biological
effect, and do not force a more complex model to fit.

Use a simpler prespecified fallback when appropriate, such as:
- fixed-effects dose × concept interaction,
- sequence-clustered robust standard errors,
- sequence-level bootstrap,
- FDR across estimable candidate tests.

Bootstrap repeated-measures experiments by sequence, retaining all relevant
observations for each resampled sequence. Do not bootstrap individual rows as
if they were independent proteins.

Raw ratio metrics such as:

    specificity / KL
    specificity / abs(delta_NLL)

can become unstable near the no-op regime. Do not rank features solely by such
ratios without a denominator floor, matched-disturbance analysis, or another
explicitly justified procedure.

Clearly distinguish:
- exploratory evidence
- candidate-selection evidence
- descriptive causal evidence
- confirmatory statistics
- causal intervention evidence
- generative evidence
- biological validation

Do not strengthen the wording of a scientific conclusion unless the underlying
analysis supports it.

## Experimental reproducibility

- Preserve existing random seeds unless changing them is part of the experiment.
- Record important hyperparameters, model/checkpoint identifiers, feature IDs,
  intervention definitions, doses, dataset splits, and relevant software
  configuration in outputs or configs.
- Prefer deterministic cohort-selection logic where scientifically appropriate.
- Preserve support counts for sparse cohorts rather than silently filling or
  merging them.
- Do not silently substitute sequences when a requested experimental cell lacks
  sufficient support.
- Do not manually edit generated scientific result files to obtain or repair a
  scientific result.
- Regenerate outputs using the corresponding script whenever possible.
- Do not overwrite canonical/raw results unless explicitly requested.
- Prefer timestamped, versioned, or clearly named outputs for new experiments.
- Preserve sufficient provenance to determine which script/config/checkpoint
  produced each important result.

Canonical CSVs should remain machine-readable. Do not change column semantics
or units without explicitly documenting the change.

## GPU / environment

The project uses a CUDA-enabled ProGen-3 runtime.

Before a GPU experiment, verify the active Python environment rather than
assuming GPU availability from `nvidia-smi` alone.

Useful checks include:

    which python
    python --version

and:

    python - <<'PY'
    import torch
    print("torch:", torch.__version__)
    print("torch CUDA:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    print("device count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
    PY

The known working project environment has used CUDA-enabled PyTorch; do not
replace package versions casually when diagnosing an experiment.

Respect `CUDA_VISIBLE_DEVICES`. A process may correctly report one GPU when
the server contains several GPUs because only one physical device has been
exposed to that process.

Before launching an expensive job:

1. inspect the command, dataset, checkpoint, device, and output path;
2. verify imports and model loading;
3. run the smallest meaningful smoke test;
4. verify expected tensor shapes and scientific invariants;
5. verify that the output schema is correct;
6. only then run the full experiment.

Do not launch multiple large GPU jobs concurrently unless explicitly requested.

Do not rerun an expensive completed experiment merely to confirm that a file
exists when its saved output is sufficient for the requested task.

## Coding workflow

For a nontrivial task:

1. inspect the relevant implementation, tests, configs, and result schema;
2. identify the scientific invariant(s) affected;
3. form a short implementation plan;
4. make the smallest coherent change;
5. run the narrowest relevant test or smoke check;
6. inspect the resulting diff;
7. inspect generated output when applicable;
8. report exactly what changed and what was verified.

Unless the user explicitly asks only for a plan, do not stop after planning
when the requested implementation and verification can be performed.

Do not refactor unrelated code while implementing a scientific change.

Prefer extending an existing tested pathway over creating a second
inconsistent implementation of the same mathematical operation.

Avoid duplicating intervention or normalization math across scripts. Shared
scientific operations should use a common tested helper when practical.

## Testing

Run the narrowest relevant test first.

When changing:

- feature enrichment:
  test statistical edge cases, constant arrays, missing/degenerate labels,
  annotation matching, and FDR behavior.

- reconstruction:
  verify identity patch behavior and distinguish full SAE reconstruction from
  additive steering.

- additive steering:
  verify exact zero-delta/no-op behavior before any biological experiment.

- normalization:
  separately test full-state reconstruction transforms and displacement
  transforms; offsets/biases that belong to reconstruction must not leak into
  delta decoding.

- causal dose response:
  verify both steering directions, cohort assignment, support counts, matched
  concepts, controls, and output schema.

- statistical confirmation:
  verify repeated-measures handling, sequence-level resampling, coefficient
  extraction, and multiple-testing correction.

- autoregressive generation:
  verify that the steering hook is applied at the intended layer/token step,
  zero steering reproduces the unsteered sampling path when deterministic
  conditions permit, and sampling settings are recorded.

- plotting/dashboard code:
  verify that every plotted value comes from real result files and that axis
  labels/units match the underlying metrics.

If a focused test is blocked by an environment or optional dependency issue,
report the exact failure. Do not represent an unexecuted test as passing.

If a full test suite exists, run it after focused tests pass when practical.

## Results and interpretation

Treat generated scientific outputs as data, not UI decoration.

Before summarizing an experiment:
- inspect the actual output file;
- report sample/support sizes where relevant;
- distinguish means, medians, maxima, slopes, interaction coefficients, and
  matched-disturbance comparisons;
- do not replace a failed confirmatory analysis with a favorable descriptive
  statistic without clearly labeling it exploratory/descriptive.

If an analysis yields an unexpected negative result, preserve and report it.
Do not optimize code or parameters specifically to remove an inconvenient
result unless a new experiment is explicitly justified.

## Project status maintenance

Historical reports in `project_reports/`, including `PROJECT_STATUS.md`, are
immutable. Do not edit or recreate the old root status document. Read the
historical status and subsequent daily updates before scientific changes.

Record each research day's work in `project_reports/PROJECT_UPDATE_MMDDYY.md`
(MMDDYY). If today's file already exists, preserve its contents and append
labeled sections. Do not overwrite prior days' reports.

After a task materially changes scientific state, record actual artifacts,
quantitative evidence, failed/inconclusive controls, limitations, and the next
gate in today's report. Preserve negative results. Distinguish COMPLETE,
PARTIAL, INCONCLUSIVE, BLOCKED, and NOT STARTED. Never present planned work as
completed. Include code changes, executed commands/tests, seeds, input/output
paths, and a manifest sufficient for the next session to reproduce the work.
Routine infrastructure failures need not change scientific conclusions.

Before completion, state whether scientific reporting was required, whether
today's report was created/updated, and whether historical records were preserved.

## Scientific source-of-truth hierarchy

When sources disagree, use the following order of authority:

1. raw/canonical generated result artifacts;
2. the code/configuration that produced those artifacts;
3. current daily project update, then historical PROJECT_STATUS.md;
4. EXPERIMENT_LOG.md, if present;
5. comments, README text, issue descriptions, or prior conversational context.

Do not preserve a conclusion in PROJECT_STATUS.md if newly generated canonical
results contradict it. Instead, inspect the discrepancy and update the status
accordingly.

Never infer a scientific result solely from filenames, comments, or prior
summaries when the underlying result artifact is available.


## Git / generated artifacts

The `progen3/` directory is a Git submodule. Changes inside it require their
own submodule commit and a parent-repository pointer update.

Some generated directories may be intentionally ignored by Git.

Before claiming that a result was committed or pushed, verify with:

    git status
    git ls-files <path>

Use `git add -f` for an ignored scientific artifact only when that artifact is
intentionally meant to be version-controlled.

Do not force-add large intermediate arrays, embeddings, model weights, caches,
or temporary results.

Do not rewrite Git history, force-push, delete branches, or modify remotes
unless explicitly requested.

## Final response after coding

Report:
- files changed
- behavior changed
- tests/checks actually run
- outputs actually generated
- scientific assumptions or invariants affected
- remaining uncertainties, warnings, or failures

If an experiment was not actually run, explicitly say so.

Do not claim that a scientific gate has passed unless the required analysis was
successfully executed and its result supports that conclusion.

## Permanent Repository Organization and Hygiene Conventions

These permanent conventions apply to all future development, analysis,
experimentation, and documentation in this repository. They supplement and
never weaken the scientific invariants, statistical standards, or historical
protections defined above.

### Scientific Naming Conventions

- The sprint-based organizational convention is permanently retired for new
  development. Do not name new source files, experiment directories, tests,
  figures, or scientific summary directories using sprint identifiers,
  arbitrary experiment numbers, or development dates as the primary convention.
- Avoid ambiguous or session-bound names such as `sprint7d_analysis.py`,
  `sprint8_training.py`, `sprint9_results/`, `experiment_1.py`,
  `new_analysis.py`, `final_results_v2.csv`, `updated_results.py`,
  `latest_final.py`, or `analysis_new_final.ipynb`.
- Use descriptive scientific `snake_case` names communicating purpose (e.g.,
  `behavioral_fidelity.py`, `reconstruction_error_distribution.py`,
  `dictionary_utilization.py`, `cross_seed_correspondence.py`,
  `effective_dictionary_diversity.py`, `checkpoint_reliability.py`,
  `qualification_gaps.png`).
- Meaningful numerical identifiers are acceptable when scientifically grounded
  (model dimensions, training token budgets, checkpoint identities, figure
  ordering, or replication seeds).
- Chronological research history belongs in `project_reports/`. Dates remain
  appropriate for local runtime directories, execution logs, immutable
  historical records, and artifact provenance.
- Preserve existing historical references and necessary compatibility aliases;
  do not rename historical artifacts solely to match the new naming convention.

### Directory Responsibilities

Maintain the consolidated functional layout and prefer extending an existing
appropriate directory over creating new top-level directories or parallel
hierarchies without clear architectural justification:

- `analysis/`: reusable analytical library organized by function:
  - `analysis/fidelity/`: reconstruction and predictive-fidelity metrics.
  - `analysis/dictionary/`: dictionary utilization, correspondence, and
    effective representation diversity.
  - `analysis/interpretability/`: observational feature interpretation methods.
  - `analysis/statistics/`: statistical inference, uncertainty estimation, and
    reproducibility utilities.
  - `analysis/visualization/`: reusable publication-quality plotting modules.
- `experiments/`: experiment-specific execution scripts, protocols, and
  workflows organized by scientific purpose.
- `topk_sae/`: reusable SAE models, datasets, training, evaluation, and
  architecture-screening infrastructure.
- `scripts/`: user-facing executable utilities and CLI entry points.
- `figures/`: final presentation-quality PNG figures organized by scientific
  topic (plus organizational metadata such as `figure_manifest.csv`).
- `results/summaries/`: compact canonical numerical results, statistical
  summaries, experiment manifests, and reproducibility metadata.
- `results/`: local Git-ignored runtime outputs, dated runs, checkpoints,
  caches, and intermediate computational artifacts.
- `data/`: source datasets, processed datasets, and data utilities.
- `tests/`: unit, integration, regression, and scientific-invariant tests.
- `docs/`: maintained project documentation (methodology, reproducibility,
  research status, results index, repository layout).
- `project_reports/`: append-only chronological scientific research history.
- `dashboard/`: dashboard implementation and application-specific assets.
- `progen3/`: protected upstream Git submodule.

### Avoiding File Proliferation

- Inspect existing modules before creating a new Python file; prefer extending
  shared reusable functions and parameterized, configuration-driven utilities
  over creating near-duplicate implementations.
- Do not create a separate Python script for every minor analysis, diagnostic,
  plot, hyperparameter variation, configuration, research session, or temporary
  verification check.
- Keep reusable analytical code separate from experiment-specific
  orchestration.
- Avoid one-off scripts in the repository root, temporary debugging scripts
  inside tracked source trees, unnecessary compatibility wrappers, duplicate
  notebooks, and speculative infrastructure.
- Before deleting historically relevant obsolete code, identify all
  dependencies and obtain explicit approval.

### Figure Generation and Storage

- Generate all new research figures as **PNG only** at **≥300 DPI** unless the
  user explicitly requests another format. Do not export PDF, SVG, EPS, or
  redundant alternative formats by default for research figures. (This
  restriction does not apply to `dashboard/` assets, external documents,
  manuscripts, or presentations.)
- Organize figures by scientific topic using descriptive `snake_case`
  filenames, consistent typography and color conventions, readable axes/units,
  explicit uncertainty representations, reproducible plotting code, and direct
  links to canonical numerical sources.
- Never place CSVs, JSONs, notebooks, checkpoints, raw plotting data, or
  temporary arrays under `figures/`. Only organizational metadata (such as
  `figures/figure_manifest.csv` or a topic README) is permitted alongside PNGs.
- Update `figures/figure_manifest.csv` whenever adding, replacing, relocating,
  or retiring figures.
- Preserve historically significant figures, avoid redundant variants lacking
  distinct scientific purpose, do not silently overwrite figures from different
  experimental conditions, and prefer updating an existing figure script over
  creating a parallel one when extending a figure safely.

### Canonical Numerical Results

- Maintain one authoritative numerical source per scientific result under
  `results/summaries/<descriptive_research_topic>/`.
- Do not duplicate result CSVs into `figures/` or separate `plot_data/`
  directories; plotting code should read directly from canonical summaries, and
  shared results should be referenced rather than copied.
- Preserve column names, definitions, units, experimental conditions,
  model/checkpoint identities, random seeds, dataset provenance, evaluation
  cohort identities, statistical methodology, uncertainty estimates, producing
  code/commands, and source artifact fingerprints where applicable.
- Distinguish historical and new outputs with scientifically meaningful
  identifiers rather than ambiguous suffixes (`_final`, `_final2`, `_new`,
  `_updated`, `_latest`, `_copy`).
- Never silently overwrite canonical numerical evidence or alter historical
  numerical values to accommodate layout or formatting changes.

### Git Tracking and Artifact Management

- Track source code, tests, maintained documentation, scientific research
  reports, publication-quality PNG figures, compact numerical summaries, small
  configs, reproducibility manifests, and figure metadata.
- Keep model weights, checkpoints, optimizer states, raw activation tensors,
  embedding caches, memory-mapped arrays, large intermediate numerical arrays,
  SQLite/Optuna databases, runtime logs, temporary outputs, virtual
  environments, Python caches, `node_modules/`, dashboard build artifacts,
  machine-specific runtime directories, and all credentials/keys/secrets local
  and Git-ignored unless explicitly authorized.
- When adding a new compact summary directory under `results/summaries/`, add
  narrow, explicit `.gitignore` exceptions rather than broadly unignoring
  `results/` or `data/`.
- Verify tracking state with `git status`, `git ls-files <path>`, and
  `git check-ignore -v` before claiming artifacts are committed; do not
  automatically force-add ignored files or delete historical artifacts without
  explicit approval.
- Ensure tracked numerical summaries suffice to reproduce published figures
  whenever feasible.

### Scientific Research Reporting

- Maintain one append-only daily report per calendar day at
  `project_reports/PROJECT_UPDATE_MMDDYY.md`; never create separate reports for
  individual experiments, sessions, maintenance tasks, phases, or debugging.
- Use descriptive scientific section headings instead of sprint identifiers.
- For substantive scientific experiments, document: (1) scientific motivation,
  (2) hypothesis, (3) experimental methodology, (4) models and datasets,
  (5) controls and comparison conditions, (6) actual quantitative results,
  (7) statistical interpretation, (8) generated artifact paths,
  (9) computational resources where relevant, (10) limitations, (11) negative
  or inconclusive findings, (12) scientific conclusions, and (13) recommended
  next steps.
- Explicitly distinguish `COMPLETE`, `PARTIAL`, `BLOCKED`, `NOT RUN`, and
  `EXPLORATORY`; never represent proposed or unexecuted experiments as
  completed results.
- Preserve all historical reports untouched. Do not log routine repository
  housekeeping, formatting, reorganization, or dependency administration in
  scientific reports unless scientific state materially changes.

### Documentation Maintenance

- Maintain the existing hierarchy: `README.md` plus
  `docs/{methodology,reproducibility,research_status,results_index,repository_layout}.md`.
  Update existing documents when scientific developments materially change them
  rather than creating redundant documentation files.
- Keep `README.md` concise and clear for external researchers (motivation,
  objectives, principal findings, reference-model comparison, repository
  navigation, reproducibility, current limitations). Keep chronological detail
  in `project_reports/`, methodological detail in `docs/`, numerical tables in
  `results/summaries/`, and figures in `figures/`.
- Ensure active Markdown links resolve to existing files and do not duplicate
  full research reports inside `README.md`.

### Backward Compatibility and Reproducibility

- Preserve historically frozen source fingerprints, manifests, and evaluation
  definitions; do not casually rename or relocate files referenced by frozen
  experimental contracts.
- When refactoring existing code: (1) identify imports and dependents,
  (2) identify CLI entry points, (3) identify referenced configs, (4) identify
  affected historical manifests, (5) update active internal references,
  (6) preserve minimal necessary backward compatibility without accumulating
  wrappers, (7) run regression tests, and (8) verify numerical equivalence.
- Never rewrite historical reports or numerical artifacts to accommodate
  directory changes, weaken tests solely to pass a refactor, or conflate
  technical execution success with scientific validation.

### Computational Resource Hygiene

- Before any GPU workload: verify hostname, inspect GPUs and UUIDs, check
  memory utilization and active compute processes, verify scheduler and
  allocation policies, respect `CUDA_VISIBLE_DEVICES`, confirm explicit device
  authorization, and recheck availability immediately before launch.
- Never assume a GPU used in an earlier session remains available or
  authorized, never terminate another user's processes, and never modify
  historical hardware configurations to bypass restrictions.
- Use CPU execution when GPU acceleration is unnecessary, avoid redundant
  computation when valid verified artifacts already exist, and preserve the
  existing environment and dependency versions unless a change is necessary and
  authorized.

### Testing and Validation

- Maintain focused regression coverage and prefer extending relevant existing
  test modules over creating separate files for trivial variations.
- Before completing substantive changes, run targeted tests and the broader
  regression suite where appropriate, verify active imports and entry points,
  check numerical/scientific invariants, and report actual pass, fail, skip,
  and warning counts.
- Never suppress warnings without documented justification, weaken assertions,
  add artificial skip conditions to hide failures, or claim unexecuted tests
  passed. Clearly distinguish missing external prerequisites from code defects.

### End-of-Task Hygiene and Maintenance Discipline

Before completing any substantive development task (proportional to change
scope):

1. Inspect `git status` and review all new/modified files.
2. Confirm appropriate directory placement and no accidentally duplicated
   artifacts.
3. Verify generated research figures comply with PNG-only conventions.
4. Confirm publication-relevant summaries are tracked or explicitly noted as
   local.
5. Check for accidentally exposed credentials or machine-specific runtime
   artifacts.
6. Run relevant tests and `git diff --check`.
7. Verify protected files remain unchanged unless explicitly authorized.
8. Update the daily scientific report only when scientific state changed.

Maintain hygiene continuously rather than initiating unrequested repository
cleanup campaigns, repeated audits of unchanged evidence, redundant scripts or
figures, or extra organizational layers. Prioritize meaningful new scientific
results while keeping the repository clean and reproducible.

### Git Commit and Publication Discipline

- Never automatically commit, merge, or push changes unless explicitly
  authorized by the user.
- When authorized: use descriptive commit messages, keep unrelated changes in
  separate commits, review staged files, verify intended scientific artifacts
  are included and large runtime/intermediate artifacts are excluded, and
  verify the remote HEAD after pushing.
- Never force-push, rewrite history, delete branches, or discard uncommitted
  user changes without explicit authorization.
