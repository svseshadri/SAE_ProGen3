# Reproducibility

The focused replication figures read one canonical compact summary directly:

```bash
python -m analysis.sprint6b_figures
```

Run from the repository root in a compatible Python environment with NumPy, pandas and Matplotlib. Figure3 also reads the existing Sprint 6A summary for the historical dense diagnostic. No model checkpoints, activation caches or SQLite database are needed for plotting. The command writes PDF and 300-DPI PNG into `figures/20261213/sprint6b/` and updates the canonical figure manifest. Use an isolated disposable checkout when protecting a canonical export.

The scientific test command is:

```bash
python -m pytest tests -q
```

Coltrane uses `/home/svs25/.conda/envs/sae/bin/python` with task-local Optuna packages under `results/20261210/sprint4/runtime_packages`. That ignored local dependency directory is not a portable fresh-clone environment. Do not replace package versions casually. See the [daily report](../project_reports/PROJECT_UPDATE_121326.md) for actual commands, counts and unsuppressed warnings.

Git contains source, selected compact summaries and figure exports. Full weights, memmaps, most raw runtime outputs, matching arrays and SQLite studies remain local/ignored. The [replicated reference manifest](../results/summaries/sprint6b_independent_replication/replicated_reference_manifest.json) supplies paths, exact hashes, configurations and original source fingerprints, not distributed weights. A fresh clone is not a self-contained training environment. `progen3/` remains a pinned upstream submodule configured by [.gitmodules](../.gitmodules).

Audit/statistical entry points are `analysis.sprint6b_analysis`, `analysis.sprint6b_supplement`, `analysis.sprint6b_geometry` and `analysis.sprint6b_activation`. GPU analyses require the frozen protocol, original local artifacts, idle authorized GPU7 and bounded preflight; they are not required to regenerate figures. The geometry and activation scripts are scientific analyses, not training launchers. No reserved368 outcomes are used.

The replica evaluator’s missing cumulative-inactivity metadata was fixed after campaign completion. Original metrics and manifests are unchanged; separately versioned corrections do not require retraining. The old readiness fingerprint intentionally remains historical and will reject a changed source at a future full launch; any future training needs a new reviewed protocol/readiness version.
