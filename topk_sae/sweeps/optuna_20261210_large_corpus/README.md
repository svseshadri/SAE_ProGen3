# Expanded benign screening, December10

**Production has not been launched.** This is a bounded, annotation-screened cellular-maintenance corpus, below the preferred5–10M token scale. It is sufficient for an explicitly scoped initial screening study; it does not establish broad proteome coverage, convergence, external confirmation or production SAE qualification.

Read `project_reports/PROJECT_UPDATE_121016.md` (the explicitly requested filename), `results/20261210/sprint4/data/data_manifest.json`, the eligibility policy and `production_quality_criteria.json`.

Training:5,136 distinct proteins,2,620 recorded clusters,178 assigned InterPro Family IDs/eight functional groups/1,037 recorded taxa;1,381,750 all-CLM token rows. No exact training duplicates. Development183, sweep validation256, reserved final368 proteins, all with one representative per evaluation cluster; original split boundaries retained and no accession/sequence/recorded-cluster intersections. No external confirmation cohort is claimed. Existing caches only; zero new embeddings. Training keeps within-cluster diversity; token-uniform shuffled coverage before repetition, so sequences/clusters do not receive equal weight. All train tokens covered before repeat. Eligibility requires positive reviewed functional-family annotation with frozen catalog/exclusion rules; background class or annotation absence alone is insufficient. Historical memberships are not newly recomputed InterProScan results. Reserved final outcomes were not read.

A common33,554,432 training-token budget (~24.284 passes) is frozen for screening. Three development-only curves still improve near the endpoint; convergence is NOT established. Selected checkpoints are final-budget, with no outcome-based early stopping. The prespecified full-budget Trial67 configuration gives16.8463% mean relative NLL degradation on256 sweep-validation proteins, KL.27015, L0=15.9661. It fails5% and the strict16–32 measured-L0 constraint; no rounding/tolerance was introduced after observing it.

Optuna4.5.0 isolated under `results/20261210/sprint4/runtime_packages/` is explicitly prepended: the preexisting environment imports5.0.0 code while distribution metadata says4.5.0. No core/environment packages were replaced. Interpreter `/home/svs25/.conda/envs/sae/bin/python`. Main sampler: constrained multivariate/group TPE, seed42,32 startup trials,200 terminal attempts. First15 queued NEW comparisons include exact source references67/59/84/29/48/58 and nine TopK startup design cells;12 TopK/2 JumpReLU/1 BatchTopK. Historical objective values are never imported. Queuing is idempotent and occurs only when the user runs the launcher.

Primary objectives both minimize mean-sequence relative ΔNLL(%) and mean-sequence KL(native||full-SAE-reconstruction) in nats per next-residue target. Sparsity constraints are `[16−measured_L0, measured_L0−32]≤0`, token-weighted residue-only count(z>0). No residual restoration or hidden penalty. Both constrained NLL–KL and separate sparsity–NLL fronts are exported. Configured k is not assumed measured L0. Negative NLL change alone is not distributional fidelity.

Search:TopK/BatchTopK/JumpReLU; widths1024/4096/8192/16384/32768; k8/16/24/32/48/64; lr log1e-4–3e-3; token batches1024/2048/4096/8192; decay off or log1e-6–1e-3; JumpReLU bandwidth.05/.1/.2, initial penalty log1e-4–1e-2. Init/data seed42 fixed. Constant AdamW schedule, gradient clipping1, existing JumpReLU controller only. Behavior-aware training is BLOCKED by the frozen-weight MegaBlocks backward path and excluded.

Production quality is distinct from technical qualification: strict<5% point AND upper sequence/cluster interval, KL≤.05, EV≥.95, top1≥.85, preferred meanL016–32, final-snapshot utilization≥.95/dead≤.05 on all eligible training residue tokens (whole-protein inference pooling), exact identity/hook/backbone preservation,>=3 independent init seeds and independent benign confirmation. Cumulative firing during optimizer steps is retained separately and cannot satisfy these final-snapshot dictionary targets. Validation-unobserved features are not globally dead. Screening always reports production qualification false until confirmation. These additional targets are prospective project-specific rules, not universal SAE standards.

## Launch or resume

Only run after `readiness.json` says ready. GPU7 UUID was explicitly requested and verified; launcher rechecks occupancy, host/scheduler, disk>=80GiB, pinned runtime, source/data/policy/cache fingerprints and flock. GPU availability can change. No installation, network, W&B or interactive authentication occurs at runtime.

```bash
cd /home/svs25/SAE
SWEEP_DIR="$PWD/topk_sae/sweeps/optuna_20261210_large_corpus"
nohup bash "$SWEEP_DIR/launch_sweep.sh" --gpu GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c --total-trials 200 >> "$SWEEP_DIR/sweep.log" 2>&1 < /dev/null &
echo $! > "$SWEEP_DIR/sweep.pid"
```

The identical block resumes the same database with `remaining=200−(COMPLETE+FAIL+PRUNED)`. No within-trial resume is claimed: graceful SIGTERM saves optimizer/RNG/coverage recovery state and records PRUNED; verified dead previous RUNNING becomes FAIL under exclusive ownership. Live or unverifiable owner blocks recovery. Five consecutive failures persist across restarts and halt for investigation. Pickled sampler state persists after terminal callbacks; abrupt termination can change future suggestions, not completed SQLite records. Do not reset/configure around failures without investigation.

```bash
tail -f "$SWEEP_DIR/sweep.log"
ps -p "$(cat "$SWEEP_DIR/sweep.pid")" -o pid,etime,stat,cmd
nvidia-smi
cat "$SWEEP_DIR/status.json"
kill -TERM "$(cat "$SWEEP_DIR/sweep.pid")"
```

Wait for STOPPED/process exit before resuming. Behavior evaluation/plotting may finish before the stop callback. While stopped, regenerate exports and figures:

```bash
PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/python -m topk_sae.sweeps.multiobjective --study-dir "$SWEEP_DIR" --analyze-only
```

## Dashboard

Optuna Dashboard0.20.0 is already installed; pinned-runtime localhost HTTP test passed on an isolated database copy. On Coltrane:

```bash
PYTHONPATH="$PWD/results/20261210/sprint4/runtime_packages" /home/svs25/.conda/envs/sae/bin/optuna-dashboard sqlite:////home/svs25/SAE/topk_sae/sweeps/optuna_20261210_large_corpus/study.db --host 127.0.0.1 --port 8080
```

On your laptop, establish SSH forwarding:

```bash
ssh -N -L 8080:127.0.0.1:8080 svs25@coltrane.egr.duke.edu
```

Then open **http://127.0.0.1:8080/**. These commands do not expose the server publicly. To inspect the immutable old pilot through a dashboard, make an explicit separate database copy first; do not point a writable viewer at the frozen historical database.

Large outputs are ignored by Git. No commits, pushes or force-adds were performed. Historical reports/data/checkpoints/caches/pilot study are immutable. Actual completion appends once to the New York dated report; on December10 the explicitly requested `PROJECT_UPDATE_121016.md` name overrides the normal filename. Missing production outcomes/final confirmation figures are not fabricated. Preparatory figures and all limitations are in the daily report/manifests.
