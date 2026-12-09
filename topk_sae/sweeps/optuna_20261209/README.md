# Frozen benign architecture screening

Production has **not** been launched. The study has 100 **terminal attempts**, including COMPLETE, FAIL and interruption PRUNED, not 100 guaranteed successes. SQLite is authoritative; exports are conveniences. One writer only. Optuna 4.5.0 / NSGA-II seed 42; absolute database URL `sqlite:////home/svs25/SAE/topk_sae/sweeps/optuna_20261209/study.db`.

The two minimized objectives are mean sequence percentage NLL degradation and token-weighted actual positive-coefficient L0 on 39 benign proteins / 39 clusters / 9,172 residue targets. Full reconstruction at tuple index 6 (block 5 output / block 6 input), no residual restoration. Each candidate/protein gets fresh unmodified and identity forwards in the same process. KL is baseline-to-reconstruction; top-5 overlap is intersection cardinality / 5. Negative ΔNLL alone is not distribution fidelity.

All architectures receive 4,194,304 training activation tokens (all nonpadding CLM tokens, including specials). Backbone bf16; SAE and normalization float32; TF32 off. TopK, BatchTopK and JumpReLU are enabled. BatchTopK evaluation pools one whole protein including specials, then measures L0 only at residue targets. JumpReLU uses train-only 128-token threshold initialization, rectangle surrogate threshold gradients, and a fixed adaptive L0 controller; these are explicit project screening variants. Target k is not assumed realized L0. Behavior-aware training is excluded pending a separately validated gradient/accumulation implementation.

Search: widths 1024/2048/4096/8192/16384; k 8/16/32/48/64/96/128; lr log 1e-5–3e-3; token batch 1024/2048/4096/8192; weight-decay off or log 1e-6–1e-3. JumpReLU bandwidth fraction .05/.1/.2, initial penalty log 1e-4–1e-2. No other optimized seeds. AdamW; gradient clip 1. Qualification and rationale are frozen in YAML. Original behavioral target stays strictly <5%.

Benign housekeeping proxy selection is explicit, not missing annotation interpreted as negative. Train/development/validation/reserved-final contain 184/16/39/16 distinct sequences/clusters, mutually disjoint by accession, sequence and cluster. Final cached activations/outcomes are not accessed. The historical SAE and conventional controls have a different training domain; contextual references are labeled accordingly. Reserved data are independent for new candidates, but external confirmation remains necessary given historical SAE selection used the original validation partition.

Cross-process strict 1e-6 NLL reproducibility **failed**. Controlled observed worst |ΔNLL| .00109143, KL .00036870, maximum logit difference 1.0, on the affected reference across tested contexts. This empirical range is not a universal bound. Same-process identity is exact; paired comparisons are enforced. Full FP32 backbone execution is unsupported by the upstream Flash-only attention path. No upstream code was changed. Finalist seed replication and independent confirmation remain NOT RUN; causal promotion BLOCKED.

## Launch and resume

Run on Coltrane. GPU 4 was explicitly authorized by the user; launcher rechecks UUID, occupancy, host, scheduler environment, disk and frozen data/config/source hashes. If occupied, it exits. No installation, network, authentication or W&B is used. Direct verified interpreter: `/home/svs25/.conda/envs/sae/bin/python`.

```bash
cd /home/svs25/SAE
SWEEP_DIR="$PWD/topk_sae/sweeps/optuna_20261209"
nohup bash "$SWEEP_DIR/launch_sweep.sh" --gpu GPU-b7d60129-3c7c-be12-1d8b-000380b07136 --total-trials 100 >> "$SWEEP_DIR/sweep.log" 2>&1 < /dev/null &
echo $! > "$SWEEP_DIR/sweep.pid"
```

The **identical command resumes** the same database and subtracts all existing terminal attempts from 100. No within-trial resume: SIGTERM saves recovery state at a training batch boundary and records PRUNED; an absent previous writer's RUNNING attempt becomes FAIL only under verified exclusive ownership. A live or unverifiable foreign-host owner blocks recovery. Five consecutive failures persist across restarts and stop execution for investigation. Sampler is pickled after terminal callbacks; abrupt termination can change subsequent suggestions, while completed SQLite records remain preserved. Do not edit a frozen configuration to evade a failure gate.

```bash
tail -f "$SWEEP_DIR/sweep.log"
ps -p "$(cat "$SWEEP_DIR/sweep.pid")" -o pid,etime,stat,cmd
nvidia-smi
cat "$SWEEP_DIR/status.json"
kill -TERM "$(cat "$SWEEP_DIR/sweep.pid")"
```

Wait for STOPPED and process exit before restarting. Evaluation/plotting can delay graceful stop until the current terminal callback. Avoid SIGKILL; if necessary, restart recovers its RUNNING record as FAIL.

Regenerate summaries/plots **while stopped** (exclusive lock):

```bash
/home/svs25/.conda/envs/sae/bin/python -m topk_sae.sweeps.multiobjective --study-dir "$SWEEP_DIR" --analyze-only
```

Plots use real result CSVs, PDF/SVG/300-DPI PNG. Importance requires at least 20 complete trials and is exploratory; candidate panels require qualified candidates. Missing analyses are not populated. Historical reference was measured on the frozen validation cohort. Intermediate development curves are numerical, not behavioral. Plotting failure logs are isolated from valid trial records. Completion appends once to the actual New York dated report, with an idempotency marker.

Large data/checkpoints/databases/runtime exports are ignored. Source, README, YAML and launcher are intended for normal review; no files were force-added. Historical checkpoints/results/reports remain preserved; only the dated report gains an append-only Sprint 3 section. PROJECT_STATUS.md is intentionally unchanged per explicit sprint instructions.
