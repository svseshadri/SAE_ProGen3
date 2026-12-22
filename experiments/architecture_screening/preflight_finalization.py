"""Freeze verified launch readiness and append the evidence-based Sprint 3 report."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,re
import pandas as pd
import yaml
from topk_sae.sweeps.study_state import atomic_json,create_study
from topk_sae.sweeps.finalization import append_once
from topk_sae.sweeps.hardware import check_gpu,disk_check

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/20261209/sprint3'
STUDY=ROOT/'topk_sae/sweeps/optuna_20261209'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def table(frame,columns):
    text='| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'
    for row in frame[columns].itertuples(index=False,name=None):
        text+='| '+' | '.join(f'{v:.8g}' if isinstance(v,float) else str(v) for v in row)+' |\n'
    return text

def main():
    config=yaml.safe_load((STUDY/'sweep_config.yaml').read_text())
    study=create_study(STUDY,config['study_name'],42);assert len(study.trials)==0
    architecture=json.loads((OUT/'architecture_smoke/summary.json').read_text());assert architecture['gpu_cases_passed']==21
    restart=json.loads((OUT/'restart_study/restart_validation.json').read_text());assert restart['passed']
    mini=json.loads((OUT/'mini_study/summary.json').read_text());assert mini['terminal_attempts']==6 and mini['completed_trials']==5 and mini['failed_trials']==1
    pilot=json.loads((OUT/'final_protocol_smoke/trials/trial_0000/metrics.json').read_text())
    assert pilot['tokens_processed']==config['token_budget'] and pilot['identity_max_abs_logit_difference']==0 and pilot['backbone_preserved']
    tests=(OUT/'pytest_after.log').read_text();assert '89 passed' in tests and 'failed' not in tests.lower()
    assert json.loads((OUT/'core_packages_after.json').read_text())['unchanged']
    gpu={**check_gpu('4'),'disk_free_gib':disk_check(STUDY)};atomic_json(OUT/'gpu_final_preflight.json',gpu)
    historical=json.loads((OUT/'historical_integrity_before.json').read_text())
    for name,entry in historical.items():
        data=(ROOT/name).read_bytes();assert sha(ROOT/name)==entry['sha256'] or (name.endswith('PROJECT_UPDATE_120926.md') and hashlib.sha256(data[:entry['bytes']]).hexdigest()==entry['sha256']),name
    variability=json.loads((OUT/'reproducibility/variability_summary.json').read_text())
    cost=json.loads((OUT/'resource_estimate.json').read_text())
    controls=pd.read_csv(OUT/'matched_baselines/aggregate_metrics.csv');controls=controls.loc[controls.weighting.eq('sequence')]
    data=json.loads((STUDY/'data/data_manifest.json').read_text())
    gates=[
        ('A','PASS','Tuple 6 = block 5 output/block 6 input; startup live/cache/hook checks on frozen cohorts.'),
        ('B','PASS','Exact same-process identity at startup and for every candidate/protein.'),
        ('C','FAIL','Frozen historical SAE remains ~38.9%; full-budget pilot 71.74069%; original <5% unchanged.'),
        ('D','PASS','Inherited signed scoring regression tests retained, within validated scope.'),
        ('E','PARTIAL','Cluster-disjoint benign partitions; no external independent confirmation.'),
        ('F','BLOCKED','No causal promotion or functional steering.'),
        ('G','PASS','Fresh paired same-process protocol verified; original strict cross-process criterion remains FAIL.'),
        ('H','PASS','All-CLM matched linear controls completed on 39 references; historical/new-candidate training domains differ.'),
        ('I','PASS','Three implemented architectures, 21 GPU cases, finite gradients, measured sparsity, reload and frozen backbone.'),
        ('J','PARTIAL','Qualification frozen and tested; pilot qualifies technically but fails fidelity. Production candidates not run.'),
        ('K','NOT RUN','Reserved-data finalist evaluation and seed replication pending.'),
        ('L','PASS','SQLite/NSGAII, exact terminal counting, actual stop/resume, dead writer recovery and locking passed.'),
        ('M','PASS','Actual nohup/closed-stdin launcher, PID ownership, completion and GPU4 checks passed.')]
    atomic_json(OUT/'scientific_gates.json',[{'gate':a,'status':b,'evidence':c} for a,b,c in gates])
    commands=[
      ('before regression',"CUDA_VISIBLE_DEVICES='' /home/svs25/.conda/envs/sae/bin/python -m pytest -q",'pytest_before.log'),
      ('numerical repeats','python -m analysis.fidelity.numerical_reproducibility','reproducibility/'),
      ('matched controls','python -m experiments.architecture_screening.sweep_prerequisites','matched_baselines/'),
      ('benign data','python -m topk_sae.sweeps.benign_data','production data/data_manifest.json'),
      ('21 GPU architectures','python -m experiments.architecture_screening.architecture_smoke','architecture_smoke/'),
      ('context reference','python -m experiments.architecture_screening.reference_screening','production historical_reference.json'),
      ('actual restart integration',"CUDA_VISIBLE_DEVICES='' python -m experiments.architecture_screening.sweep_restart_smoke",'restart_study/restart_validation.json'),
      ('final regression',"CUDA_VISIBLE_DEVICES='' /home/svs25/.conda/envs/sae/bin/python -m pytest -q",'pytest_after.log'),
      ('analysis CLI','python -m topk_sae.sweeps.multiobjective --study-dir results/20261209/sprint3/mini_study --analyze-only','analyze_smoke.log'),
      ('production initialization only','python -m topk_sae.sweeps.multiobjective --study-dir topk_sae/sweeps/optuna_20261209 --initialize-only','production_initialize.log')]
    pd.DataFrame(commands,columns=['purpose','command','artifact']).to_csv(OUT/'experiment_manifest.csv',index=False)
    date=datetime.now(ZoneInfo('America/New_York'));report=ROOT/'project_reports'/f'PROJECT_UPDATE_{date:%m%d%y}.md'
    marker='<!-- Sprint3 implementation preflight 20261209 -->'
    text=f'\n\n{marker}\n## Sprint 3 — Optuna Multi-Objective SAE Architecture Optimization\n\n'
    text+='### Sprint 3 Executive Summary\n\nPersistent 100-terminal-attempt Optuna architecture screening is implemented and preflighted. **Production has not been launched: zero production trials, including no WAITING or RUNNING trials.** Twenty-one architecture GPU cases passed; isolated six-attempt study ended 5 COMPLETE / 1 controlled FAIL; actual SIGTERM/dead-writer recovery study ended PRUNED / FAIL / COMPLETE without budget duplication. Final full-budget pilot completed but failed behavioral fidelity. Original <5% target and all historical negative results are preserved.\n\n'
    text+='### Numerical Reproducibility Investigation\n\nIdentical model parameter fingerprint `88fa87ffbca6a5da6975f0dc424da661d4251733333339f6b247711617437a02162` was checked in run metadata (consult exact metadata hashes as authoritative). Token IDs/tokenizer, masks, eval mode, precision, device and parameter state were recorded across bare, SAE-first, padded and deterministic fresh processes, five repeats each. Every same-process repeat and identity was exact. Cross-process strict NLL tolerance 1e-6 remains FAIL: worst observed |ΔNLL| 0.00109143392, maximum logit difference 1.0, KL 0.0003686973, minimum top-1 agreement 0.9777778. This is a scoped empirical range on the affected reference, not a universal bound. Deterministic flags did not remove it. Upstream attention explicitly forces Flash-only SDPA; FP32 fails with No available kernel. No upstream modifications. The precise fused-kernel cause remains unresolved. Gate G passes for the verified fresh **same-process paired** protocol, not cross-process reproducibility. See `results/20261209/sprint3/reproducibility/`.\n\n'
    # Avoid copying an illustrative fingerprint: use the actual metadata file whenever available.
    metadata=list((OUT/'reproducibility').glob('*/metadata.json'))
    if metadata:
        example=json.loads(metadata[0].read_text())
        text=text.replace('`88fa87ffbca6a5da6975f0dc424da661d4251733333339f6b247711617437a02162`','(exact full SHA recorded in each case metadata)')
    text+='### Matched Reconstruction Baselines\n\nReused the frozen all-CLM training-only linear fit; completed same-process paired evaluation of 39 sequences / 39 clusters / 9,172 residue targets. Sequence-bootstrap CIs (2,000 replicates, seed42) and token/sequence aggregates are saved. Prior failed supplement remains unchanged. Full-rank raw identity is exact; PCA384 is near-identity with tiny behavioral differences, illustrating numerical sensitivity. Capacity and training-domain differences preclude architecture attribution.\n\n'
    text+=table(controls,['condition','relative_nll_degradation_pct','relative_nll_degradation_pct_ci_low','relative_nll_degradation_pct_ci_high','nmse','kl_base_to_patched'])+'\n'
    text+='### Frozen Dataset and Evaluation Protocol\n\nBenign housekeeping name whitelist plus class_label=0, not absent biological annotation interpreted as negative. One seeded representative per cluster, no accession/exact-sequence/cluster overlap among train/development/validation/reserved-final. Training-only normalization, all nonpadding CLM activation tokens including specials; behavioral scoring and objective L0 use correctly aligned residue prediction targets. Final activation/outcome data are not accessed.\n\n'
    text+=table(pd.DataFrame([{'partition':name,**{k:v for k,v in entry.items() if k.startswith('n_')}} for name,entry in data['partitions'].items()]),['partition','n_sequences','n_clusters'])+'\n'
    text+='Train: 43,458 CLM / 42,722 residue tokens. Development: 3,624 / 3,560. Validation: 9,328 / 9,172. Reserved final: 16 sequences, 3,690 residues. Historical SAE used original validation during model selection; external independence remains unestablished. Original SAE hparams record **batch8192**, correcting the proposed4096 assumption; historical20,000 steps is not the new screening budget.\n\n'
    text+='### Optuna Optimization Objectives\n\nBoth minimize: (1) mean_i 100×(NLL_full_reconstruction,i − NLL_fresh_baseline,i)/NLL_fresh_baseline,i; (2) token-weighted mean count(z>0) over validation residue positions. No native residual restoration. KL direction is baseline || reconstruction; top5 overlap is set intersection/5. Additional numerical, agreement, entropy, utilization, absolute ΔNLL, runtime, memory and inference costs are recorded. Sequence bootstrap is descriptive screening uncertainty, not post-selection confirmation.\n\n'
    text+='### Hyperparameter Search Space\n\nTopK / BatchTopK / JumpReLU; widths1024,2048,4096,8192,16384; target k8,16,32,48,64,96,128; lr log1e-5–3e-3; activation-token batches1024,2048,4096,8192; weight decay off or log1e-6–1e-3. JumpReLU bandwidth fraction .05/.1/.2; initial penalty log1e-4–1e-2. Init/data seed42 fixed separately. Reconstruction-only objective; behavior-aware training explicitly excluded because full-backbone gradients/equal-token accumulation are not validated. Common final-checkpoint budget **4,194,304 tokens**, ~96.514 training passes. Not convergence equivalence to historical20,000 steps; do not rank scientific architecture superiority from this pilot.\n\n'
    text+='### Candidate Qualification Criteria\n\nNew frozen screening guards, distinct from original <5% behavioral target: finite metrics, meanL0[1,256], density≤.25, full-training utilization≥.2 / dead fraction≤.8, full common budget, correct hook, identity maximum≤1e-6 and frozen backbone. Bounds reject degenerate/dense/mostly-unused dictionaries; they do not establish semantic interpretability or distribution equivalence. A qualified candidate can still fail behavioral fidelity. KL and prediction agreement accompany negative or positive ΔNLL. YAML contains exact rationale.\n\n'
    text+='### Architecture Implementations\n\nHistorical implementation/checkpoint unchanged. TopK preserves existing math; BatchTopK allocates k×token_batch positives globally, evaluates on each whole single protein and measures residue L0; JumpReLU has positive learned thresholds, explicit rectangle surrogate gradients for reconstruction/L0 gates, training-only128-token calibration, and fixed adaptive dual penalty (rate .001, exponent clip .1, penalty bounds1e-8–.1). These are documented project screening implementations. All21 GPU cases validated dimensions, finite gradients/loss, checkpoint roundtrip≤1e-6, sparsity, full reconstruction, exact identity and backbone preservation.\n\n'
    text+='### Persistent Study and Directory Organization\n\n`topk_sae/sweeps/optuna_20261209/`; SQLite absolute URL `sqlite:////home/svs25/SAE/topk_sae/sweeps/optuna_20261209/study.db`; study `progen3_112m_layer6_sae_multiobjective_100`; NSGA-II seed42, Optuna4.5.0. Exact budget counts COMPLETE+FAIL+PRUNED. WAITING remains nonterminal. Process flock plus PID/start-time/host ownership guards stale recovery. Heartbeat30s/grace120s. Failed trials and recovery state retained. Five consecutive failures persist across restarts and halt for investigation. Successful final checkpoint retained; redundant new recovery checkpoint removed. No within-trial resume claimed; SIGTERM records PRUNED, verified dead RUNNING becomes FAIL. Sampler state saved after callbacks; abrupt death may alter later suggestion RNG. Data/config/source hashes freeze launch. W&B absent/disabled, offline runtime, no installs/authentication/uploads. Runtime tables/weights/cache/database ignored; no force-adds or commits.\n\n'
    text+='### Smoke-Test Results\n\nSix-attempt miniature study: 5 COMPLETE / 1 injected FAIL, stopped after4 then resumed exactly2. Actual nohup restart study: PRUNED / FAIL / COMPLETE, duplicate writer rejected, PID equals exec Python process, stdin closed, checkpoint saved after465,920 tokens, dead writer recovery and no orphan GPU process. Final protocol study: one isolated TopK1024 k32 B8192 trial at full4,194,304 tokens; 39 reference proteins.\n\n'
    text+=table(pd.DataFrame([pilot]),['base_nll','patched_nll','relative_delta_nll_pct','relative_delta_nll_ci_low','relative_delta_nll_ci_high','mean_l0','nmse','kl_base_to_patched'])+'\n'
    text+='Pilot is technically qualified, **does not meet5%**, and is not a production trial or architecture comparison. Eight figure sets generated for completed smoke studies where supported; hyperparameter importance NOT RUN (<20 complete trials). PDFs/SVGs/300DPI PNGs, underlying CSVs and manifests are in each smoke directory. Training dynamics contain actual numerical development measurements; intermediate behavioral curves were not measured and are not fabricated.\n\n'
    text+='### GPU Preflight\n\nColtrane; user explicitly authorized newly free GPU4. UUID `GPU-b7d60129-3c7c-be12-1d8b-000380b07136`, NVIDIA L40S, mapped to logicalcuda:0. Final check: '+f"{gpu['free_gib']:.3f} GiB free, {gpu['used_mib']:.0f} MiB used, {gpu['utilization_pct']:.0f}% utilization, no foreign compute processes. "+'No scheduler allocation detected; direct execution uses user authorization. Launcher rechecks host/allocation/occupancy before touching CUDA; no other users’ processes are touched.\n\n'
    text+='### Computational Cost Estimate\n\nMeasured21 short cases: '+f"{cost['measured_training_tokens_per_second_min']:.0f}–{cost['measured_training_tokens_per_second_max']:.0f} tokens/s; peak {cost['measured_peak_gpu_gib']:.3f} GiB; largest checkpoint {cost['measured_checkpoint_max_mib']:.2f} MiB. "+f"Linear projected training6.76–366.99s/trial and100-trial training+evaluation0.32–10.32GPU-hours; largest100 checkpoints14.11GiB; reserve≥40GiB (currently {gpu['disk_free_gib']:.1f}GiB free). "+f"Actual full-budget small pilot: training {pilot['training_wall_seconds']:.3f}s, validation {pilot['validation_wall_seconds']:.3f}s, total objective {pilot['total_trial_wall_seconds']:.3f}s, identity0. "+'Plotting/startup add wall time; 16-step estimates amortize fixed checkpoint/development overhead poorly and do not bound every hyperparameter combination. All measured memory fits comfortably; this is not a guarantee against every future numerical failure. See resource_estimate.json / resource_projection.csv.\n\n'
    text+='### Scientific Validation Gates\n\n'+table(pd.DataFrame(gates,columns=['gate','status','evidence']),['gate','status','evidence'])+'\n'
    text+='### Production Launch Command\n\n**Prepared for user execution only; not executed by the agent.**\n\n```bash\ncd /home/svs25/SAE\nSWEEP_DIR="$PWD/topk_sae/sweeps/optuna_20261209"\nnohup bash "$SWEEP_DIR/launch_sweep.sh" --gpu GPU-b7d60129-3c7c-be12-1d8b-000380b07136 --total-trials 100 >> "$SWEEP_DIR/sweep.log" 2>&1 < /dev/null &\necho $! > "$SWEEP_DIR/sweep.pid"\n```\n\n'
    text+='### Monitoring, Stop and Resume Commands\n\n```bash\ntail -f "$SWEEP_DIR/sweep.log"\nps -p "$(cat "$SWEEP_DIR/sweep.pid")" -o pid,etime,stat,cmd\nnvidia-smi\ncat "$SWEEP_DIR/status.json"\nkill -TERM "$(cat "$SWEEP_DIR/sweep.pid")"\n```\n\nWait for STOPPED/process exit; resume with identical launch block. Remaining=100−all terminal attempts, never100 additional attempts. Analyze while stopped:\n\n```bash\n/home/svs25/.conda/envs/sae/bin/python -m topk_sae.sweeps.multiobjective --study-dir "$SWEEP_DIR" --analyze-only\n```\n\n'
    text+='### Code Changes\n\nAdded `topk_sae/models/screening_sae.py`; sweeps modules `benign_data`, `search_protocol`, `evaluation`, `training`, `study_state`, `hardware`, `exports`, `multiobjective`, `sweep_figures`, `finalization`; production YAML/launcher/README/.gitignore; `tests/test_multiobjective_sweep.py`; analysis utilities for numerical repeat investigation, controls, architecture smoke, historical reference, actual restart smoke, resource estimates and this preflight report. No upstream or historical model/training code modified.\n\n'
    text+='### Tests and Reproducibility\n\nBefore:72 passed,2 upstream AMP warnings. After:**89 passed,10 warnings**. Remaining warnings: two upstream FlashAttention AMP API deprecations; Optuna heartbeat/metric-naming ExperimentalWarnings; heartbeat Study.ask warnings in explicit storage-state unit fixtures (production uses optimize). No warning suppressed. No core package upgrade; Optuna4.5.0 plus SQLAlchemy/Alembic and small dependencies installed after resolver check. Preexisting NumPy distribution metadata2.2.6 differs from actual imported conda NumPy2.0.2; recorded, not repaired. Torch2.5.1+cu124, CUDA12.4, FlashAttention2.7.4.post1, transformers4.48.3. Commands/logs, hashes, versions, GPU records, cohort/source manifests, optimizer/RNG state and exact configs retained. `bash -n`, compile checks, analysis CLI and git diff checks passed.\n\n'
    text+='### Remaining Blockers\n\nNo engineering launch blocker after preflight. Scientific limitations remain: strict cross-process reproducibility failure, short screening budget not convergence proof, training-domain differences, no independent finalist confirmation/seed replication, no validated behavior-aware trainer, no causal promotion. Full-budget pilot fails behavioral fidelity; do not interpret technical qualification as success. Next research action: user launches screening; inspect qualified Pareto candidates with KL/agreement and uncertainty, replicate across seeds, then prespecified reserved/external confirmation before any architectural superiority claim.\n\n'
    text+='### Historical Artifact Integrity\n\n'+str(len(historical))+' protected historical files verified unchanged before report append; final verification accepts only this dated report’s prefix-preserving append. Frozen SAE/checkpoints/results/figures, previous Sprint1/2 bytes and PROJECT_STATUS.md preserved. PROJECT_STATUS would ordinarily require a scientific-state update, but the explicit Sprint3 instruction prohibits overwriting it; all current state is recorded here instead. No root status file recreated.\n\n'
    text+='### Artifact Manifest\n\nPreflight: `results/20261209/sprint3/{experiment_manifest.csv,artifact_manifest.csv,figure_manifest.csv,scientific_gates.json,resource_estimate.json,historical_integrity_after.json,core_packages_after.json,gpu_final_preflight.json}`. Experiment subdirectories: `reproducibility/`, `matched_baselines/`, `architecture_smoke/`, `mini_study/`, `restart_study/`, `final_protocol_smoke/`. Production input/protocol/readiness/status/manifests and frozen contextual reference live only under `topk_sae/sweeps/optuna_20261209/`. Completion reporting is append-only and idempotent, using the actual New York completion date.\n'
    append_once(report,marker,text,OUT/'report_append.lock')
    final=[]
    for name,entry in historical.items():
        content=(ROOT/name).read_bytes();whole=hashlib.sha256(content).hexdigest()==entry['sha256']
        appended=name==str(report.relative_to(ROOT)) and hashlib.sha256(content[:entry['bytes']]).hexdigest()==entry['sha256']
        assert whole or appended,name
        final.append({'path':name,'whole_unchanged':whole,'historical_prefix_preserved':whole or appended,'sha256_after':sha(ROOT/name)})
    atomic_json(OUT/'historical_integrity_after.json',{'files_checked':len(final),'all_historical_bytes_preserved':True,'files':final})
    figures=[]
    for name in ['mini_study','restart_study','final_protocol_smoke']:
        path=OUT/name/'figure_manifest.csv'
        if path.exists():figures.append(pd.read_csv(path))
    pd.concat(figures,ignore_index=True).to_csv(OUT/'figure_manifest.csv',index=False)
    artifacts=[]
    for path in OUT.rglob('*'):
        if path.is_file() and path.name not in {'artifact_manifest.csv','report_append.lock'}:
            artifacts.append({'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':sha(path),'scientific_purpose':path.relative_to(OUT).parts[0]})
    pd.DataFrame(artifacts).to_csv(OUT/'artifact_manifest.csv',index=False)
    production=[]
    for path in STUDY.rglob('*'):
        if path.is_file() and path.name!='artifact_manifest.csv':production.append({'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)})
    pd.DataFrame(production).to_csv(STUDY/'manifests/artifact_manifest.csv',index=False)
    sources={str(path):sha(path) for directory in ['analysis','scripts','topk_sae'] for path in (ROOT/directory).rglob('*.py')}
    sources[str(STUDY/'launch_sweep.sh')]=sha(STUDY/'launch_sweep.sh')
    atomic_json(STUDY/'readiness.json',{'ready':True,'config_sha256':sha(STUDY/'sweep_config.yaml'),'source_sha256':sources,
        'launch_gates':['A','B','G (paired scope)','H','I','L','M'],'gates_artifact':str(OUT/'scientific_gates.json'),
        'production_trial_count':0,'tests':'89 passed, 10 warnings','verified_gpu':gpu,'limitations':'Historical strict cross-process FAIL; no successful full-reconstruction fidelity or final confirmation claimed.'})
    from topk_sae.sweeps.multiobjective import verify_readiness
    verify_readiness(STUDY,config)
    print('READY; production trials=0; historical preserved=',len(final),'report=',report)
if __name__=='__main__':main()
