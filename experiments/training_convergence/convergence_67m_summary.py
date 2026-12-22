"""Build or independently verify compact Git-trackable completed-study summaries."""
from pathlib import Path
import argparse,json
import pandas as pd
from analysis.dictionary.pareto import population_front

DEST=Path('results/summaries/architecture_screening');OUT=Path('results/20261211/sprint5');SOURCE=Path('topk_sae/sweeps/optuna_20261210_large_corpus')
METRICS=['trial_number','state','architecture','d_in','d_sae','k','batch_size','lr','weight_decay','seed','data_seed','training_objective','jump_bandwidth_fraction','jump_penalty',
 'relative_delta_nll_pct','relative_delta_nll_ci_low','relative_delta_nll_ci_high','kl_base_to_patched','kl_ci_low','kl_ci_high','mean_l0','qualified','sparsity_feasible_recomputed','constraint_low','constraint_high',
 'base_nll','patched_nll','delta_nll','absolute_delta_nll','nmse','mse','explained_variance','reconstruction_cosine','top1_agreement','topk_set_overlap',
 'training_dictionary_utilization','final_training_corpus_dictionary_utilization','final_training_corpus_dead_feature_fraction','final_training_corpus_rare_feature_fraction_lt10','validation_dictionary_utilization',
 'tokens_processed','optimizer_steps','unique_activation_tokens','unique_tokens_encountered','training_wall_seconds','total_trial_wall_seconds','peak_gpu_memory_bytes','checkpoint_bytes','checkpoint_sha256',
 'identity_max_abs_logit_difference','backbone_preserved','hook_equivalence_pass','production_qualified','l0_min','l0_median','l0_p95','l0_max','activation_density','worst_sequence_relative_nll_pct','worst_sequence_kl']

def build():
    DEST.mkdir(parents=True,exist_ok=True);frame=pd.read_csv(OUT/'audit/trial_audit.csv');columns=[c for c in METRICS if c in frame]
    frame[columns].to_csv(DEST/'trials_summary.csv',index=False)
    fronts=pd.read_csv(OUT/'pareto_analysis/all_frontiers.csv');fronts[['frontier']+columns].to_csv(DEST/'pareto_fronts.csv',index=False)
    for name in ['architecture_summary','hyperparameter_importance','constraint_summary','dictionary_quality_summary','training_curve_summary']:
        (DEST/f'{name}.csv').write_bytes((OUT/'audit'/f'{name}.csv').read_bytes())
    audit=json.loads((OUT/'audit/audit_summary.json').read_text());best=pd.read_csv(OUT/'audit/global_best_candidates.csv');selection=json.loads((OUT/'finalist_selection/selection.json').read_text())
    numbers=sorted(set(best.trial_number)|{c['source_trial'] for c in selection['candidates']});configurations={}
    for n in numbers:
        p=SOURCE/'trials'/f'trial_{n:04d}';configurations[str(n)]={'config':json.loads((p/'config.json').read_text()),'metrics':json.loads((p/'metrics.json').read_text())}
    (DEST/'best_configurations.json').write_text(json.dumps({'source_db_sha256':audit['db_sha256'],'global_extrema':audit['minima'],'frontiers':audit['frontiers'],
      'selected_finalists':[{'candidate':c['candidate'],'source_trial':c['source_trial'],'rationale':c['selection_rationale']} for c in selection['candidates']],
      'configurations':configurations,'production_qualified':False,'independent_confirmation':'NOT RUN'},indent=2))
    text=f'''# Completed200-trial expanded-corpus screening summary

Source:`{SOURCE}/study.db`, study `progen3_112m_layer6_benign_expanded_tpe_200`.
Read-only source database SHA256:`{audit['db_sha256']}`. Source commit inspected:`b2b753863749f4dffcc77921d217da20bf7db505`.
Export: `python -m experiments.training_convergence.convergence_67m_summary`; independent CSV-only verification: `python -m experiments.training_convergence.convergence_67m_summary --verify-only` (NumPy/pandas, no backbone/checkpoints/Optuna storage needed).

200 COMPLETE,195 technically qualified,0below5%. Source150 minimizes both NLL(5.612023%) and KL(.121096), but L064 violates strict16–32. Source140 remains the correct qualified+sparsity-constrained frontier. Filtering an existing frontier after qualification is generally unsafe, but current population-first D={{140}} agrees with the historical export.

`trials_summary.csv` contains all200 rows and exact printed floating objective/config values; missing conditional parameters stay blank. `pareto_fronts.csv` identifies AallNLL/KL, BfeasibleNLL/KL, CtechnicalNLL/KL, Dtechnical+feasibleNLL/KL, EL0/NLL, FL0/KL and GposthocNLL/KL/final inactive fraction. Filtering is applied BEFORE dominance. Equal-valued points are retained; nonfinite rows excluded per objectives. G and relaxed-boundary summaries are descriptive, not changes to frozen optimization.

Behavior:full SAE reconstruction,tuple6(block5out/block6in),no native residual; mean sequence relativeNLL=mean_i100*(patchedNLL_i−baselineNLL_i)/baselineNLL_i. KL=sequence mean KL(native||reconstructed), nats per correctly aligned next-residue target. L0=token-weighted mean count(z>0) across67,783 residue positions in256 proteins/clusters. CIs:2,000sequence/recorded-cluster bootstrap draws,seed42; exploratory selection uncertainty,not independent confirmation. Baseline/patch sequence NLL and ratio of aggregates are not interchangeable with the primary mean of sequence ratios.

Training:5,136 proteins/2,620 clusters/1,381,750 all-CLM tokens (1,361,206 residues),33,554,432 processed tokens,one full shuffled coverage before repeat,init42/data42,train-only per-dimension normalization,float32SAE,bf16ProGen3-112m revision006a4f9bde532c0813d7b7d52838b24f9f3adfb1. Conditional architectures TopK/BatchTopK/JumpReLU. Dictionary final-snapshot utilization is measured on all eligible training residues with fixed parameters and whole-protein inference pooling; cumulative optimizer-history activity and validation non-observation are separate. Rare fraction includes only0<count<10 (zeros excluded), so rare and inactive categories are disjoint.

Frozen production requirements:mean andupper95%CI<5%,L016–32,EV>=.95,KL<=.05,top1>=.85,finaltrainingutil>=.95/inactive<=.05,exactidentity,verifiedhook/frozenbackbone,>=3independentinitseeds,independentbenignconfirmation. Technical qualification alone does not imply these. All200 screening candidates fail the original5%point target. No causal promotion,steering or functional generation.

Adaptive constrained TPE and unequal architecture sampling confound importance/architecture associations. Old source data were used in historical research; reserved internal368 are not external confirmation. Dataset/normalization stayed fixed. Original caches lack exact extraction commit provenance; mapping/sample/live compatibility was verified earlier. Strict cross-process1e-6 backbone reproducibility remains unresolved; all comparisons use fresh paired same-process baselines. Saved numerical curves do not supply intermediate behavioral outcomes. No checkpoint/database/activation payloads are included here.

Files are normally Git-trackable via narrowly scoped root ignore exceptions. No force-add,commit orpush performed. All original source study artifacts remain unchanged.
'''
    (DEST/'README.md').write_text(text)

def verify():
    f=pd.read_csv(DEST/'trials_summary.csv');saved=pd.read_csv(DEST/'pareto_fronts.csv');assert len(f)==200 and f.state.eq('COMPLETE').all()
    feasible=f.mean_l0.between(16,32);qualified=f.qualified.eq(True)
    specs={'A':(['relative_delta_nll_pct','kl_base_to_patched'],None),'B':(['relative_delta_nll_pct','kl_base_to_patched'],feasible),
      'C':(['relative_delta_nll_pct','kl_base_to_patched'],qualified),'D':(['relative_delta_nll_pct','kl_base_to_patched'],qualified&feasible),
      'E':(['mean_l0','relative_delta_nll_pct'],None),'F':(['mean_l0','kl_base_to_patched'],None),'G':(['relative_delta_nll_pct','kl_base_to_patched','final_training_corpus_dead_feature_fraction'],None)}
    for label,(objectives,eligible) in specs.items():assert set(population_front(f,objectives,eligible).trial_number)==set(saved.loc[saved.frontier.eq(label)].trial_number),label
    print('CSV-only verified200 trials and frontiers A–G')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    if not a.verify_only:build()
    verify()
