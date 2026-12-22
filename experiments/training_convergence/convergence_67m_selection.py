"""Freeze representative finalists and controlled protocols before new training outcomes."""
from pathlib import Path
import json
import pandas as pd
from topk_sae.sweeps.study_state import atomic_json
OUT=Path('results/20261211/sprint5');SOURCE=Path('topk_sae/sweeps/optuna_20261210_large_corpus')

def main():
    target=OUT/'finalist_selection/selection.json'
    if target.exists():raise FileExistsError('Finalist selection already frozen')
    f=pd.read_csv(OUT/'audit/trial_audit.csv');valid=f[f.qualified&f.mean_l0.between(16,32)]
    b=int(f.nsmallest(1,'relative_delta_nll_pct').trial_number.iloc[0])
    c=int(valid[valid.relative_delta_nll_pct.lt(10)&valid.kl_base_to_patched.lt(.2)].nlargest(1,'final_training_corpus_dictionary_utilization').trial_number.iloc[0])
    d=int(valid[valid.d_sae.le(8192)].nsmallest(1,'relative_delta_nll_pct').trial_number.iloc[0])
    e=int(valid[valid.architecture.eq('batchtopk')&valid.final_training_corpus_dictionary_utilization.ge(.95)].nsmallest(1,'relative_delta_nll_pct').trial_number.iloc[0])
    selections=[('A',140,'Reported qualified constrained Pareto reference; strongest feasible fidelity, low final dictionary use.'),
      ('B',b,'Global best NLL/KL diagnostic; denser than production L0 constraint, cannot qualify while L0>32.'),
      ('C',c,'Feasible NLL<10/KL<.2 region with highest final training utilization; test fidelity versus dictionary quality.'),
      ('D',d,'Best feasible lower-width<=8192 reference; test useful lower-cost capacity tradeoff.'),
      ('E',e,'Feasible BatchTopK alternative with>=95% final training utilization; explicit architecture/quality question, not controlled superiority.')]
    candidates=[]
    for label,number,rationale in selections:
        config=json.loads((SOURCE/'trials'/f'trial_{number:04d}'/'config.json').read_text());metrics=json.loads((SOURCE/'trials'/f'trial_{number:04d}'/'metrics.json').read_text())
        candidates.append({'candidate':label,'source_trial':number,'selection_rationale':rationale,'config':config,'source_metrics':metrics,
          'source_checkpoint':metrics['checkpoint_path'],'source_checkpoint_sha256':metrics['checkpoint_sha256'],
          'role':'diagnostic dense reference' if label=='B' else 'sparsity-feasible finalist development','seed':42})
    atomic_json(target,{'frozen_before_new_training_outcomes':True,'no_reserved_outcomes_accessed':True,'candidates':candidates,
       'selection_population':'read-only complete200-trial audit; point estimates exploratory, not confirmation',
       'rejected_alternatives':'Highest-utilization source5 is outside L0 band with NLL42.64%. Source114 offers negligible utilization gain over118 but worse NLL/KL. JumpReLU retained in full summaries but not finalist campaign given observed utilization/competitiveness; no controlled architecture inferiority conclusion. Similar neighboring TopK configurations omitted as redundant.',
       'production_quality':'all original frozen criteria unchanged; no selected candidate currently qualifies'})
    budgets=[50331648,67108864,100663296,134217728,201326592,268435456]
    protocol={'version':'20261211-v1','source_token_budget':33554432,'candidate_order':[x['source_trial'] for x in candidates],
      'target_token_milestones':budgets,'default_next_stage_total_tokens':67108864,
      'hypothesis':'Longer training may improve behavioral fidelity; does not assume threshold attainment or convergence.',
      'held_fixed':'Exact per-candidate source architecture,lr,batch,weight decay,objective,normalization,train corpus,seed42/data-order42; full reconstruction tuple6; all frozen masks/metrics.',
      'development_evaluation':'existing frozen32-protein budget_development cohort every milestone',
      'sweep_validation_evaluation_milestones':[67108864,134217728,268435456],
      'dictionary_evaluation':'fixed parameters on full1,361,206 eligible training residues at every milestone, whole-protein inference pooling',
      'evaluation_isolation':'Evaluate cloned SAE and preserve RNG; training model/optimizer/sampler are not changed by metrics.',
      'checkpoint_selection':'retain all prescribed milestones; no reserved final outcomes or favorable-seed selection',
      'stop':'SIGTERM at optimizer boundary, atomic exact recovery; nonfinite training/global protocol failure aborts; no arbitrary favorable-result stopping',
      'authorized_execution':'CPU and short methodological smokes only executed directly. Long five-configuration convergence stages require user launch, no broad Optuna sweep.',
      'confirmation':'NOT RUN until candidate/budget/seed protocol and checkpoint hashes locked; reserved internal368 distinct from external confirmation'}
    atomic_json(OUT/'convergence/protocol.json',protocol)
    atomic_json(OUT/'optimizer_step_controls/design.json',{'status':'FROZEN BEFORE CONTROL OUTCOMES','source_trial':140,'init_seed':42,'data_order_seed':42,
      'common_settings':'source140 exact hyperparameters except explicit batch-size contrasts; fresh training, no nominal continuation across changed batch',
      'conditions':[{'name':'b1024_u256','batch_size':1024,'updates':256,'tokens':262144},{'name':'b4096_u64','batch_size':4096,'updates':64,'tokens':262144},{'name':'b4096_u256','batch_size':4096,'updates':256,'tokens':1048576}],
      'equal_token_comparison':['b1024_u256','b4096_u64'],'equal_update_comparison':['b1024_u256','b4096_u256'],
      'evaluation':'fixed eight development proteins + final training-corpus dictionary snapshot; no final outcomes',
      'scope':'short local optimization dynamics only; not evidence of converged batch superiority; no gradient accumulation/microbatch substitution'})
    atomic_json(OUT/'seed_replications/protocol.json',{'status':'CONDITIONAL NOT RUN','init_seeds':[42,43,44],'data_seed':42,
      'trigger':'after staged convergence chooses common budget and candidate set; freeze before seed outcomes; do not optimize seed',
      'report':'all seeds,mean/SD/range separately from sequence-bootstrap CI; no best-seed-only claims'})
    atomic_json(OUT/'independent_confirmation/protocol.json',{'status':'NOT RUN','cohort':'368 frozen reserved internal benign proteins',
      'prerequisites':'locked architecture,hyperparameters,normalization,corpus,budget,checkpoint-selection,>=3 seeds,metrics and all original thresholds; store checkpoint SHAs before accessing outcomes',
      'independence_scope':'internal reserved cohort, not genuinely untouched external confirmation','no_outcomes_accessed':True})
    print('Frozen candidates',[(x['candidate'],x['source_trial']) for x in candidates])
if __name__=='__main__':main()
