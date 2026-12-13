"""Freeze reference-compatible fresh initialization jobs; never starts fullruns."""
from pathlib import Path
import json
import pandas as pd
from topk_sae.sweeps.replication import independent_config
from topk_sae.sweeps.continuation import sha256_file
from topk_sae.sweeps.study_state import atomic_json
ROOT=Path('results/20261213/sprint6a');DATA=Path('results/20261210/sprint4/data')

def main():
    lock=json.loads((ROOT/'reference_lock/reference_checkpoint_lock.json').read_text());jobs=[];cost=[];runtime=pd.read_csv(ROOT/'conventional_audit/runtime.csv').set_index('trial_number')
    for n in [140,40]:
        r=next(x for x in lock['references'] if x['trial_number']==n)
        for seed in [43,44]:
            jobs.append({'name':f'trial{n:04d}_seed{seed}','source_trial':n,'reference_sha256':r['checkpoint_sha256'],'config':independent_config(r['config'],seed)})
            training=2*runtime.loc[n,'training_interval_less_evaluation_seconds'];evaluation=4*runtime.loc[n,'full_validation_seconds']+3*runtime.loc[n,'development_seconds']+3.5*runtime.loc[n,'dictionary_seconds'];overhead=runtime.loc[n,'loading_IO_residual_seconds']*3
            cost.append({'trial_number':n,'seed':seed,'tokens':268435456,'estimated_training_seconds':training,'estimated_evaluation_seconds':evaluation,'estimated_loading_checkpoint_seconds':overhead,'total_estimated_seconds':training+evaluation+overhead,'planning_seconds20pct':1.2*(training+evaluation+overhead),'peak_memory':'NOT RECORDED for fullreplication; smoke recordedseparately'})
    manifest={'version':'20261213-v1','status':'FROZEN_BEFORE_NEWSEED_OUTCOMES','jobs':jobs,'token_budget':268435456,'total_additional_tokens':1073741824,'normalization_sha256':sha256_file(DATA/'normalization.pt'),'dataset_manifest_sha256':sha256_file(DATA/'data_manifest.json'),'init_seeds':[42,43,44],'data_seed':42,'evaluation_milestones':[33554432,50331648,67108864,100663296,134217728,201326592,268435456],'full_validation_milestones':[33554432,67108864,134217728,268435456],
    'seed42_eligibility':'Audited originalconfiguration/Xavierinit/fixeddataorder/AdamW/projection/sampling schedule. Newtrain-loop matches historical source in exactsynthetic state/optimizer/sampler/RNG parity including numerical-prefix projection. Same actualsaved33Msnapshot boundary; metricclones/RNGisolation do not change training. Existing42 counts as protocolcompatiblehistorical replicate, not newseed evidence.',
    'decoder_policy':'Historicalper-forwarddetachedcolumnnormalization, noextraoptimizerboundary/gradientprojection; specialnumericalprefix forwards8/16/24/33M preserved. Later metrics use clones andpreservedRNG. Final268Mcheckpoint, no bestseed selection.',
    'retention':'Retain7milestones+latest for featurelineage/methodologicalaudit; no rawcachecopy. Original42source pointers unchanged.',
    'confirmation':'Reserved368NOTRUN; independentinitializationrobustness is separate from finalconfirmation; all3seedindividuals/mean/SD/range versussequenceCI separately reported',
    'authorization':'Four substantialfresh runs NOTRUN; require explicituserauthorization afterreadiness.'}
    p=ROOT/'replication_preparation/replication_manifest.json'
    if p.exists():assert json.loads(p.read_text())==manifest,'Do not redefine frozen replication manifest'
    else:atomic_json(p,manifest)
    pd.DataFrame(cost).to_csv(ROOT/'replication_preparation/replication_resource_projection.csv',index=False)
    print('Frozen4fresh jobs; planninghours',sum(x['planning_seconds20pct'] for x in cost)/3600)
if __name__=='__main__':main()
