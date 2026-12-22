"""Read-only reconciliation and paired analysis of frozen finalist trajectories."""
from pathlib import Path
import json,re,copy
import numpy as np
import pandas as pd
import torch
from topk_sae.sweeps.continuation import sha256_file,validate_payload,maximum_state_difference,RestorableTrainer
from topk_sae.dataset.indexed_cache import CoverageSampler
from topk_sae.sweeps.finalist_campaign import load_design,verify_inputs
from topk_sae.sweeps.study_state import canonical_hash,atomic_json
from experiments.training_convergence.convergence_67m_diagnostics import dictionary_categories
OUT=Path('results/20261211/sprint5b');CAM=Path('results/20261211/sprint5/convergence');SOURCE=Path('topk_sae/sweeps/optuna_20261210_large_corpus');DATA=Path('results/20261210/sprint4/data');BUDGET=33554432;END=67108864


def merge_histories(original,continued,batch_size,lr):
    definition='mean squared error of train-normalized all-CLM activations, per optimizer batch'
    for frame in [original,continued]:
        if 'loss_definition' in frame and not frame.loss_definition.dropna().eq(definition).all():raise ValueError('Incompatible loss definition')
    a=original.copy();b=continued.copy();a['stage']='screening';b['stage']='continuation'
    f=pd.concat([a,b],ignore_index=True)
    for g in [a,b]:
        if g.tokens_processed.duplicated().any() or not g.tokens_processed.is_monotonic_increasing:raise ValueError('Duplicate/nonmonotone history')
        if not np.array_equal(g.tokens_processed.to_numpy(),g.optimizer_step.to_numpy()*batch_size):raise ValueError('Token/update accounting')
        if not np.allclose(g.learning_rate,lr,rtol=0,atol=1e-16):raise ValueError('Changed learning rate')
    if a.tokens_processed.iloc[-1]!=BUDGET or b.tokens_processed.iloc[0]!=BUDGET+batch_size:raise ValueError('Continuation boundary mismatch')
    if not np.array_equal(np.diff(b.optimizer_step),np.ones(len(b)-1)):raise ValueError('Missing continuation steps')
    if f.tokens_processed.duplicated().any() or not f.tokens_processed.is_monotonic_increasing:raise ValueError('Cross-stage duplicate')
    f['regularizer']=f.loss-f.normalized_reconstruction_mse
    f['loss_definition']='mean squared error of train-normalized all-CLM activations, per optimizer batch'
    return f


def paired_sequences(before,after):
    keys=['accession','source_sequence_id','cluster_id']
    if before[keys].duplicated().any() or after[keys].duplicated().any():raise ValueError('Duplicate sequence identifiers')
    f=before.merge(after,on=keys,how='outer',validate='one_to_one',suffixes=('_before','_after'),indicator=True)
    if not f._merge.eq('both').all() or len(before)!=len(after):raise ValueError('Mismatched sequence support')
    if not f.n_target_residues_before.eq(f.n_target_residues_after).all():raise ValueError('Residue target mismatch')
    for c in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched','base_nll','nmse','explained_variance','top1_agreement']:
        f[c+'_change']=f[c+'_after']-f[c+'_before']
    return f.drop(columns='_merge')


def paired_bootstrap(values,clusters,draws=2000,seed=42):
    values=np.asarray(values,dtype=float);clusters=np.asarray(clusters)
    if len(values)!=len(clusters) or not len(values) or not np.isfinite(values).all() or pd.isna(clusters).any():raise ValueError('Invalid paired data')
    unique=np.unique(clusters);groups=[values[clusters==x] for x in unique];sums=np.array([g.sum() for g in groups]);counts=np.array([len(g) for g in groups]);rng=np.random.default_rng(seed)
    samples=rng.integers(len(groups),size=(draws,len(groups)));means=sums[samples].sum(1)/counts[samples].sum(1)
    return float(values.mean()),float(np.quantile(means,.025)),float(np.quantile(means,.975))


def feature_transitions(a,b):
    a=np.asarray(a);b=np.asarray(b)
    if a.shape!=b.shape:raise ValueError('Feature width mismatch')
    ca=dictionary_categories(a);cb=dictionary_categories(b)
    return [{'before':x,'after':y,'n_features':int((ca[x]&cb[y]).sum()),'dictionary_fraction':float((ca[x]&cb[y]).mean())} for x in ca for y in cb]


def production_distances(m):
    specs=[('mean_relative_nll','relative_delta_nll_pct',5,'strict_upper'),('upper_ci','relative_delta_nll_ci_high',5,'strict_upper'),('l0_lower','mean_l0',16,'lower'),('l0_upper','mean_l0',32,'upper'),('explained_variance','explained_variance',.95,'lower'),('KL','kl_base_to_patched',.05,'upper'),('top1','top1_agreement',.85,'lower'),('final_utilization','final_training_corpus_dictionary_utilization',.95,'lower'),('inactive','final_training_corpus_dead_feature_fraction',.05,'upper'),('identity','identity_max_abs_logit_difference',0,'upper'),('hook','hook_equivalence_pass',1,'lower'),('backbone','backbone_preserved',1,'lower')]
    rows=[]
    for name,key,target,direction in specs:
        value=float(m[key]);margin=value-target if direction=='lower' else target-value
        rows.append({'criterion':name,'metric':key,'observed':value,'target':target,'target_direction':direction,'signed_margin':margin,'status':'PASS' if (margin>0 if direction=='strict_upper' else margin>=0) else 'FAIL'})
    for name in ['independent_seeds','independent_confirmation']:rows.append({'criterion':name,'status':'NOT RUN','observed':None,'target':None,'signed_margin':None})
    return rows


def compact_history(full,maximum_continued_points=512):
    pieces=[]
    for _,g in full.groupby('trial_number'):
        for stage,h in g.groupby('stage',sort=False):
            count=len(h) if stage=='screening' else min(maximum_continued_points,len(h))
            indices=np.unique(np.r_[0,np.linspace(0,len(h)-1,count).astype(int),len(h)-1])
            pieces.append(h.iloc[indices])
    return pd.concat(pieces)


def development_changes():
    rows=[]
    for number in [140,150,40,38,118]:
        directory=CAM/f'trial_{number:04d}'
        a=pd.read_csv(directory/'evaluation_50331648/development_sequence_metrics.csv')
        b=pd.read_csv(directory/'evaluation_67108864/development_sequence_metrics.csv')
        paired=paired_sequences(a,b)
        for metric in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched','nmse']:
            mean,lo,hi=paired_bootstrap(paired[metric+'_change'] if metric+'_change' in paired else paired[metric+'_after']-paired[metric+'_before'],paired.cluster_id)
            rows.append({'trial_number':number,'cohort':'development32','from_tokens':50331648,'to_tokens':END,'metric':metric,'paired_mean_change':mean,'ci_low':lo,'ci_high':hi,'n_sequences':len(paired),'scope':'exploratory selected development, not validation or confirmation'})
    pd.DataFrame(rows).to_csv(OUT/'paired/development_checkpoint_changes.csv',index=False)


def main():
    torch.set_num_threads(4)
    selection,protocol=load_design();manifest=verify_inputs();design=canonical_hash({'selection':selection,'protocol':protocol,'manifest':manifest})
    status=json.loads((CAM/'status.json').read_text());ready=json.loads((CAM/'readiness.json').read_text());assert status['process_status']=='COMPLETE_TO_REQUESTED_STAGE' and status['target_total_tokens']==END
    assert design==status['design_hash']==ready['design_hash']
    for name,h in ready['source_sha256'].items():assert sha256_file(name)==h
    # Read every report in full; reconcile all ten exact JSON milestone records below.
    reports={str(p):p.read_text() for p in Path('project_reports').glob('*.md')};report=reports['project_reports/PROJECT_UPDATE_121126.md']
    milestones=re.findall(r'<!-- Sprint5 milestone trial(\d+) tokens(\d+) source([a-f0-9]+) -->.*?```json\n(.*?)\n```',report,re.S);report_map={(int(n),int(t)):(h,json.loads(body)) for n,t,h,body in milestones};assert len(report_map)==10 and len(milestones)==10
    norm=torch.load(DATA/'normalization.pt',weights_only=False);n_tokens=manifest.get('training_tokens',1381750)
    assert pd.read_csv(DATA/'train_index.csv').valid_token_count.sum()==n_tokens
    cohorts={'validation':pd.read_csv(DATA/'validation_cohort.csv'),'development':pd.read_csv(DATA/'budget_development_cohort.csv')}
    audits=[];hashes=[];histories=[];prefix=[];metrics_rows=[];pairedrows=[];effects=[];dictrows=[];transitions=[];distributions=[];tails=[];familyrows=[];correlations=[];runtime=[];qualification=[];lineages=[]
    previous_end=pd.Timestamp(status['launch_utc']);configurations=[]
    for chosen in selection['candidates']:
        number=chosen['source_trial'];d=CAM/f'trial_{number:04d}';old=SOURCE/'trials'/f'trial_{number:04d}';c=chosen['config'];configurations.append({'source_trial':number,'config':c,'source_checkpoint_sha256':chosen['source_checkpoint_sha256']})
        original=chosen['source_metrics'];assert sha256_file(chosen['source_checkpoint'])==chosen['source_checkpoint_sha256']
        a=pd.read_csv(old/'training_history.csv');b=pd.read_csv(d/'training_history.csv');f=merge_histories(a,b,c['batch_size'],c['lr']);assert f.tokens_processed.iloc[-1]==END
        f['trial_number']=number;histories.append(f);f.to_csv(OUT/'histories'/f'trial_{number:04d}_full_history.csv',index=False)
        z=pd.read_csv(old/'validation_history.csv');z['trial_number']=number;z['cohort']='fixed4096-activation-prefix';prefix.append(z)
        payload=torch.load(d/'latest.pt',map_location='cpu',mmap=True,weights_only=False);validate_payload(payload,n_tokens)
        assert payload['config']==c and payload['tokens_processed']==END and payload['protocol_hash']==design
        assert torch.equal(payload['input_mean'],norm['input_mean']) and torch.equal(payload['input_std'],norm['input_std'])
        provenance=payload['continuation_provenance'];assert provenance['source_trial']==number and provenance['source_checkpoint_sha256']==chosen['source_checkpoint_sha256'] and provenance['dataset_manifest_sha256']==sha256_file(DATA/'data_manifest.json') and provenance['normalization_sha256']==manifest['normalization_sha256']
        entry=next(x for x in status['candidates'] if x['source_trial']==number);assert entry['checkpoint_sha256']==sha256_file(d/'latest.pt')
        source=torch.load(chosen['source_checkpoint'],map_location='cpu',mmap=True,weights_only=False);assert payload['backbone_fingerprint']==source['backbone_fingerprint'];sampler=CoverageSampler(n_tokens,42);sampler.load_state_dict(copy.deepcopy(source['coverage_sampler']))
        sample_hashes=[]
        import hashlib
        for _ in range(len(b)):sample_hashes.append(hashlib.sha256(sampler.next(c['batch_size']).tobytes()).hexdigest())
        assert sample_hashes==b.sample_indices_sha256.tolist() and maximum_state_difference(sampler.state_dict(),payload['coverage_sampler'])==0
        restored=RestorableTrainer.restore(payload,n_tokens,expected_mean=norm['input_mean'],expected_std=norm['input_std']);assert maximum_state_difference(restored.model.state_dict(),payload['model_state_dict'])==0 and maximum_state_difference(restored.optimizer.state_dict(),payload['optimizer_state_dict'])==0;del restored
        snapshots=[(BUDGET,original,np.load(old/'final_dictionary_diagnostics.npz'))];latestmetrics=None
        eval_seconds=0.;intermediate_seconds=0.
        for token in [50331648,END]:
            dest=d/f'evaluation_{token}';checkpoint=d/f'milestone_{token}.pt';digest=sha256_file(checkpoint);m=json.loads((dest/'metrics.json').read_text());complete=json.loads((dest/'evaluation_complete.json').read_text());assert complete['tokens']==token
            assert report_map[(number,token)]==(chosen['source_checkpoint_sha256'],m)
            cp=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False);validate_payload(cp,n_tokens);assert cp['tokens_processed']==token and cp['config']==c and cp['protocol_hash']==design
            assert cp['backbone_fingerprint']==payload['backbone_fingerprint'] and torch.equal(cp['input_mean'],norm['input_mean']) and torch.equal(cp['input_std'],norm['input_std'])
            if token==END:
                for field in ['model_state_dict','optimizer_state_dict','coverage_sampler','training_firing_counts']:assert maximum_state_difference(cp[field],payload[field])==0
            for cohort,v in m.items():
                seq=pd.read_csv(dest/f'{cohort}_sequence_metrics.csv');expected=cohorts[cohort]
                assert set(seq.accession)==set(expected.accession) and seq.cluster_id.nunique()==len(seq) and int(seq.n_target_residues.sum())==int(expected.residue_count.sum())
                assert v['checkpoint_sha256']==digest and v['source_checkpoint_sha256']==chosen['source_checkpoint_sha256']
                assert v['identity_max_abs_logit_difference']==0 and v['hook_equivalence_pass'] and v['backbone_preserved']
                for key,column in [('relative_delta_nll_pct','relative_nll_degradation_pct'),('kl_base_to_patched','kl_base_to_patched'),('nmse','nmse')]:assert np.isclose(v[key],seq[column].mean(),atol=1e-10)
                diagnostic=np.load(dest/f'{cohort}_dictionary_diagnostics.npz');assert np.isclose(diagnostic['token_l0'].mean(),v['mean_l0'],atol=1e-12)
                metrics_rows.append({'trial_number':number,'cohort':cohort,'tokens':token,**v});eval_seconds+=v['validation_wall_seconds']
                if token==50331648:intermediate_seconds+=v['validation_wall_seconds']
            eval_seconds+=m['development']['final_dictionary_evaluation_seconds']
            if token==50331648:intermediate_seconds+=m['development']['final_dictionary_evaluation_seconds']
            snapshots.append((token,m['development'],np.load(dest/'final_dictionary.npz')));hashes.append({'trial_number':number,'tokens':token,'path':str(checkpoint),'sha256':digest,'status':'PASS'})
            if token==END:latestmetrics=m['validation'];candidate_end=pd.Timestamp(complete['completed_utc'])
        metrics_rows.append({'trial_number':number,'cohort':'validation','tokens':BUDGET,**original})
        window=(candidate_end-previous_end).total_seconds();previous_end=candidate_end
        train_interval=float(b.elapsed_invocation_seconds.iloc[-1]-b.elapsed_invocation_seconds.iloc[0]);train_estimate=max(0.,train_interval-intermediate_seconds)
        runtime.append({'trial_number':number,'observed_candidate_window_seconds':window,'observed_step_interval_seconds':train_interval,'recorded_evaluation_seconds':eval_seconds,'training_interval_less_evaluation_seconds':train_estimate,'additional_tokens':BUDGET,'approx_tokens_per_second':BUDGET/train_estimate,'timing_scope':'training interval subtracts saved intermediate evaluation clocks; includes periodic checkpoint/I-O, excludes first update; candidate windows include load/hash/checkpoint/eval overhead','peak_memory_bytes':None,'memory_scope':'not recorded for completed campaign; earlier smoke peak is not campaign peak'})
        before=pd.read_csv(old/'sequence_metrics.csv');after=pd.read_csv(d/f'evaluation_{END}/validation_sequence_metrics.csv');paired=paired_sequences(before,after);paired['trial_number']=number;paired=paired.merge(cohorts['validation'][['accession','family','functional_groups','length']],on='accession',validate='one_to_one');pairedrows.append(paired)
        effect={'trial_number':number,'additional_tokens':BUDGET,'additional_updates':BUDGET//c['batch_size'],'observed_candidate_window_seconds':window}
        for key in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched']:
            mean,low,high=paired_bootstrap(paired[key+'_change'],paired.cluster_id);effect[key+'_change']=mean;effect[key+'_change_ci_low']=low;effect[key+'_change_ci_high']=high
        effect.update(nll_improvement_pp=original['relative_delta_nll_pct']-latestmetrics['relative_delta_nll_pct'],nll_relative_reduction_pct=100*(original['relative_delta_nll_pct']-latestmetrics['relative_delta_nll_pct'])/original['relative_delta_nll_pct'],kl_relative_reduction_pct=100*(original['kl_base_to_patched']-latestmetrics['kl_base_to_patched'])/original['kl_base_to_patched'],baseline_mean_drift=float(paired.base_nll_change.mean()),baseline_max_abs_drift=float(paired.base_nll_change.abs().max()))
        effect['nll_improvement_pp_per_million_tokens']=effect['nll_improvement_pp']/(BUDGET/1e6);effect['nll_improvement_pp_per_1000_updates']=effect['nll_improvement_pp']/(effect['additional_updates']/1000);effect['nll_improvement_pp_per_minute_window']=effect['nll_improvement_pp']/(window/60)
        for key in ['nmse','explained_variance','top1_agreement','mean_l0','final_training_corpus_dictionary_utilization','final_training_corpus_dead_feature_fraction','final_training_corpus_rare_feature_fraction_lt10']:effect[key+'_change']=latestmetrics[key]-original[key]
        effects.append(effect)
        for row in production_distances(latestmetrics):qualification.append({'trial_number':number,**row})
        for stage,g in [('before',before),('after',after)]:
            row={'trial_number':number,'stage':stage,'n_sequences':len(g),'n_clusters':g.cluster_id.nunique(),'fraction_improved':float(paired.relative_nll_degradation_pct_change.lt(0).mean()),'fraction_worsened':float(paired.relative_nll_degradation_pct_change.gt(0).mean())}
            for key in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched']:
                for q in [.5,.9,.95,1]:row[f'{key}_q{q}']=g[key].quantile(q)
            row['fraction_degradation_gt10']=g.relative_nll_degradation_pct.gt(10).mean();row['fraction_degradation_gt50']=g.relative_nll_degradation_pct.gt(50).mean();tails.append(row)
        for family,g in paired.groupby('family',dropna=False):
            if len(g)>=5:familyrows.append({'trial_number':number,'family':family,'n_sequences':len(g),'n_clusters':g.cluster_id.nunique(),'mean_change_relative_nll':g.relative_nll_degradation_pct_change.mean(),'mean_change_absolute_nll':g.delta_nll_change.mean(),'mean_change_kl':g.kl_base_to_patched_change.mean(),'descriptive_only':True})
        for x in ['base_nll_before','length','nmse_change','top1_agreement_change']:
            for y in ['relative_nll_degradation_pct_change','delta_nll_change']:correlations.append({'trial_number':number,'x':x,'y':y,'spearman':paired[x].corr(paired[y],method='spearman'),'n_sequences':len(paired)})
        previous=None;prevtoken=None
        for token,m,arrays in snapshots:
            counts=arrays['final_training_feature_firing_counts'];mass=arrays['final_training_feature_activation_sum'];cats=dictionary_categories(counts);residues=m['final_training_corpus_residue_tokens'];assert residues==1361206 and len(counts)==c['d_sae']
            for key,value in [('final_training_corpus_dictionary_utilization',(counts>0).mean()),('final_training_corpus_dead_feature_fraction',cats['inactive'].mean()),('final_training_corpus_rare_feature_fraction_lt10',cats['rare_1_to_9'].mean())]:assert np.isclose(m[key],value,atol=1e-12)
            shares=mass/mass.sum();active=counts>0
            dr={'trial_number':number,'tokens':token,'width':len(counts),'utilization':float(active.mean()),'inactive':float(cats['inactive'].mean()),'rare':float(cats['rare_1_to_9'].mean()),'supported':float(cats['supported_ge10'].mean()),'top1pct_mass_share':float(np.sort(shares)[-max(1,int(np.ceil(len(counts)*.01))):].sum()),'effective_mass_features':float(1/(shares**2).sum()),'active_n':int(active.sum()),'conditional_magnitude_mean_active':float((mass[active]/counts[active]).mean()),'cumulative_training_utilization':m['training_dictionary_utilization']};dictrows.append(dr)
            for q in np.linspace(0,1,101):distributions.append({'trial_number':number,'tokens':token,'quantile':q,'prevalence':float(np.quantile(counts/residues,q)),'conditional_magnitude_active':float(np.quantile(mass[active]/counts[active],q))})
            if previous is not None:
                for row in feature_transitions(previous,counts):transitions.append({'trial_number':number,'from_tokens':prevtoken,'to_tokens':token,**row})
            previous=counts;prevtoken=token
        all_counts=[v[2]['final_training_feature_firing_counts'] for v in snapshots]
        masks=[v>0 for v in all_counts]
        lineages.append({'trial_number':number,'width':c['d_sae'],'active_all3':int(np.logical_and.reduce(masks).sum()),'inactive_all3':int(np.logical_and.reduce([~v for v in masks]).sum()),
          'active_before_after':int((masks[0]&masks[-1]).sum()),'became_inactive_endpoint':int((masks[0]&~masks[-1]).sum()),'became_active_endpoint':int((~masks[0]&masks[-1]).sum()),'inactive_both_endpoints':int((~masks[0]&~masks[-1]).sum())})
        for row in feature_transitions(all_counts[0],all_counts[-1]):transitions.append({'trial_number':number,'from_tokens':BUDGET,'to_tokens':END,**row})
        audits.append({'trial_number':number,'status':'PASS','source_tokens':BUDGET,'final_tokens':END,'source_steps':BUDGET//c['batch_size'],'final_steps':payload['step'],'source_history_rows':len(a),'continued_history_rows':len(b),'sampler_all_batch_hashes_verified':True,'CPU_restore_exact':True,'same_process_identity':0.,'report_milestones_match':True})
        del payload,source
    outputs={'audit/candidate_audit':audits,'audit/checkpoint_hashes':hashes,'histories/prefix_development':pd.concat(prefix),'histories/checkpoint_metrics':metrics_rows,'paired/paired_sequence_changes':pd.concat(pairedrows),'paired/paired_checkpoint_changes':effects,'dictionary/dictionary_utilization_summary':dictrows,'dictionary/feature_transition_summary':transitions,'dictionary/distribution_quantiles':distributions,'dictionary/feature_lineage_summary':lineages,'paired/sequence_tail_summary':tails,'paired/family_changes':familyrows,'paired/associations':correlations,'audit/runtime':runtime,'audit/production_qualification':qualification}
    for path,rows in outputs.items():pd.DataFrame(rows).to_csv(OUT/(path+'.csv'),index=False)
    full=pd.concat(histories);compact_history(full).to_csv(OUT/'histories/training_curve_summary.csv',index=False)
    atomic_json(OUT/'audit/campaign_audit.json',{'status':'PASS','commit':__import__('subprocess').check_output(['git','rev-parse','HEAD'],text=True).strip(),'actual_campaign_wall_seconds':status['elapsed_seconds'],'candidate_count':5,'milestones_verified':10,'all_source_fingerprints_match':True,'all_report_milestones_reconcile':True,'all_history_batch_sample_hashes_match':True,'reserved_outcomes_accessed':False,'design_hash':design,'normalization_sha256':manifest['normalization_sha256'],'no_convergence_pass_claim':True,'backbone_cross_process_equality_claim':False})
    atomic_json(OUT/'audit/candidate_configurations.json',{'candidates':configurations,'normalization_sha256':manifest['normalization_sha256'],'design_hash':design,'training_tokens_per_pass':n_tokens})
    development_changes()
    print(pd.DataFrame(effects)[['trial_number','nll_improvement_pp','relative_nll_degradation_pct_change_ci_low','relative_nll_degradation_pct_change_ci_high','final_training_corpus_dictionary_utilization_change']].to_string(index=False))
if __name__=='__main__':main()
