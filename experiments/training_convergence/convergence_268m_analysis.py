"""Versioned134M audit, paired effects and frozen268M decision; no training launch."""
from pathlib import Path
import json,re,copy,hashlib,subprocess,fcntl
import numpy as np
import pandas as pd
import torch
from analysis.statistics.convergence_statistics import merge_histories,paired_sequences,paired_bootstrap,feature_transitions,production_distances,compact_history
from experiments.training_convergence.convergence_67m_diagnostics import dictionary_categories
from analysis.dictionary.dictionary_structure import normalize_directions
from topk_sae.sweeps.continuation import sha256_file,validate_payload,maximum_state_difference,RestorableTrainer
from topk_sae.dataset.indexed_cache import CoverageSampler
from topk_sae.sweeps.finalist_campaign import load_design,verify_inputs
from topk_sae.sweeps.study_state import canonical_hash,atomic_json
OUT=Path('results/20261211/sprint5c');CAM=Path('results/20261211/sprint5/convergence');SOURCE=Path('topk_sae/sweeps/optuna_20261210_large_corpus');DATA=Path('results/20261210/sprint4/data');B0=33554432;B1=67108864;B2=134217728;MILESTONES=[50331648,B1,100663296,B2]
PROTOCOL=Path('results/20261211/sprint5b/protocols/subsequent_budget_decision.json')


def gate_conditions(m,e,extra_valid=True):
    """Original frozen point/CI/utilization/sparsity criteria, no rounded tests."""
    specs=[('nll_improvement_pp',e.get('nll_improvement_pp'),.25,'lower'),('nll_change_ci_high',e.get('relative_nll_degradation_pct_change_ci_high'),0,'strict_upper'),('kl_reduction',-e['kl_base_to_patched_change'] if e.get('kl_base_to_patched_change') is not None else None,.003,'lower'),('kl_change_ci_high',e.get('kl_base_to_patched_change_ci_high'),0,'strict_upper'),('utilization_change',e.get('final_training_corpus_dictionary_utilization_change'),-.02,'lower'),('l0_lower',m.get('mean_l0'),16,'lower'),('l0_upper',m.get('mean_l0'),32,'upper'),('identity',m.get('identity_max_abs_logit_difference'),0,'equal'),('hook',m.get('hook_equivalence_pass'),1,'lower'),('backbone',m.get('backbone_preserved'),1,'lower'),('numerical_validity',extra_valid,1,'lower')]
    rows=[]
    for name,value,target,direction in specs:
        valid=value is not None and np.isfinite(float(value));margin=(float(value)-target if direction=='lower' else -abs(float(value)-target) if direction=='equal' else target-float(value)) if valid else np.nan
        state='INCONCLUSIVE' if not valid else ('PASS' if (margin>0 if direction=='strict_upper' else margin>=0) else 'FAIL')
        rows.append({'criterion':name,'observed':value,'required':target,'direction':direction,'signed_margin':margin,'status':state,'evidence':'paired/paired_checkpoint_changes.csv; histories/checkpoint_metrics.csv'})
    state='INCONCLUSIVE' if any(r['status']=='INCONCLUSIVE' for r in rows) else ('PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL')
    return rows,state


def replay_sample_stream(source_state,history,batch_size,boundary=None):
    sampler=CoverageSampler(source_state['n'],42);sampler.load_state_dict(copy.deepcopy(source_state));captured=None
    for row in history.itertuples():
        actual=hashlib.sha256(sampler.next(batch_size).tobytes()).hexdigest()
        if actual!=row.sample_indices_sha256:raise ValueError('Sample stream hash mismatch')
        if boundary is not None and row.tokens_processed==boundary:captured=copy.deepcopy(sampler.state_dict())
    return sampler,captured,len(history)


def drift_diagnostics(p):
    native=p.base_nll_after-p.base_nll_before;relative=100*native/p.base_nll_before
    common_denominator=100*(p.delta_nll_after-p.delta_nll_before)/p.base_nll_before
    common_native=100*(p.patched_nll_after-p.patched_nll_before)/p.base_nll_before
    return pd.DataFrame({'accession':p.accession,'source_sequence_id':p.source_sequence_id,'cluster_id':p.cluster_id,'native_nll_drift':native,'native_abs_drift':native.abs(),'native_relative_drift_pct':relative,'primary_relative_change':p.relative_nll_degradation_pct_change,'common_denominator_change':common_denominator,'common_native_change':common_native,'denominator_component':p.relative_nll_degradation_pct_change-common_denominator})


def lineage_counts(counts):
    a=np.stack(counts);active=a>0;states=np.where(a==0,0,np.where(a<10,1,2));changes=(states[1:]!=states[:-1]).sum(0)
    recovered=(a[2]==0)&(a[4]>0)
    return {'persistent_inactive_all5':int((~active).all(0).sum()),'persistent_supported_all5':int((a>=10).all(0).sum()),'persistent_active_all5':int(active.all(0).sum()),'repeated_state_changes_ge2':int((changes>=2).sum()),'reactivated_67_to134':int(recovered.sum()),'recovered_rare_at134':int((recovered&(a[4]<10)).sum()),'recovered_supported_at134':int((recovered&(a[4]>=10)).sum()),'recovered_active_at100':int((recovered&active[3]).sum()),'recovered_previously_active33_or50':int((recovered&(active[0]|active[1])).sum()),'active67_lost_at134':int((active[2]&~active[4]).sum()),'rare67_supported134':int(((states[2]==1)&(states[4]==2)).sum()),'supported67_rare134':int(((states[2]==2)&(states[4]==1)).sum()),'supported67_inactive134':int(((states[2]==2)&(states[4]==0)).sum())}


def runtime_projection(frame):
    f=frame.copy();f['projected_training_seconds']=2*f.training_interval_less_evaluation_seconds
    f['projected_candidate_seconds']=f.projected_training_seconds+f.recorded_evaluation_seconds+f.loading_IO_residual_seconds
    return f


def supplemental_summaries():
    metrics=pd.read_csv(OUT/'histories/checkpoint_metrics.csv');drift=pd.read_csv(OUT/'numerical_repeatability/per_sequence_drift.csv');summary=pd.read_csv(OUT/'numerical_repeatability/numerical_repeatability_summary.csv').set_index('trial_number')
    paired=pd.read_csv(OUT/'paired/paired_sequence_changes.csv')
    for n,g in drift.groupby('trial_number'):
        summary.loc[n,'mean_relative_native_drift_pct']=g.native_relative_drift_pct.mean()
        summary.loc[n,'max_abs_relative_native_drift_pct']=g.native_relative_drift_pct.abs().max()
        summary.loc[n,'abs_relative_native_drift_q95']=g.native_relative_drift_pct.abs().quantile(.95)
        f=paired[paired.trial_number.eq(n)]
        values=100*(f.patched_nll_after-f.base_nll_before)/f.base_nll_before
        mean,lo,hi=paired_bootstrap(values,f.cluster_id)
        summary.loc[n,'common_native_latest_relative_nll_mean']=mean
        summary.loc[n,'common_native_latest_relative_nll_ci_low']=lo
        summary.loc[n,'common_native_latest_relative_nll_ci_high']=hi
    summary.reset_index().to_csv(OUT/'numerical_repeatability/numerical_repeatability_summary.csv',index=False)
    associations=[]
    for (cohort,tokens),g in metrics.groupby(['cohort','tokens']):
        for x,y in [('nmse','relative_delta_nll_pct'),('explained_variance','relative_delta_nll_pct'),('reconstruction_cosine','kl_base_to_patched'),('relative_error_l2','kl_base_to_patched')]:associations.append({'cohort':cohort,'tokens':tokens,'x':x,'y':y,'n_candidates':len(g),'spearman_descriptive':g[x].corr(g[y],method='spearman'),'scope':'cross-candidate at fixed cohort/checkpoint; adaptive configurations differ; no independent causal inference'})
    pd.DataFrame(associations).to_csv(OUT/'convergence/cross_candidate_associations.csv',index=False)
    recovered=pd.read_csv(OUT/'dictionary_dynamics/recovered_features.csv');rows=[]
    for n in [140,150,40,38,118]:
        g=recovered[recovered.trial_number.eq(n)];r={'trial_number':n,'recovered_n':len(g),'supported_at100_and134_n':int((g.count100.ge(10)&g.count134.ge(10)).sum())}
        for col in ['count134','prevalence134','conditional_magnitude134']:
            for q in [.05,.5,.95]:r[f'{col}_q{q}']=g[col].quantile(q) if len(g) else None
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT/'dictionary_dynamics/recovered_support_summary.csv',index=False)
    gates=pd.read_csv(OUT/'continuation_decision/continuation_gate_results.csv');gates['contextual_candidate_gate']=np.where(gates.formal_candidate_gate.eq('PASS')&gates.development_nll_change.gt(0),'INCONCLUSIVE',gates.formal_candidate_gate);gates.to_csv(OUT/'continuation_decision/continuation_gate_results.csv',index=False)
    tiers=[]
    for r in metrics[metrics.cohort.eq('validation')&metrics.tokens.eq(B2)].itertuples():
        rows=production_distances(r._asdict());measured=[x for x in rows if x['status']!='NOT RUN'];tiers.append({'trial_number':r.trial_number,'technical_qualified':r.qualified,'sparsity_feasible':16<=r.mean_l0<=32,'mean_NLL_point_target':r.relative_delta_nll_pct<5,'upper_NLL_CI_target':r.relative_delta_nll_ci_high<5,'all_measured_targets_met':all(x['status']=='PASS' for x in measured),'independent_seeds':'NOT RUN','independent_confirmation':'NOT RUN','overall_production_ready':False})
    pd.DataFrame(tiers).to_csv(OUT/'production_qualification/qualification_tiers.csv',index=False)


def main():
    torch.set_num_threads(4);selection,protocol=load_design();manifest=verify_inputs();design=canonical_hash({'selection':selection,'protocol':protocol,'manifest':manifest});frozen=json.loads(PROTOCOL.read_text());protocolsha=sha256_file(PROTOCOL)
    expected_phrase='>=0.25pp primary NLL improvement';assert expected_phrase in frozen['conditional268M_recommendation'] and 'KL decreases>=0.003' in frozen['conditional268M_recommendation'] and 'loss<=0.02' in frozen['conditional268M_recommendation']
    status=json.loads((CAM/'status.json').read_text());ready=json.loads((CAM/'readiness.json').read_text());assert status['process_status']=='COMPLETE_TO_REQUESTED_STAGE' and status['target_total_tokens']==B2 and status['design_hash']==design==ready['design_hash']
    assert not subprocess.run(['ps','-p',str(status['PID']),'-o','args='],capture_output=True,text=True).stdout.strip()
    with (CAM/'study.lock').open('r') as stream:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
    for name,h in ready['source_sha256'].items():assert sha256_file(name)==h
    reports={str(p):p.read_text() for p in Path('project_reports').glob('*.md')};report=reports['project_reports/PROJECT_UPDATE_121126.md'];entries=re.findall(r'<!-- Sprint5 milestone trial(\d+) tokens(\d+) source([a-f0-9]+) -->.*?```json\n(.*?)\n```',report,re.S);rmap={(int(n),int(t)):(h,json.loads(s)) for n,t,h,s in entries};assert len(entries)==len(rmap)==20
    norm=torch.load(DATA/'normalization.pt',weights_only=False);train=pd.read_csv(DATA/'train_index.csv');ntokens=int(train.valid_token_count.sum());assert ntokens==1381750 and len(train)==5136 and train.cluster_id.nunique()==2620
    cohorts={'development':pd.read_csv(DATA/'budget_development_cohort.csv'),'validation':pd.read_csv(DATA/'validation_cohort.csv')}
    audit=[];hashes=[];sampleaudit=[];milestoneaudit=[];histories=[];prefix=[];metricrows=[];pairedrows=[];effectrows=[];development=[];driftrows=[];driftsummaries=[];dictionary=[];transitions=[];lineages=[];recovery=[];distquant=[];geometry=[];geoquant=[];tails=[];longitudinal=[];families=[];associations=[];qual=[];gate=[];runtimes=[];candidateconfigs=[];numerical_correlations=[]
    previous_end=pd.Timestamp(status['launch_utc'])
    old_effects=pd.read_csv('results/20261211/sprint5b/paired/paired_checkpoint_changes.csv').set_index('trial_number')
    old_runtime=pd.read_csv('results/20261211/sprint5b/audit/runtime.csv').set_index('trial_number')
    for chosen in selection['candidates']:
        n=chosen['source_trial'];c=chosen['config'];d=CAM/f'trial_{n:04d}';old=SOURCE/'trials'/f'trial_{n:04d}';m0=chosen['source_metrics'];source=torch.load(chosen['source_checkpoint'],map_location='cpu',mmap=True,weights_only=False);assert sha256_file(chosen['source_checkpoint'])==chosen['source_checkpoint_sha256']
        h0=pd.read_csv(old/'training_history.csv');hc=pd.read_csv(d/'training_history.csv');full=merge_histories(h0,hc,c['batch_size'],c['lr']);assert hc.tokens_processed.iloc[-1]==B2 and (hc.loc[hc.tokens_processed.eq(B1)].shape[0])==1
        for key in ['loss','normalized_reconstruction_mse','gradient_norm','mean_l0']:assert np.isfinite(full[key]).all()
        assert np.allclose(full.regularizer,0,atol=1e-14);full['trial_number']=n;full['stage']=np.where(full.tokens_processed<=B0,'screening',np.where(full.tokens_processed<=B1,'continuation67','continuation134'));full['corpus_passes']=full.tokens_processed/ntokens;full['gradient_clipped']=full.gradient_norm>1
        full.to_csv(OUT/'histories'/f'trial_{n:04d}_full_history.csv',index=False);histories.append(full)
        pf=pd.read_csv(old/'validation_history.csv');pf['trial_number']=n;pf['cohort']='fixed4096-normalized-prefix';prefix.append(pf)
        latest=torch.load(d/'latest.pt',map_location='cpu',mmap=True,weights_only=False);validate_payload(latest,ntokens);assert latest['config']==c and latest['protocol_hash']==design and latest['tokens_processed']==B2
        assert torch.equal(latest['input_mean'],norm['input_mean']) and torch.equal(latest['input_std'],norm['input_std']);assert latest['backbone_fingerprint']==source['backbone_fingerprint']
        provenance=latest['continuation_provenance'];assert provenance['source_trial']==n and provenance['source_checkpoint_sha256']==chosen['source_checkpoint_sha256'] and provenance['dataset_manifest_sha256']==sha256_file(DATA/'data_manifest.json') and provenance['normalization_sha256']==manifest['normalization_sha256']
        assert all(bool(torch.isfinite(v).all()) for v in latest['model_state_dict'].values())
        restored=RestorableTrainer.restore(latest,ntokens,expected_mean=norm['input_mean'],expected_std=norm['input_std']);assert maximum_state_difference(restored.model.state_dict(),latest['model_state_dict'])==maximum_state_difference(restored.optimizer.state_dict(),latest['optimizer_state_dict'])==0;del restored
        digest=sha256_file(d/'latest.pt');latest_digest=digest;assert digest==next(x['checkpoint_sha256'] for x in status['candidates'] if x['source_trial']==n)
        hashes.append({'trial_number':n,'tokens':B2,'kind':'latest','path':str(d/'latest.pt'),'sha256':digest,'bytes':(d/'latest.pt').stat().st_size,'status':'PASS'})
        sampler,at67,matched=replay_sample_stream(source['coverage_sampler'],hc,c['batch_size'],B1)
        assert maximum_state_difference(sampler.state_dict(),latest['coverage_sampler'])==0
        sampleaudit.append({'trial_number':n,'checked_batches':matched,'new134_stage_batches':int(hc.tokens_processed.gt(B1).sum()),'duplicate_or_missing_steps':0,'all_hashes_match':True,'final_sampler_exact':True})
        snapshots=[(B0,m0,np.load(old/'final_dictionary_diagnostics.npz'))];seqs={('validation',B0):pd.read_csv(old/'sequence_metrics.csv')};mlookup={('validation',B0):m0}
        metricrows.append({'trial_number':n,'cohort':'validation','tokens':B0,'d_sae':c['d_sae'],**m0});evaltotal=devsec=valsec=dictsec=midsec=0.
        for token in MILESTONES:
            path=d/f'milestone_{token}.pt';digest=sha256_file(path);cp=torch.load(path,map_location='cpu',mmap=True,weights_only=False);validate_payload(cp,ntokens)
            assert cp['tokens_processed']==token and cp['config']==c and cp['protocol_hash']==design and cp['backbone_fingerprint']==source['backbone_fingerprint'];assert torch.equal(cp['input_mean'],norm['input_mean']) and torch.equal(cp['input_std'],norm['input_std'])
            if token==B1:assert maximum_state_difference(at67,cp['coverage_sampler'])==0
            if token==B2:
                for field in ['model_state_dict','optimizer_state_dict','coverage_sampler','training_firing_counts','rng_numpy','rng_python','rng_torch','rng_cuda']:assert maximum_state_difference(cp[field],latest[field])==0
            ed=d/f'evaluation_{token}';ms=json.loads((ed/'metrics.json').read_text());completion=json.loads((ed/'evaluation_complete.json').read_text());assert completion['tokens']==token and rmap[(n,token)]==(chosen['source_checkpoint_sha256'],ms)
            expectedcohorts={'development','validation'} if token in [B1,B2] else {'development'};assert set(ms)==expectedcohorts
            for cohort,m in ms.items():
                sf=pd.read_csv(ed/f'{cohort}_sequence_metrics.csv');cf=cohorts[cohort];assert set(sf.accession)==set(cf.accession) and sf.cluster_id.nunique()==len(sf) and sf.n_target_residues.sum()==cf.residue_count.sum()
                assert m['identity_max_abs_logit_difference']==0 and m['hook_equivalence_pass'] and m['backbone_preserved'];assert m['checkpoint_sha256']==digest and m['source_checkpoint_sha256']==chosen['source_checkpoint_sha256']
                for metric,col in [('relative_delta_nll_pct','relative_nll_degradation_pct'),('kl_base_to_patched','kl_base_to_patched'),('nmse','nmse')]:assert np.isclose(m[metric],sf[col].mean(),atol=1e-10)
                diagnostic=np.load(ed/f'{cohort}_dictionary_diagnostics.npz');assert np.isclose(diagnostic['token_l0'].mean(),m['mean_l0'],atol=1e-12)
                seqs[(cohort,token)]=sf;mlookup[(cohort,token)]=m;metricrows.append({'trial_number':n,'cohort':cohort,'tokens':token,'d_sae':c['d_sae'],**m})
                if token>B1:
                    if cohort=='development':devsec+=m['validation_wall_seconds']
                    else:valsec+=m['validation_wall_seconds']
            snapshots.append((token,ms['development'],np.load(ed/'final_dictionary.npz')))
            if token>B1:
                dictsec+=ms['development']['final_dictionary_evaluation_seconds']
                if token==100663296:midsec=ms['development']['validation_wall_seconds']+ms['development']['final_dictionary_evaluation_seconds']
            if token==B2:candidate_end=pd.Timestamp(completion['completed_utc'])
            hashes.append({'trial_number':n,'tokens':token,'kind':'milestone','path':str(path),'sha256':digest,'bytes':path.stat().st_size,'status':'PASS'});milestoneaudit.append({'trial_number':n,'tokens':token,'report_exact':True,'cohorts':';'.join(sorted(ms)),'status':'PASS'});del cp
        current=hc[hc.tokens_processed.gt(B1)];span=float(current.elapsed_invocation_seconds.iloc[-1]-current.elapsed_invocation_seconds.iloc[0]);training=span-midsec;window=(candidate_end-previous_end).total_seconds();previous_end=candidate_end;evaltotal=devsec+valsec+dictsec;residual=max(0.,window-training-evaltotal)
        runtimes.append({'trial_number':n,'additional_tokens':B1,'additional_updates':B1//c['batch_size'],'observed_candidate_window_seconds':window,'observed_step_interval_seconds':span,'training_interval_less_evaluation_seconds':training,'development_seconds':devsec,'full_validation_seconds':valsec,'dictionary_seconds':dictsec,'recorded_evaluation_seconds':evaltotal,'loading_IO_residual_seconds':residual,'approx_tokens_per_second':B1/training,'peak_memory_bytes':None,'timing_scope':'step interval less saved intermediate evaluators; includes checkpoint/I-O, excludes firstupdate; residual inferred, not separate profiler'})
        contrasts=[(B0,B1,'33to67'),(B1,B2,'67to134'),(B0,B2,'33to134')];primary=None;latestm=mlookup[('validation',B2)]
        for start,end,label in contrasts:
            p=paired_sequences(seqs[('validation',start)],seqs[('validation',end)]);assert len(p)==256 and p.cluster_id.nunique()==256
            e={'trial_number':n,'contrast':label,'from_tokens':start,'to_tokens':end,'additional_tokens':end-start,'additional_updates':(end-start)//c['batch_size'],'n_sequences':len(p),'n_clusters':p.cluster_id.nunique(),'valid_primary_bootstrap_draws':2000,'seed':42}
            for col in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched','nmse','mse','explained_variance','reconstruction_cosine','top1_agreement','topk_set_overlap','entropy_difference','mean_l0','relative_error_l2']:
                values=p[col+'_after']-p[col+'_before'];mean,lo,hi=paired_bootstrap(values,p.cluster_id);e[col+'_change']=mean;e[col+'_change_ci_low']=lo;e[col+'_change_ci_high']=hi
            a=mlookup[('validation',start)];b=mlookup[('validation',end)];e.update(nll_improvement_pp=-e['relative_nll_degradation_pct_change'],kl_reduction=-e['kl_base_to_patched_change'],nll_relative_reduction_pct=100*(a['relative_delta_nll_pct']-b['relative_delta_nll_pct'])/a['relative_delta_nll_pct'],kl_relative_reduction_pct=100*(a['kl_base_to_patched']-b['kl_base_to_patched'])/a['kl_base_to_patched'])
            for key in ['final_training_corpus_dictionary_utilization','final_training_corpus_dead_feature_fraction','final_training_corpus_rare_feature_fraction_lt10']:e[key+'_change']=b[key]-a[key]
            e['mean_l0_token_weighted_change']=b['mean_l0']-a['mean_l0'];wall=float(old_runtime.loc[n,'observed_candidate_window_seconds']) if label=='33to67' else window if label=='67to134' else window+float(old_runtime.loc[n,'observed_candidate_window_seconds']);e['observed_candidate_window_seconds']=wall
            for key,name in [('nll_improvement_pp','nll_improvement_pp'),('kl_reduction','kl_reduction')]:e[name+'_per_million_tokens']=e[key]/((end-start)/1e6);e[name+'_per_1000_updates']=e[key]/(e['additional_updates']/1000);e[name+'_per_minute']=e[key]/(wall/60)
            e['nmse_improvement_per_million_tokens']=-e['nmse_change']/((end-start)/1e6)
            if label=='33to67':assert np.isclose(e['nll_improvement_pp'],old_effects.loc[n,'nll_improvement_pp'],atol=1e-12) and np.isclose(e['relative_nll_degradation_pct_change_ci_high'],old_effects.loc[n,'relative_nll_degradation_pct_change_ci_high'],atol=1e-12)
            if label=='67to134':
                primary=e;p['trial_number']=n;p=p.merge(cohorts['validation'][['accession','family','functional_groups','length']],on='accession',validate='one_to_one');pairedrows.append(p)
                for col in ['relative_nll_degradation_pct','kl_base_to_patched']:
                    _,lo,hi=paired_bootstrap(p[col+'_change'],p.cluster_id,draws=10000);e[col+'_10000draw_ci_low']=lo;e[col+'_10000draw_ci_high']=hi
                drift=drift_diagnostics(p);drift['trial_number']=n;driftrows.append(drift);summary={'trial_number':n,'mean_native_drift':drift.native_nll_drift.mean(),'median_native_drift':drift.native_nll_drift.median(),'sd_native_drift':drift.native_nll_drift.std(),'max_abs_native_drift':drift.native_abs_drift.max(),'abs_drift_q95':drift.native_abs_drift.quantile(.95),'abs_drift_q99':drift.native_abs_drift.quantile(.99),'native_logits_KL_agreement':'NOT SAVED; no inference from scalar NLL'}
                for col in ['primary_relative_change','common_denominator_change','common_native_change']:
                    mean,lo,hi=paired_bootstrap(drift[col],drift.cluster_id);summary[col+'_mean']=mean;summary[col+'_ci_low']=lo;summary[col+'_ci_high']=hi
                summary['max_abs_denominator_component']=drift.denominator_component.abs().max();driftsummaries.append(summary)
                for stage,sf in [('67M',seqs[('validation',B1)]),('134M',seqs[('validation',B2)])]:
                    tr={'trial_number':n,'stage':stage,'n_sequences':len(sf),'fraction_improved':float(p.relative_nll_degradation_pct_change.lt(0).mean()),'fraction_worsened':float(p.relative_nll_degradation_pct_change.gt(0).mean()),'fraction_unchanged_exact':float(p.relative_nll_degradation_pct_change.eq(0).mean()),'median_paired_nll_improvement_pp':-p.relative_nll_degradation_pct_change.median(),'median_paired_kl_improvement':-p.kl_base_to_patched_change.median()}
                    for col in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched']:
                        for q in [.5,.9,.95,1]:tr[f'{col}_q{q}']=sf[col].quantile(q)
                    tr['fraction_gt10']=sf.relative_nll_degradation_pct.gt(10).mean();tr['fraction_gt50']=sf.relative_nll_degradation_pct.gt(50).mean();tails.append(tr)
                prev=paired_sequences(seqs[('validation',B0)],seqs[('validation',B1)]);z=p[['accession','source_sequence_id','cluster_id','relative_nll_degradation_pct_change']].merge(prev[['accession','source_sequence_id','cluster_id','relative_nll_degradation_pct_change']],on=['accession','source_sequence_id','cluster_id'],suffixes=('_second','_first'),validate='one_to_one');first=z.relative_nll_degradation_pct_change_first;second=z.relative_nll_degradation_pct_change_second
                longitudinal.append({'trial_number':n,'n_sequences':len(z),'improve_both':int(((first<0)&(second<0)).sum()),'improve_first_only':int(((first<0)&(second>=0)).sum()),'improve_second_only':int(((first>=0)&(second<0)).sum()),'worsen_both':int(((first>0)&(second>0)).sum()),'unchanged_at_least_one':int(((first==0)|(second==0)).sum()),'spearman_shared_checkpoint_effects':first.corr(second,method='spearman'),'scope':'descriptive; shared67M checkpoint induces dependence'})
                for fam,g in p.groupby('family',dropna=False):
                    if len(g)>=5:families.append({'trial_number':n,'family':fam,'n_sequences':len(g),'n_clusters':g.cluster_id.nunique(),'mean_relative_nll_change':g.relative_nll_degradation_pct_change.mean(),'mean_delta_nll_change':g.delta_nll_change.mean(),'mean_KL_change':g.kl_base_to_patched_change.mean()})
                for x in ['base_nll_before','length','nmse_change','top1_agreement_change']:
                    associations.append({'trial_number':n,'x':x,'y':'relative_nll_change','spearman':p[x].corr(p.relative_nll_degradation_pct_change,method='spearman'),'n':len(p)})
            effectrows.append(e)
        for start,end in [(50331648,B1),(B1,100663296),(100663296,B2),(B1,B2)]:
            p=paired_sequences(seqs[('development',start)],seqs[('development',end)]);assert len(p)==32
            for col in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched','nmse','explained_variance','top1_agreement']:
                mean,lo,hi=paired_bootstrap(p[col+'_after']-p[col+'_before'],p.cluster_id);development.append({'trial_number':n,'from_tokens':start,'to_tokens':end,'metric':col,'change':mean,'ci_low':lo,'ci_high':hi,'n_sequences':32,'n_clusters':32,'valid_draws':2000})
        devchange=mlookup[('development',B2)]['relative_delta_nll_pct']-mlookup[('development',B1)]['relative_delta_nll_pct'];rows,formal=gate_conditions(latestm,primary)
        for row in rows:gate.append({'trial_number':n,**row,'formal_candidate_gate':formal,'development_nll_change':devchange,'development_corroboration':'DISAGREES—INVESTIGATE' if devchange>0 and primary['nll_improvement_pp']>0 else 'AGREES_OR_NO_BENEFIT'})
        for row in production_distances(latestm):qual.append({'trial_number':n,**row})
        counts=[];masses=[]
        for token,sm,arrays in snapshots:
            count=arrays['final_training_feature_firing_counts'];mass=arrays['final_training_feature_activation_sum'];counts.append(count);masses.append(mass);cats=dictionary_categories(count);assert sm['final_training_corpus_residue_tokens']==1361206
            for key,v in [('final_training_corpus_dictionary_utilization',(count>0).mean()),('final_training_corpus_dead_feature_fraction',cats['inactive'].mean()),('final_training_corpus_rare_feature_fraction_lt10',cats['rare_1_to_9'].mean())]:assert np.isclose(sm[key],v,atol=1e-12)
            shares=mass/mass.sum();row={'trial_number':n,'tokens':token,'width':c['d_sae'],'utilization':float((count>0).mean()),'inactive':float(cats['inactive'].mean()),'rare':float(cats['rare_1_to_9'].mean()),'supported':float(cats['supported_ge10'].mean()),'top1pct_mass_share':float(np.sort(shares)[-max(1,int(np.ceil(len(count)*.01))):].sum()),'top5pct_mass_share':float(np.sort(shares)[-max(1,int(np.ceil(len(count)*.05))):].sum()),'effective_mass_features':float(1/(shares**2).sum())};assert np.isclose(row['inactive']+row['rare']+row['supported'],1);dictionary.append(row)
            active=count>0
            for q in np.linspace(0,1,101):distquant.append({'trial_number':n,'tokens':token,'quantile':q,'prevalence':float(np.quantile(count/1361206,q)),'conditional_magnitude_active':float(np.quantile(mass[active]/count[active],q))})
        lineages.append({'trial_number':n,'width':c['d_sae'],**lineage_counts(counts)})
        for i,j in [(0,1),(1,2),(2,3),(3,4),(0,4),(2,4)]:
            for row in feature_transitions(counts[i],counts[j]):transitions.append({'trial_number':n,'from_tokens':snapshots[i][0],'to_tokens':snapshots[j][0],**row})
        recovered=(counts[2]==0)&(counts[4]>0)
        for fid in np.flatnonzero(recovered):recovery.append({'trial_number':n,'feature_id':int(fid),'count33':int(counts[0][fid]),'count50':int(counts[1][fid]),'count67':0,'count100':int(counts[3][fid]),'count134':int(counts[4][fid]),'prevalence134':counts[4][fid]/1361206,'conditional_magnitude134':masses[4][fid]/counts[4][fid]})
        if n in [140,40]:
            cp67=torch.load(d/f'milestone_{B1}.pt',map_location='cpu',mmap=True,weights_only=False);states=[cp67['model_state_dict'],latest['model_state_dict']];groupmasks={'reactivated':recovered,'persistent_supported_all5':np.logical_and.reduce([x>=10 for x in counts]),'persistent_inactive_all5':np.logical_and.reduce([x==0 for x in counts])}
            for kind,key,transpose in [('decoder','decoder.weight',True),('encoder','encoder.weight',False)]:
                a=states[0][key].numpy();b=states[1][key].numpy();a=a.T if transpose else a;b=b.T if transpose else b;an,na=normalize_directions(a);bn,nb=normalize_directions(b);valid=(na>0)&(nb>0);cosine=np.full(len(na),np.nan);cosine[valid]=np.clip(np.einsum('ij,ij->i',an[valid],bn[valid]),-1,1);change=nb-na
                for group,mask in {'all':np.ones(len(na),dtype=bool),**groupmasks}.items():
                    values=cosine[mask&valid];delta=change[mask&valid];geometry.append({'trial_number':n,'direction':kind,'group':group,'n_features':int(mask.sum()),'valid_cosines':len(values),'zero_norm_excluded':int((mask&~valid).sum()),'cosine_median':float(np.median(values)) if len(values) else None,'cosine_min':float(values.min()) if len(values) else None,'norm_change_median':float(np.median(delta)) if len(delta) else None})
                    for q in np.linspace(0,1,101):geoquant.append({'trial_number':n,'direction':kind,'group':group,'quantile':q,'cosine':float(np.quantile(values,q)) if len(values) else None,'norm_change':float(np.quantile(delta,q)) if len(delta) else None})
        for cohort in ['development','validation']:
            gm=pd.DataFrame([{'tokens':t,**mm} for (co,t),mm in mlookup.items() if co==cohort])
            for x,y in [('nmse','relative_delta_nll_pct'),('explained_variance','relative_delta_nll_pct'),('reconstruction_cosine','kl_base_to_patched'),('relative_error_l2','kl_base_to_patched')]:numerical_correlations.append({'trial_number':n,'cohort':cohort,'x':x,'y':y,'n_checkpoints':len(gm),'spearman_descriptive':gm[x].corr(gm[y],method='spearman')})
        audit.append({'trial_number':n,'status':'PASS','tokens':B2,'steps':latest['step'],'source_history_rows':len(h0),'continued_history_rows':len(hc),'latest_CPU_restore_exact':True,'sampler_all_batches_exact':True,'milestones':4,'no_reserved_outcomes':True});candidateconfigs.append({'trial_number':n,'config':c,'source_sha256':chosen['source_checkpoint_sha256'],'latest_sha256':latest_digest,'normalization_sha256':manifest['normalization_sha256'],'design_hash':design})
        del latest,source
    frames={'audit/campaign_audit':audit,'audit/checkpoint_audit':hashes,'audit/sample_stream_audit':sampleaudit,'audit/milestone_reconciliation':milestoneaudit,'histories/checkpoint_metrics':metricrows,'histories/development_curve_summary':pd.concat(prefix),'paired/paired_checkpoint_changes':effectrows,'paired/paired_sequence_changes':pd.concat(pairedrows),'paired/development_checkpoint_changes':development,'numerical_repeatability/per_sequence_drift':pd.concat(driftrows),'numerical_repeatability/numerical_repeatability_summary':driftsummaries,'dictionary_dynamics/dictionary_utilization_summary':dictionary,'dictionary_dynamics/feature_transition_summary':transitions,'dictionary_dynamics/feature_lineage_summary':lineages,'dictionary_dynamics/recovered_features':recovery,'dictionary_dynamics/distribution_quantiles':distquant,'feature_geometry/feature_geometry_summary':geometry,'feature_geometry/geometry_quantiles':geoquant,'sequence_heterogeneity/sequence_tail_summary':tails,'sequence_heterogeneity/sequence_longitudinal_summary':longitudinal,'sequence_heterogeneity/family_changes':families,'sequence_heterogeneity/associations':associations,'convergence/numerical_behavior_associations':numerical_correlations,'production_qualification/production_qualification':qual,'continuation_decision/continuation_gate_results':gate,'audit/runtime':runtimes}
    for path,rows in frames.items():pd.DataFrame(rows).to_csv(OUT/(path+'.csv'),index=False)
    compact_history(pd.concat(histories)).to_csv(OUT/'histories/training_curve_summary.csv',index=False)
    effects=pd.DataFrame(effectrows);marginal=[]
    for n,g in effects.groupby('trial_number'):
        a=g[g.contrast.eq('33to67')].iloc[0];b=g[g.contrast.eq('67to134')].iloc[0];row={'trial_number':n}
        for metric in ['nll_improvement_pp_per_million_tokens','kl_reduction_per_million_tokens','nmse_improvement_per_million_tokens']:row[metric+'_second_to_first_ratio']=b[metric]/a[metric] if abs(a[metric])>1e-9 else np.nan
        marginal.append(row)
    pd.DataFrame(marginal).to_csv(OUT/'convergence/marginal_convergence_summary.csv',index=False)
    formalpass=sorted({r['trial_number'] for r in gate if r['formal_candidate_gate']=='PASS'});corroborated=sorted({r['trial_number'] for r in gate if r['formal_candidate_gate']=='PASS' and r['development_nll_change']<=0})
    driftframe=pd.DataFrame(driftsummaries);stable=all(driftframe.loc[driftframe.trial_number.isin(corroborated),'common_denominator_change_ci_high']<0)
    decision='PROCEED WITH PRESPECIFIED 268M CAMPAIGN.' if corroborated and stable else 'HOLD — ADDITIONAL NUMERICAL OR STATISTICAL DIAGNOSTICS REQUIRED.' if formalpass else 'DO NOT EXTEND — PRIORITIZE ALTERNATIVE RESEARCH EXPERIMENTS.'
    atomic_json(OUT/'continuation_decision/continuation_decision.json',{'recommendation':decision,'gate_X':'PASS' if decision.startswith('PROCEED') else 'INCONCLUSIVE' if decision.startswith('HOLD') else 'FAIL','frozen_protocol_path':str(PROTOCOL),'frozen_protocol_sha256':protocolsha,'formal_pass_candidates':formalpass,'development_corroborated_pass_candidates':corroborated,'common_denominator_sensitivity_preserves_direction':stable,'candidate40_caveat':'Full-validation formal pass but development67→134 mean NLL worsens; investigate; global trigger does not rely on40 alone.','design':'Allfive unchanged; no automaticlaunch or subset substitution','production_qualified':False,'reserved_confirmation':'NOT RUN','independent_seeds':'NOT RUN','optional_same_process_control':'NOT RUN; passing140effects and algebraic sensitivity comfortably exceed decisionfloors; retains numerical-run uncertainty, no cross-process equality claim'})
    atomic_json(OUT/'audit/history_integrity.json',{'status':'PASS','actual_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'campaign_runtime_seconds':status['elapsed_seconds'],'candidate_count':5,'milestones_reconciled':20,'new_milestones':10,'duplicates_or_gaps':0,'frozen_source_hashes_unchanged':True,'design_hash':design,'reserved_outcomes_accessed':False,'checkpoint_masks':'Source implementation/manifest/support verified; per-token masks/logits were not separately saved','old_campaign_pid_file':'May refer to rejected duplicate attempt; statusPID/process/lock authoritative'})
    atomic_json(OUT/'audit/candidate_configurations.json',{'candidates':candidateconfigs,'dataset_manifest_sha256':sha256_file(DATA/'data_manifest.json'),'normalization_sha256':manifest['normalization_sha256'],'frozen_decision_protocol_sha256':protocolsha})
    projected=runtime_projection(pd.DataFrame(runtimes));projected.to_csv(OUT/'protocols/next_stage_runtime_projection.csv',index=False)
    assert sha256_file(PROTOCOL)==protocolsha
    supplemental_summaries()
    print(pd.DataFrame(effectrows).query("contrast=='67to134'")[['trial_number','nll_improvement_pp','relative_nll_degradation_pct_change_ci_low','relative_nll_degradation_pct_change_ci_high','kl_reduction']].to_string(index=False));print(decision)
if __name__=='__main__':main()
