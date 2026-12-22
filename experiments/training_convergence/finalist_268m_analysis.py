"""Final268M conventional audit and characterization; historical sources remain read-only."""
from pathlib import Path
import json,re,copy,hashlib,subprocess,fcntl
import numpy as np
import pandas as pd
import torch
from experiments.training_convergence.convergence_268m_analysis import replay_sample_stream,drift_diagnostics
from analysis.statistics.convergence_statistics import merge_histories,paired_sequences,paired_bootstrap,feature_transitions,production_distances,compact_history
from experiments.training_convergence.convergence_67m_diagnostics import dictionary_categories
from analysis.dictionary.dictionary_structure import normalize_directions
from topk_sae.sweeps.continuation import sha256_file,validate_payload,maximum_state_difference,RestorableTrainer
from topk_sae.dataset.indexed_cache import CoverageSampler
from topk_sae.sweeps.finalist_campaign import load_design,verify_inputs
from topk_sae.sweeps.study_state import canonical_hash,atomic_json
OUT=Path('results/20261213/sprint6a');CAM=Path('results/20261211/sprint5/convergence');SOURCE=Path('topk_sae/sweeps/optuna_20261210_large_corpus');DATA=Path('results/20261210/sprint4/data')
B0=33554432;B1=134217728;B2=268435456;MILESTONES=[50331648,67108864,100663296,B1,201326592,B2]
PROTOCOL=Path('results/20261211/sprint5b/protocols/subsequent_budget_decision.json')


def lineage_counts(counts):
    a=np.stack(counts);active=a>0;states=np.where(a==0,0,np.where(a<10,1,2));r=(a[2]==0)&active[-1];changes=(states[1:]!=states[:-1]).sum(0)
    return {'persistent_inactive_all7':int((~active).all(0).sum()),'persistent_supported_all7':int((a>=10).all(0).sum()),'persistent_active_all7':int(active.all(0).sum()),'repeated_state_changes_ge2':int((changes>=2).sum()),'reactivated_67_to268':int(r.sum()),'recovered_rare_final':int((r&(a[-1]<10)).sum()),'recovered_supported_final':int((r&(a[-1]>=10)).sum()),'recovered_active201':int((r&active[5]).sum()),'supported134_201_268_after_inactive67':int((r&(a[4]>=10)&(a[5]>=10)&(a[6]>=10)).sum()),'reactivated134_lost268':int(((a[2]==0)&active[4]&~active[6]).sum()),'previously_active33_or50':int((r&(active[0]|active[1])).sum()),'newly_observed_active_final':int((~active[:-1].any(0)&active[-1]).sum()),'rare67_supported_final':int(((states[2]==1)&(states[-1]==2)).sum())}


def geometry_for_candidate(n,d,counts):
    rows=[];quant=[]
    if n not in [140,40]:return rows,quant
    for start,end in [(67108864,134217728),(134217728,268435456),(67108864,268435456)]:
        a=torch.load(d/f'milestone_{start}.pt',mmap=True,map_location='cpu',weights_only=False)['model_state_dict'];b=torch.load(d/f'milestone_{end}.pt',mmap=True,map_location='cpu',weights_only=False)['model_state_dict'];tokens=[33554432,50331648,67108864,100663296,134217728,201326592,268435456];ia=tokens.index(start);ib=tokens.index(end)
        masks={'all':np.ones(len(counts[0]),dtype=bool),'reactivated':(counts[ia]==0)&(counts[ib]>0),'persistent_supported_all7':np.logical_and.reduce([v>=10 for v in counts]),'persistent_inactive_all7':np.logical_and.reduce([v==0 for v in counts])}
        for direction,key,transpose in [('decoder','decoder.weight',True),('encoder','encoder.weight',False)]:
            va=a[key].numpy();vb=b[key].numpy();va=va.T if transpose else va;vb=vb.T if transpose else vb;an,na=normalize_directions(va);bn,nb=normalize_directions(vb);valid=(na>0)&(nb>0);cosine=np.clip(np.einsum('ij,ij->i',an,bn),-1,1);delta=nb-na
            for group,mask in masks.items():
                use=mask&valid;v=cosine[use];change=delta[use];rows.append({'trial_number':n,'from_tokens':start,'to_tokens':end,'direction':direction,'group':group,'n_features':int(mask.sum()),'zero_norm_excluded':int((mask&~valid).sum()),'cosine_median':float(np.median(v)) if len(v) else None,'norm_change_median':float(np.median(change)) if len(change) else None})
                for q in np.linspace(0,1,101):quant.append({'trial_number':n,'from_tokens':start,'to_tokens':end,'direction':direction,'group':group,'quantile':q,'cosine':float(np.quantile(v,q)) if len(v) else None,'norm_change':float(np.quantile(change,q)) if len(change) else None})
    return rows,quant


def finalize_conventional(selection,manifest,effects,seqs=None):
    configs=json.loads((OUT/'conventional_audit/candidate_configurations.json').read_text());metrics=pd.read_csv(OUT/'histories/checkpoint_metrics.csv');locked=[]
    for n,role in [(140,'PrimaryA: strongest sparsity-feasible fidelity'),(40,'PrimaryB: balanced fidelity/dictionaryquality'),(150,'DiagnosticC: dense below5%pointestimate')]:
        c=next(x for x in selection['candidates'] if x['source_trial']==n);payload=torch.load(CAM/f'trial_{n:04d}/latest.pt',mmap=True,map_location='cpu',weights_only=False);m=metrics[(metrics.trial_number==n)&metrics.cohort.eq('validation')&metrics.tokens.eq(B2)].iloc[0].to_dict();m={k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in m.items()}
        locked.append({'trial_number':n,'role':role,'config':c['config'],'checkpoint_path':str(CAM/f'trial_{n:04d}/latest.pt'),'checkpoint_sha256':sha256_file(CAM/f'trial_{n:04d}/latest.pt'),'milestone_checkpoint_path':str(CAM/f'trial_{n:04d}/milestone_{B2}.pt'),'milestone_checkpoint_sha256':sha256_file(CAM/f'trial_{n:04d}/milestone_{B2}.pt'),'backbone_revision':'006a4f9bde532c0813d7b7d52838b24f9f3adfb1','backbone_fingerprint':payload['backbone_fingerprint'],'dataset_manifest_sha256':sha256_file(DATA/'data_manifest.json'),'normalization_sha256':manifest['normalization_sha256'],'tokens':B2,'optimizer_updates':payload['step'],'init_seed':42,'data_order_seed':42,'validation_metrics':m,'production_qualified':False})
    atomic_json(OUT/'reference_lock/reference_checkpoint_lock.json',{'status':'LOCKED_AUDITED_CONVENTIONAL_REFERENCES','references':locked,'historical_references':[38,118],'not_production_qualification':True,'reserved_confirmation':'NOT RUN'})
    allseq={n:{t:pd.read_csv((SOURCE/'trials'/f'trial_{n:04d}/sequence_metrics.csv') if t==B0 else CAM/f'trial_{n:04d}/evaluation_{t}/validation_sequence_metrics.csv') for t in [B0,67108864,B1,B2]} for n in [140,150,40,38,118]};long=[]
    for n,frames in allseq.items():
        pairs=[paired_sequences(frames[a],frames[b]) for a,b in [(B0,67108864),(67108864,B1),(B1,B2)]];z=pairs[0][['accession','source_sequence_id','cluster_id']].copy()
        for i,p in enumerate(pairs):z=z.merge(p[['accession','source_sequence_id','cluster_id','relative_nll_degradation_pct_change']].rename(columns={'relative_nll_degradation_pct_change':f'change{i+1}'}),on=['accession','source_sequence_id','cluster_id'],validate='one_to_one')
        row={'trial_number':n,'n_sequences':len(z),'improve_all3':int((z[['change1','change2','change3']]<0).all(1).sum()),'worsen_all3':int((z[['change1','change2','change3']]>0).all(1).sum()),'spearman_stage1_stage2':z.change1.corr(z.change2,method='spearman'),'spearman_stage2_stage3':z.change2.corr(z.change3,method='spearman')}
        for pattern in range(8):
            wanted=np.array([(pattern>>i)&1 for i in range(3)],dtype=bool);row[f'improvement_pattern_{pattern:03b}']=int(((z[['change1','change2','change3']].to_numpy()<0)==wanted).all(1).sum())
        long.append(row)
    pd.DataFrame(long).to_csv(OUT/'sequence_heterogeneity/sequence_longitudinal_summary.csv',index=False)


def main():
    torch.set_num_threads(4);selection,protocol=load_design();manifest=verify_inputs();design=canonical_hash({'selection':selection,'protocol':protocol,'manifest':manifest});frozen=json.loads(PROTOCOL.read_text());protocolsha=sha256_file(PROTOCOL)
    expected_phrase='>=0.25pp primary NLL improvement';assert expected_phrase in frozen['conditional268M_recommendation'] and 'KL decreases>=0.003' in frozen['conditional268M_recommendation'] and 'loss<=0.02' in frozen['conditional268M_recommendation']
    status=json.loads((CAM/'status.json').read_text());ready=json.loads((CAM/'readiness.json').read_text());assert status['process_status']=='COMPLETE_TO_REQUESTED_STAGE' and status['target_total_tokens']==B2 and status['design_hash']==design==ready['design_hash']
    assert not subprocess.run(['ps','-p',str(status['PID']),'-o','args='],capture_output=True,text=True).stdout.strip()
    with (CAM/'study.lock').open('r') as stream:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
    for name,h in ready['source_sha256'].items():assert sha256_file(name)==h
    reports={str(p):p.read_text() for p in Path('project_reports').glob('*.md')};report=reports['project_reports/PROJECT_UPDATE_121126.md'];entries=re.findall(r'<!-- Sprint5 milestone trial(\d+) tokens(\d+) source([a-f0-9]+) -->.*?```json\n(.*?)\n```',report,re.S);rmap={(int(n),int(t)):(h,json.loads(s)) for n,t,h,s in entries};assert len(entries)==len(rmap)==30
    norm=torch.load(DATA/'normalization.pt',weights_only=False);train=pd.read_csv(DATA/'train_index.csv');ntokens=int(train.valid_token_count.sum());assert ntokens==1381750 and len(train)==5136 and train.cluster_id.nunique()==2620
    cohorts={'development':pd.read_csv(DATA/'budget_development_cohort.csv'),'validation':pd.read_csv(DATA/'validation_cohort.csv')}
    audit=[];hashes=[];sampleaudit=[];milestoneaudit=[];histories=[];prefix=[];metricrows=[];pairedrows=[];effectrows=[];development=[];driftrows=[];driftsummaries=[];dictionary=[];transitions=[];lineages=[];recovery=[];distquant=[];geometry=[];geoquant=[];tails=[];longitudinal=[];families=[];associations=[];qual=[];gate=[];runtimes=[];candidateconfigs=[];numerical_correlations=[]
    previous_end=pd.Timestamp(status['launch_utc'])
    old_effects=pd.read_csv('results/20261211/sprint5b/paired/paired_checkpoint_changes.csv').set_index('trial_number')
    old_runtime=pd.read_csv('results/20261211/sprint5b/audit/runtime.csv').set_index('trial_number')
    middle_runtime=pd.read_csv('results/20261211/sprint5c/audit/runtime.csv').set_index('trial_number')
    for chosen in selection['candidates']:
        n=chosen['source_trial'];c=chosen['config'];d=CAM/f'trial_{n:04d}';old=SOURCE/'trials'/f'trial_{n:04d}';m0=chosen['source_metrics'];source=torch.load(chosen['source_checkpoint'],map_location='cpu',mmap=True,weights_only=False);assert sha256_file(chosen['source_checkpoint'])==chosen['source_checkpoint_sha256']
        h0=pd.read_csv(old/'training_history.csv');hc=pd.read_csv(d/'training_history.csv');full=merge_histories(h0,hc,c['batch_size'],c['lr']);assert hc.tokens_processed.iloc[-1]==B2 and (hc.loc[hc.tokens_processed.eq(B1)].shape[0])==1
        for key in ['loss','normalized_reconstruction_mse','gradient_norm','mean_l0']:assert np.isfinite(full[key]).all()
        assert np.allclose(full.regularizer,0,atol=1e-14);full['trial_number']=n;full['stage']=np.where(full.tokens_processed<=B0,'screening',np.where(full.tokens_processed<=67108864,'continuation67',np.where(full.tokens_processed<=B1,'continuation134','continuation268')));full['corpus_passes']=full.tokens_processed/ntokens;full['gradient_clipped']=full.gradient_norm>1
        full.to_csv(OUT/'histories'/f'trial_{n:04d}_full_history.csv',index=False);histories.append(full)
        pf=pd.read_csv(old/'validation_history.csv');pf['trial_number']=n;pf['cohort']='fixed4096-normalized-prefix';prefix.append(pf)
        latest=torch.load(d/'latest.pt',map_location='cpu',mmap=True,weights_only=False);validate_payload(latest,ntokens);assert latest['config']==c and latest['protocol_hash']==design and latest['tokens_processed']==B2
        assert torch.equal(latest['input_mean'],norm['input_mean']) and torch.equal(latest['input_std'],norm['input_std']);assert latest['backbone_fingerprint']==source['backbone_fingerprint']
        provenance=latest['continuation_provenance'];assert provenance['source_trial']==n and provenance['source_checkpoint_sha256']==chosen['source_checkpoint_sha256'] and provenance['dataset_manifest_sha256']==sha256_file(DATA/'data_manifest.json') and provenance['normalization_sha256']==manifest['normalization_sha256']
        assert all(bool(torch.isfinite(v).all()) for v in latest['model_state_dict'].values())
        restored=RestorableTrainer.restore(latest,ntokens,expected_mean=norm['input_mean'],expected_std=norm['input_std']);assert maximum_state_difference(restored.model.state_dict(),latest['model_state_dict'])==maximum_state_difference(restored.optimizer.state_dict(),latest['optimizer_state_dict'])==0;del restored
        digest=sha256_file(d/'latest.pt');latest_digest=digest;assert digest==next(x['checkpoint_sha256'] for x in status['candidates'] if x['source_trial']==n)
        hashes.append({'trial_number':n,'tokens':B2,'kind':'latest','path':str(d/'latest.pt'),'sha256':digest,'bytes':(d/'latest.pt').stat().st_size,'status':'PASS'})
        sampler,at134,matched=replay_sample_stream(source['coverage_sampler'],hc,c['batch_size'],B1)
        assert maximum_state_difference(sampler.state_dict(),latest['coverage_sampler'])==0
        sampleaudit.append({'trial_number':n,'checked_batches':matched,'final268_stage_batches':int(hc.tokens_processed.gt(B1).sum()),'duplicate_or_missing_steps':0,'all_hashes_match':True,'final_sampler_exact':True})
        snapshots=[(B0,m0,np.load(old/'final_dictionary_diagnostics.npz'))];seqs={('validation',B0):pd.read_csv(old/'sequence_metrics.csv')};mlookup={('validation',B0):m0}
        metricrows.append({'trial_number':n,'cohort':'validation','tokens':B0,'d_sae':c['d_sae'],**m0});evaltotal=devsec=valsec=dictsec=midsec=0.
        for token in MILESTONES:
            path=d/f'milestone_{token}.pt';digest=sha256_file(path);cp=torch.load(path,map_location='cpu',mmap=True,weights_only=False);validate_payload(cp,ntokens)
            assert cp['tokens_processed']==token and cp['config']==c and cp['protocol_hash']==design and cp['backbone_fingerprint']==source['backbone_fingerprint'];assert torch.equal(cp['input_mean'],norm['input_mean']) and torch.equal(cp['input_std'],norm['input_std'])
            if token==B1:assert maximum_state_difference(at134,cp['coverage_sampler'])==0
            if token==B2:
                for field in ['model_state_dict','optimizer_state_dict','coverage_sampler','training_firing_counts','rng_numpy','rng_python','rng_torch','rng_cuda']:assert maximum_state_difference(cp[field],latest[field])==0
            ed=d/f'evaluation_{token}';ms=json.loads((ed/'metrics.json').read_text());completion=json.loads((ed/'evaluation_complete.json').read_text());assert completion['tokens']==token and rmap[(n,token)]==(chosen['source_checkpoint_sha256'],ms)
            expectedcohorts={'development','validation'} if token in protocol['sweep_validation_evaluation_milestones'] else {'development'};assert set(ms)==expectedcohorts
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
                if token==201326592:midsec=ms['development']['validation_wall_seconds']+ms['development']['final_dictionary_evaluation_seconds']
            if token==B2:candidate_end=pd.Timestamp(completion['completed_utc'])
            hashes.append({'trial_number':n,'tokens':token,'kind':'milestone','path':str(path),'sha256':digest,'bytes':path.stat().st_size,'status':'PASS'});milestoneaudit.append({'trial_number':n,'tokens':token,'report_exact':True,'cohorts':';'.join(sorted(ms)),'status':'PASS'});del cp
        current=hc[hc.tokens_processed.gt(B1)];span=float(current.elapsed_invocation_seconds.iloc[-1]-current.elapsed_invocation_seconds.iloc[0]);training=span-midsec;window=(candidate_end-previous_end).total_seconds();previous_end=candidate_end;evaltotal=devsec+valsec+dictsec;residual=max(0.,window-training-evaltotal)
        runtimes.append({'trial_number':n,'additional_tokens':B1,'additional_updates':B1//c['batch_size'],'observed_candidate_window_seconds':window,'observed_step_interval_seconds':span,'training_interval_less_evaluation_seconds':training,'development_seconds':devsec,'full_validation_seconds':valsec,'dictionary_seconds':dictsec,'recorded_evaluation_seconds':evaltotal,'loading_IO_residual_seconds':residual,'approx_tokens_per_second':B1/training,'peak_memory_bytes':None,'timing_scope':'step interval less saved intermediate evaluators; includes checkpoint/I-O, excludes firstupdate; residual inferred, not separate profiler'})
        contrasts=[(B0,67108864,'33to67'),(67108864,B1,'67to134'),(B1,B2,'134to268'),(B0,B2,'33to268'),(67108864,B2,'67to268'),(B0,B1,'33to134')];primary=None;latestm=mlookup[('validation',B2)]
        for start,end,label in contrasts:
            p=paired_sequences(seqs[('validation',start)],seqs[('validation',end)]);assert len(p)==256 and p.cluster_id.nunique()==256
            e={'trial_number':n,'contrast':label,'from_tokens':start,'to_tokens':end,'additional_tokens':end-start,'additional_updates':(end-start)//c['batch_size'],'n_sequences':len(p),'n_clusters':p.cluster_id.nunique(),'valid_primary_bootstrap_draws':2000,'seed':42}
            for col in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched','nmse','mse','explained_variance','reconstruction_cosine','top1_agreement','topk_set_overlap','entropy_difference','mean_l0','relative_error_l2']:
                values=p[col+'_after']-p[col+'_before'];mean,lo,hi=paired_bootstrap(values,p.cluster_id);e[col+'_change']=mean;e[col+'_change_ci_low']=lo;e[col+'_change_ci_high']=hi
            a=mlookup[('validation',start)];b=mlookup[('validation',end)];e.update(nll_improvement_pp=-e['relative_nll_degradation_pct_change'],kl_reduction=-e['kl_base_to_patched_change'],nll_relative_reduction_pct=100*(a['relative_delta_nll_pct']-b['relative_delta_nll_pct'])/a['relative_delta_nll_pct'],kl_relative_reduction_pct=100*(a['kl_base_to_patched']-b['kl_base_to_patched'])/a['kl_base_to_patched'])
            for key in ['final_training_corpus_dictionary_utilization','final_training_corpus_dead_feature_fraction','final_training_corpus_rare_feature_fraction_lt10']:e[key+'_change']=b[key]-a[key]
            e['mean_l0_token_weighted_change']=b['mean_l0']-a['mean_l0'];wall={'33to67':float(old_runtime.loc[n,'observed_candidate_window_seconds']),'67to134':float(middle_runtime.loc[n,'observed_candidate_window_seconds']),'134to268':window,'33to134':float(old_runtime.loc[n,'observed_candidate_window_seconds'])+float(middle_runtime.loc[n,'observed_candidate_window_seconds']),'67to268':float(middle_runtime.loc[n,'observed_candidate_window_seconds'])+window,'33to268':float(old_runtime.loc[n,'observed_candidate_window_seconds'])+float(middle_runtime.loc[n,'observed_candidate_window_seconds'])+window}[label];e['observed_candidate_window_seconds']=wall
            for key,name in [('nll_improvement_pp','nll_improvement_pp'),('kl_reduction','kl_reduction')]:e[name+'_per_million_tokens']=e[key]/((end-start)/1e6);e[name+'_per_1000_updates']=e[key]/(e['additional_updates']/1000);e[name+'_per_minute']=e[key]/(wall/60)
            e['nmse_improvement_per_million_tokens']=-e['nmse_change']/((end-start)/1e6)
            if label=='33to67':assert np.isclose(e['nll_improvement_pp'],old_effects.loc[n,'nll_improvement_pp'],atol=1e-12) and np.isclose(e['relative_nll_degradation_pct_change_ci_high'],old_effects.loc[n,'relative_nll_degradation_pct_change_ci_high'],atol=1e-12)
            if label=='134to268':
                primary=e;p['trial_number']=n;p=p.merge(cohorts['validation'][['accession','family','functional_groups','length']],on='accession',validate='one_to_one');pairedrows.append(p)
                for col in ['relative_nll_degradation_pct','kl_base_to_patched']:
                    _,lo,hi=paired_bootstrap(p[col+'_change'],p.cluster_id,draws=10000);e[col+'_10000draw_ci_low']=lo;e[col+'_10000draw_ci_high']=hi
                drift=drift_diagnostics(p);drift['trial_number']=n;driftrows.append(drift);summary={'trial_number':n,'mean_native_drift':drift.native_nll_drift.mean(),'median_native_drift':drift.native_nll_drift.median(),'sd_native_drift':drift.native_nll_drift.std(),'max_abs_native_drift':drift.native_abs_drift.max(),'abs_drift_q95':drift.native_abs_drift.quantile(.95),'abs_drift_q99':drift.native_abs_drift.quantile(.99),'native_logits_KL_agreement':'NOT SAVED; no inference from scalar NLL'}
                for col in ['primary_relative_change','common_denominator_change','common_native_change']:
                    mean,lo,hi=paired_bootstrap(drift[col],drift.cluster_id);summary[col+'_mean']=mean;summary[col+'_ci_low']=lo;summary[col+'_ci_high']=hi
                summary['max_abs_denominator_component']=drift.denominator_component.abs().max();driftsummaries.append(summary)
                for stage,sf in [('33M',seqs[('validation',B0)]),('67M',seqs[('validation',67108864)]),('134M',seqs[('validation',B1)]),('268M',seqs[('validation',B2)])]:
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
        for start,end in [(50331648,67108864),(67108864,100663296),(100663296,B1),(B1,201326592),(201326592,B2),(B1,B2)]:
            p=paired_sequences(seqs[('development',start)],seqs[('development',end)]);assert len(p)==32
            for col in ['relative_nll_degradation_pct','delta_nll','kl_base_to_patched','nmse','explained_variance','top1_agreement']:
                mean,lo,hi=paired_bootstrap(p[col+'_after']-p[col+'_before'],p.cluster_id);development.append({'trial_number':n,'from_tokens':start,'to_tokens':end,'metric':col,'change':mean,'ci_low':lo,'ci_high':hi,'n_sequences':32,'n_clusters':32,'valid_draws':2000})
        for row in production_distances(latestm):qual.append({'trial_number':n,**row})
        counts=[];masses=[]
        for token,sm,arrays in snapshots:
            count=arrays['final_training_feature_firing_counts'];mass=arrays['final_training_feature_activation_sum'];counts.append(count);masses.append(mass);cats=dictionary_categories(count);assert sm['final_training_corpus_residue_tokens']==1361206
            for key,v in [('final_training_corpus_dictionary_utilization',(count>0).mean()),('final_training_corpus_dead_feature_fraction',cats['inactive'].mean()),('final_training_corpus_rare_feature_fraction_lt10',cats['rare_1_to_9'].mean())]:assert np.isclose(sm[key],v,atol=1e-12)
            shares=mass/mass.sum();row={'trial_number':n,'tokens':token,'width':c['d_sae'],'utilization':float((count>0).mean()),'inactive':float(cats['inactive'].mean()),'rare':float(cats['rare_1_to_9'].mean()),'supported':float(cats['supported_ge10'].mean()),'top1pct_mass_share':float(np.sort(shares)[-max(1,int(np.ceil(len(count)*.01))):].sum()),'top5pct_mass_share':float(np.sort(shares)[-max(1,int(np.ceil(len(count)*.05))):].sum()),'effective_mass_features':float(1/(shares**2).sum())};assert np.isclose(row['inactive']+row['rare']+row['supported'],1);dictionary.append(row)
            active=count>0
            for q in np.linspace(0,1,101):distquant.append({'trial_number':n,'tokens':token,'quantile':q,'prevalence':float(np.quantile(count/1361206,q)),'conditional_magnitude_active':float(np.quantile(mass[active]/count[active],q))})
        lineages.append({'trial_number':n,'width':c['d_sae'],**lineage_counts(counts)})
        for i,j in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(0,6),(2,6),(4,6)]:
            for row in feature_transitions(counts[i],counts[j]):transitions.append({'trial_number':n,'from_tokens':snapshots[i][0],'to_tokens':snapshots[j][0],**row})
        recovered=(counts[2]==0)&(counts[-1]>0)
        for fid in np.flatnonzero(recovered):recovery.append({'trial_number':n,'feature_id':int(fid),**{f'count{label}':int(counts[i][fid]) for i,label in enumerate([33,50,67,100,134,201,268])},'prevalence268':counts[-1][fid]/1361206,'conditional_magnitude268':masses[-1][fid]/counts[-1][fid]})
        geometry_rows,geometry_quantiles=geometry_for_candidate(n,d,counts);geometry.extend(geometry_rows);geoquant.extend(geometry_quantiles)
        audit.append({'trial_number':n,'status':'PASS','tokens':B2,'steps':latest['step'],'source_history_rows':len(h0),'continued_history_rows':len(hc),'latest_CPU_restore_exact':True,'sampler_all_batches_exact':True,'milestones':6,'no_reserved_outcomes':True});candidateconfigs.append({'trial_number':n,'config':c,'source_sha256':chosen['source_checkpoint_sha256'],'latest_sha256':latest_digest,'normalization_sha256':manifest['normalization_sha256'],'design_hash':design})
        del latest,source
    frames={'conventional_audit/campaign_audit':audit,'conventional_audit/checkpoint_audit':hashes,'conventional_audit/sample_stream_audit':sampleaudit,'conventional_audit/milestone_reconciliation':milestoneaudit,'histories/checkpoint_metrics':metricrows,'histories/development_curve_summary':pd.concat(prefix),'paired/paired_checkpoint_changes':effectrows,'paired/paired_sequence_changes':pd.concat(pairedrows),'paired/development_checkpoint_changes':development,'numerical_repeatability/per_sequence_drift':pd.concat(driftrows),'numerical_repeatability/numerical_repeatability_summary':driftsummaries,'dictionary_dynamics/dictionary_utilization_summary':dictionary,'dictionary_dynamics/feature_transition_summary':transitions,'dictionary_dynamics/feature_lineage_summary':lineages,'dictionary_dynamics/recovered_features':recovery,'dictionary_dynamics/distribution_quantiles':distquant,'feature_geometry/feature_geometry_summary':geometry,'feature_geometry/geometry_quantiles':geoquant,'sequence_heterogeneity/sequence_tail_summary':tails,'sequence_heterogeneity/sequence_longitudinal_summary':longitudinal,'sequence_heterogeneity/family_changes':families,'sequence_heterogeneity/associations':associations,'convergence/numerical_behavior_associations':numerical_correlations,'production_qualification/production_qualification':qual,'conventional_audit/runtime':runtimes}
    for path,rows in frames.items():pd.DataFrame(rows).to_csv(OUT/(path+'.csv'),index=False)
    compact_history(pd.concat(histories)).to_csv(OUT/'histories/training_curve_summary.csv',index=False)
    effects=pd.DataFrame(effectrows);effects[effects.contrast.isin(['33to67','67to134','134to268'])].to_csv(OUT/'convergence/marginal_convergence_summary.csv',index=False)
    atomic_json(OUT/'reference_lock/conventional_campaign_decision.json',{'decision':'CLOSE_PLANNED_CONVENTIONAL_CAMPAIGN; NO_AUTOMATIC_536M','planned_endpoint':B2,'completed':True,'production_qualified':False,'no_new_continuation_rule':True,'historical268M_protocol_path':str(PROTOCOL),'historical268M_protocol_sha256':protocolsha,'next_priority':'Lock140/40anddiagnostic150; prepareindependentseeds and isolatedobjective/maskingvalidation; no substantialjobs launched'})
    atomic_json(OUT/'conventional_audit/history_integrity.json',{'status':'PASS','actual_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'campaign_runtime_seconds':status['elapsed_seconds'],'candidate_count':5,'milestones_reconciled':30,'new_milestones':10,'duplicates_or_gaps':0,'frozen_source_hashes_unchanged':True,'design_hash':design,'reserved_outcomes_accessed':False,'checkpoint_masks':'Source implementation/manifest/support verified; per-token masks/logits not separately saved'})
    atomic_json(OUT/'conventional_audit/candidate_configurations.json',{'candidates':candidateconfigs,'dataset_manifest_sha256':sha256_file(DATA/'data_manifest.json'),'normalization_sha256':manifest['normalization_sha256'],'frozen_decision_protocol_sha256':protocolsha})
    finalize_conventional(selection,manifest,effectrows,seqs=None)
    assert sha256_file(PROTOCOL)==protocolsha
    print(pd.DataFrame(effectrows).query("contrast=='134to268'")[['trial_number','nll_improvement_pp','relative_nll_degradation_pct_change_ci_low','relative_nll_degradation_pct_change_ci_high','kl_reduction']].to_string(index=False))
    print('Final conventional audit COMPLETE; reference lock created; no536M continuation')

if __name__=='__main__':main()
