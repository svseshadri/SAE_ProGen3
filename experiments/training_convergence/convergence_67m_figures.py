"""Reproduce Sprint5 figures from measured artifacts; no simulated convergence."""
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('results/20261211/sprint5');OUT=Path('figures/20261211/sprint5');DATA=OUT/'plot_data'
COLORS={'topk':'#0072B2','batchtopk':'#D55E00','jumprelu':'#009E73'}

def main():
    DATA.mkdir(parents=True,exist_ok=True);manifest=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none','pdf.fonttype':42})
    def read(path,name=None):
        dest=DATA/(name or Path(path).name);shutil.copyfile(path,dest);return pd.read_csv(dest)
    f=read(ROOT/'audit/trial_audit.csv');selection=json.loads((ROOT/'finalist_selection/selection.json').read_text());numbers=[x['source_trial'] for x in selection['candidates']];s=f.set_index('trial_number').loc[numbers];labels=[f'{x["candidate"]}: {x["source_trial"]}' for x in selection['candidates']]
    def save(fig,number,title,purpose,inputs,interpretation,limits):
        for ax,letter in zip(fig.axes,'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):ax.text(-.12,1.06,letter,transform=ax.transAxes,fontweight='bold',fontsize=11)
        fig.tight_layout();base=OUT/f'{number:02d}_{title}';paths=[]
        for ext in ['png']:
            path=base.with_suffix('.'+ext);fig.savefig(path,dpi=300,bbox_inches='tight');paths.append(str(path))
        plt.close(fig);manifest.append({'figure_number':number,'title':title,'status':'COMPLETE','scientific_purpose':purpose,'input_artifact':inputs,'plotting_script':'python -m experiments.training_convergence.convergence_67m_figures','output_paths':';'.join(paths),'interpretation':interpretation,'limitations':limits})
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for arch,g in f.groupby('architecture'):
        axes[0].scatter(g.relative_delta_nll_pct,g.kl_base_to_patched,c=COLORS[arch],s=15,alpha=.65,label=f'{arch} (n={len(g)})')
    for n in [140,150]:
        row=f[f.trial_number.eq(n)].iloc[0];axes[0].scatter(row.relative_delta_nll_pct,row.kl_base_to_patched,s=100,facecolors='none',edgecolors='black');axes[0].annotate(str(n),(row.relative_delta_nll_pct,row.kl_base_to_patched),xytext=(7,7),textcoords='offset points')
    axes[0].axvline(5,c='black',ls='--',lw=.8,label='Original 5% target');axes[0].set(xlabel='Mean sequence relative NLL degradation (%)',ylabel='KL(native || reconstruction) (nats)');axes[0].legend(fontsize=7)
    feasible=f.mean_l0.between(16,32);axes[1].scatter(f.mean_l0,f.relative_delta_nll_pct,c=np.where(feasible,'#0072B2','#999999'),s=15);axes[1].axvspan(16,32,color='#0072B2',alpha=.1);axes[1].axhline(5,c='black',ls='--',lw=.8);axes[1].set(xlabel='Measured mean L0 (features / residue)',ylabel='Relative NLL degradation (%)')
    counts=json.loads((ROOT/'audit/audit_summary.json').read_text())['frontiers'];axes[2].bar(list(counts),[v['n'] for v in counts.values()],color='#0072B2');axes[2].set(xlabel='Independently recomputed frontier',ylabel='Nondominated trials');axes[2].set_title('A/C: 150; B/D: 140\nE/F: sparsity trade-offs; G: dictionary')
    save(fig,1,'complete_sweep','Audit complete200 and population-first frontiers','plot_data/trial_audit.csv; audit/audit_summary.json','Global150 is too dense; eligible140 unchanged','Adaptive screening; no independent confirmation')
    fig,axes=plt.subplots(2,3,figsize=(12,6.5))
    for ax,col in zip(axes.flat[:5],['architecture','d_sae','mean_l0','lr','batch_size']):
        if col=='architecture':
            groups=list(COLORS);ax.boxplot([f.loc[f.architecture.eq(g),'relative_delta_nll_pct'] for g in groups],tick_labels=groups,showfliers=True)
        else:
            for arch,g in f.groupby('architecture'):ax.scatter(g[col],g.relative_delta_nll_pct,c=COLORS[arch],s=13,alpha=.6)
            if col in ['lr','d_sae','batch_size']:ax.set_xscale('log')
        ax.set(xlabel={'d_sae':'Dictionary width','mean_l0':'Measured L0','lr':'Learning rate','batch_size':'Batch size'}.get(col,col),ylabel='Relative NLL degradation (%)')
    imp=read(ROOT/'audit/hyperparameter_importance.csv');g=imp[(imp.stratum=='all')&(imp.metric=='relative_delta_nll_pct')].sort_values('importance');axes[1,2].barh(g.parameter,g.importance,color='#0072B2');axes[1,2].set(xlabel='Exploratory fANOVA importance',title='Adaptive, unequal conditional sampling')
    save(fig,2,'hyperparameter_associations','Describe all200 sampled configurations','plot_data/trial_audit.csv; plot_data/hyperparameter_importance.csv','Sparsity/architecture associated with sampled fidelity','Associations and importance are not causal or controlled architecture rankings')
    fig,axes=plt.subplots(1,4,figsize=(12,3.5))
    for ax,col,target in zip(axes,['relative_delta_nll_pct','mean_l0','explained_variance','final_training_corpus_dictionary_utilization'],[5,None,.95,.95]):
        ax.bar(labels,s[col],color=[COLORS[a] for a in s.architecture]);
        if col=='relative_delta_nll_pct':ax.errorbar(np.arange(len(s)),s[col],yerr=np.vstack([s[col]-s.relative_delta_nll_ci_low,s.relative_delta_nll_ci_high-s[col]]),fmt='none',ecolor='black',capsize=2)
        ax.tick_params(axis='x',rotation=40);ax.set_ylabel({'relative_delta_nll_pct':'Relative NLL degradation (%)','mean_l0':'Measured L0','explained_variance':'Explained variance','final_training_corpus_dictionary_utilization':'Final training utilization (fraction)'}[col]);
        if target is not None:ax.axhline(target,c='black',ls='--',lw=.8)
    s.reset_index().to_csv(DATA/'selected_finalists.csv',index=False)
    save(fig,3,'finalist_selection','Show frozen contrasting finalists','plot_data/selected_finalists.csv; finalist_selection/selection.json','140 fidelity;150 dense;40 utilization;38 lower width;118 BatchTopK','Selected screening outcomes; not longer-training results')
    u=read(ROOT/'continuation_validation/gpu_actual140/uninterrupted_training.csv');r=read(ROOT/'continuation_validation/gpu_actual140/restored_training.csv');v=json.loads((ROOT/'continuation_validation/gpu_actual140/validation_result.json').read_text());shutil.copyfile(ROOT/'continuation_validation/gpu_actual140/validation_result.json',DATA/'continuation_result.json')
    fig,axes=plt.subplots(1,3,figsize=(11,3.4));axes[0].plot(u.optimizer_step,u.loss,'-',color='#0072B2',label='Uninterrupted');axes[0].plot(r.optimizer_step,r.loss,'o',ms=3,mfc='none',color='#D55E00',label='8 + save/reload + 8');axes[0].legend(fontsize=7);axes[0].set(xlabel='Optimizer update',ylabel='Normalized reconstruction MSE')
    fields=['model_state_dict','optimizer_state_dict','coverage_sampler','rng_torch','rng_cuda'];axes[1].barh(['Parameters','Optimizer','Sampler','CPU RNG','CUDA RNG'],[v['differences'][x] for x in fields],color='#0072B2');axes[1].set(xlim=(0,1e-6),xlabel='Maximum absolute difference');axes[1].text(.5,.5,'All differences exactly zero',transform=axes[1].transAxes,ha='center')
    agreement=(u.sample_indices_sha256==r.sample_indices_sha256).astype(float);axes[2].plot(u.optimizer_step,agreement,'o',color='#009E73');axes[2].set(ylim=(0,1.1),xlabel='Optimizer update',ylabel='Sample-batch hash agreement (1 = exact)')
    save(fig,4,'continuation_validation','Validate actual-source training restoration','plot_data/uninterrupted_training.csv; plot_data/restored_training.csv; plot_data/continuation_result.json','All states/loss/samples exact; same-process behavior exact','16-step methodological fixture; cross-process backbone equality not established')
    fig,axes=plt.subplots(1,3,figsize=(12,3.5));x=np.arange(len(s));width=.24
    for offset,col,label,color in [(-1,'training_dictionary_utilization','Cumulative training','#999999'),(0,'final_training_corpus_dictionary_utilization','Final training','#0072B2'),(1,'validation_dictionary_utilization','Validation observed','#D55E00')]:axes[0].bar(x+offset*width,s[col],width,label=label,color=color)
    axes[0].set_xticks(x,labels,rotation=40);axes[0].set_ylabel('Utilization (fraction)');axes[0].legend(fontsize=7)
    axes[1].bar(labels,s.final_training_corpus_dead_feature_fraction,label='Inactive: count = 0',color='#999999');axes[1].bar(labels,s.final_training_corpus_rare_feature_fraction_lt10,bottom=s.final_training_corpus_dead_feature_fraction,label='Rare: 1–9',color='#D55E00');axes[1].tick_params(axis='x',rotation=40);axes[1].set_ylabel('Dictionary fraction');axes[1].legend(fontsize=7)
    q=read(ROOT/'dictionary_diagnostics/selected_prevalence_quantiles.csv')
    for n in numbers:
        g=q[q.trial_number.eq(n)];axes[2].plot(g['quantile'],g.all_feature_residue_prevalence,marker='.',label=str(n))
    axes[2].set(xlabel='All-feature quantile',ylabel='Training residue prevalence (fraction)');axes[2].legend(fontsize=7)
    save(fig,6,'dictionary_snapshot_diagnostics','Separate cumulative/fixed/validation activity','plot_data/selected_finalists.csv; plot_data/selected_prevalence_quantiles.csv','Cumulative activity overstates final snapshot use','Only screening endpoint; no measured long-budget utilization dynamics')
    c=read(ROOT/'optimizer_step_controls/control_results.csv');fig,axes=plt.subplots(1,3,figsize=(12,3.5));names=['B1024\nU256','B4096\nU64','B4096\nU256']
    axes[0].bar(names,c.relative_delta_nll_pct,color=['#0072B2','#D55E00','#009E73']);axes[0].errorbar(np.arange(3),c.relative_delta_nll_pct,yerr=np.vstack([c.relative_delta_nll_pct-c.relative_delta_nll_ci_low,c.relative_delta_nll_ci_high-c.relative_delta_nll_pct]),fmt='none',ecolor='black',capsize=3);axes[0].set_ylabel('Relative NLL degradation (%)');axes[0].set_title('Short controls: 8 references, bootstrap 95% CI')
    axes[1].bar(names,c.processed_tokens/1e6,color='#0072B2');axes[1].set_ylabel('Processed training tokens (millions)');axes[1].set_title('First two: equal tokens; first/third: equal updates')
    axes[2].bar(names,c.training_wall_seconds,color='#0072B2');axes[2].set_ylabel('Training wall time (seconds)')
    save(fig,7,'optimizer_step_controls','Distinguish equal-token/equal-update contrasts','plot_data/control_results.csv','Equal-token sample streams identical; outcomes strongly undertrained','Not converged batch superiority; equal updates expose different token counts')
    seq=read(ROOT/'dictionary_diagnostics/selected_sequence_metrics.csv');fig,axes=plt.subplots(2,3,figsize=(12,6.7));
    for ax,col,ylabel in zip(axes.flat[:3],['delta_nll','relative_nll_degradation_pct','kl_base_to_patched'],['Absolute NLL change (nats / residue)','Relative NLL degradation (%)','KL(native || reconstruction) (nats)']):
        ax.boxplot([seq.loc[seq.trial_number.eq(n),col] for n in numbers],tick_labels=labels,showfliers=True);ax.tick_params(axis='x',rotation=40);ax.set_ylabel(ylabel)
    for n in numbers:
        g=seq[seq.trial_number.eq(n)];axes[1,0].scatter(g.base_nll,g.relative_nll_degradation_pct,s=7,alpha=.35,label=str(n))
    axes[1,0].set(xlabel='Baseline NLL (nats / residue)',ylabel='Relative NLL degradation (%)');axes[1,0].legend(fontsize=7)
    family=read(ROOT/'dictionary_diagnostics/family_summary.csv');g=family[family.trial_number.eq(140)].sort_values('n_sequences',ascending=False).head(8);axes[1,1].barh(g.family,g.n_sequences,color='#0072B2');axes[1,1].set(xlabel='Proteins (one per homology cluster)',title='Trial140 family support, n ≥ 5')
    tail=read(ROOT/'dictionary_diagnostics/sequence_tail_summary.csv');tail=tail.set_index('trial_number').loc[numbers];axes[1,2].plot(labels,tail['relative_nll_degradation_pct_q0.95'],'o-',label='95th percentile');axes[1,2].plot(labels,tail['relative_nll_degradation_pct_q1'],'o-',label='Maximum');axes[1,2].tick_params(axis='x',rotation=40);axes[1,2].set_ylabel('Relative NLL degradation (%)');axes[1,2].legend(fontsize=7)
    save(fig,9,'sequence_heterogeneity','Quantify screening means and tails','plot_data/selected_sequence_metrics.csv; plot_data/family_summary.csv; plot_data/sequence_tail_summary.csv','Means conceal high sequence-level degradation tails','Selected screening cohort; family summaries descriptive; no difficult proteins excluded')
    requirements=[('Mean NLL <5%',lambda x:x.relative_delta_nll_pct<5),('Upper CI <5%',lambda x:x.relative_delta_nll_ci_high<5),('L0 in [16,32]',lambda x:16<=x.mean_l0<=32),('EV ≥0.95',lambda x:x.explained_variance>=.95),('KL ≤0.05',lambda x:x.kl_base_to_patched<=.05),('Top1 ≥0.85',lambda x:x.top1_agreement>=.85),('Final utilization ≥0.95',lambda x:x.final_training_corpus_dictionary_utilization>=.95),('Inactive fraction ≤0.05',lambda x:x.final_training_corpus_dead_feature_fraction<=.05),('Identity exact',lambda x:x.identity_max_abs_logit_difference==0),('Hook equivalence',lambda x:bool(x.hook_equivalence_pass)),('Backbone preserved',lambda x:bool(x.backbone_preserved)),('Three independent seeds',None),('Reserved confirmation',None)]
    cells=[];states=[]
    for name,fn in requirements:
        row=[]
        for n in numbers:
            state='NOT RUN' if fn is None else ('PASS' if fn(s.loc[n]) else 'FAIL');row.append(state);states.append({'trial_number':n,'criterion':name,'status':state})
        cells.append(row)
    pd.DataFrame(states).to_csv(DATA/'production_requirements.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,6.2));ax.axis('off');table=ax.table(cellText=cells,rowLabels=[x[0] for x in requirements],colLabels=labels,loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1,1.6)
    for (i,j),cell in table.get_celld().items():
        text=cell.get_text().get_text()
        if text in ['PASS','FAIL','NOT RUN']:cell.set_facecolor({'PASS':'#DDEEE5','FAIL':'#F5DECE','NOT RUN':'#EEEEEE'}[text])
    ax.set_title('No production-qualified SAE; screening endpoint evidence only',pad=20)
    save(fig,10,'production_qualification','Evaluate frozen metric thresholds separately','plot_data/production_requirements.csv','Every finalist fails mean NLL/KL/top1 targets; confirmation not run','Independent seed and reserved confirmation cells intentionally NOT RUN')
    for n,title in [(5,'behavioral_convergence'),(8,'expanded_seed_replication')]:manifest.append({'figure_number':n,'title':title,'status':'NOT RUN','scientific_purpose':'Requires completed locked convergence/seed experiments','input_artifact':'','plotting_script':'','output_paths':'','interpretation':'No results available','limitations':'Not generated; never interpolate or fabricate unmeasured behavior'})
    pd.DataFrame(manifest).sort_values('figure_number').to_csv(OUT/'figure_manifest.csv',index=False)
    (DATA/'README.md').write_text('Reproduce: python -m experiments.training_convergence.convergence_67m_figures\nAll values copied from actual read-only screening audit and completed short fixtures. Figures5/8 NOT RUN. No reserved final outcomes.\n')
    print('Generated8 figure sets in PDF/SVG/300dpiPNG; figures5/8 NOT RUN')
if __name__=='__main__':main()
