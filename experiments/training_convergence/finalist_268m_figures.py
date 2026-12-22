"""Fifteen final measured conventional panels and compact reproducible inputs."""
from pathlib import Path
import argparse,json,shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.training_convergence.convergence_268m_figures import FILES as OLD
from experiments.training_convergence.convergence_134m_figures import COLORS,NUMBERS,LABELS
ROOT=Path('results/20261213/sprint6a');OUT=Path('figures/20261213/sprint6a');SUMMARY=Path('results/summaries/training_convergence_268m')
FILES={k:v.replace('audit/','conventional_audit/') for k,v in OLD.items() if k not in ['continuation_gate_results','next_stage_runtime_projection']}
FILES['campaign_audit']='conventional_audit/campaign_audit.csv'
FILES['behavioral_validation_summary']='histories/checkpoint_metrics.csv'
FILES['replication_resource_projection']='replication_preparation/replication_resource_projection.csv'
def main(source=None):
    data=OUT/'plot_data';data.mkdir(parents=True,exist_ok=True);SUMMARY.mkdir(parents=True,exist_ok=True);frames={};manifest=[]
    for key,path in FILES.items():
        origin=Path(source)/(key+'.csv') if source else ROOT/path;shutil.copyfile(origin,data/(key+'.csv'));frames[key]=pd.read_csv(origin)
        if not source:shutil.copyfile(origin,SUMMARY/(key+'.csv'))
    if not source:
        for p in ['reference_lock/reference_checkpoint_lock.json','reference_lock/conventional_campaign_decision.json','conventional_audit/candidate_configurations.json','replication_preparation/replication_manifest.json'] :shutil.copyfile(ROOT/p,SUMMARY/Path(p).name)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none','pdf.fonttype':42})
    def save(fig,n,title,inputs,meaning,limits='Exploratory reused validation; seed42 only; no independent confirmation.'):
        extra_labels={'supported':'Supported-feature fraction (>=10 firings)','top5pct_mass_share':'Mass in top5% features (fraction)','effective_mass_features':'Effective activation-mass feature count','final_training_corpus_dictionary_utilization':'Training dictionary utilization (fraction)','relative_nll_degradation_pct_change':'Relative NLL change (percentage points)','delta_nll_change':'ΔNLL change (nats / residue)','kl_base_to_patched_change':'KL change (nats / residue)','relative_nll_degradation_pct_q0.5':'Median relative NLL degradation (%)','relative_nll_degradation_pct_q0.95':'95th percentile relative NLL degradation (%)','relative_nll_degradation_pct_q1':'Maximum relative NLL degradation (%)','nll_improvement_pp_per_million_tokens':'NLL benefit (pp / million tokens)','kl_reduction_per_million_tokens':'KL reduction (nats / residue / million tokens)','nll_improvement_pp_per_minute':'NLL benefit (pp / wall minute)'}
        labels={key.replace('_',' '):value for key,value in {**LABELS,**extra_labels}.items()}
        for ax,letter in zip(fig.axes,'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
            ax.set_xlabel(labels.get(ax.get_xlabel(),ax.get_xlabel()));ax.set_ylabel(labels.get(ax.get_ylabel(),ax.get_ylabel()))
            ax.set_title(ax.get_title().replace('development32','Development (32 proteins)').replace('validation256','Validation (256 proteins)'))
            ax.text(-.12,1.04,letter,transform=ax.transAxes,fontweight='bold')
        fig.tight_layout();paths=[]
        for ext in ['png']:
            p=OUT/f'{n:02d}_{title}.{ext}';fig.savefig(p,dpi=300,bbox_inches='tight');paths.append(str(p))
        plt.close(fig);manifest.append(dict(figure_number=n,title=title,scientific_purpose=meaning,input_artifact=inputs,plotting_script='python -m experiments.training_convergence.finalist_268m_figures --from-summary results/summaries/training_convergence_268m',output_paths=';'.join(paths),interpretation=meaning,limitations=limits,status='COMPLETE'))
    def curves(ax,f,x,y,cohort=None):
        if cohort:f=f[f.cohort.eq(cohort)]
        for n in NUMBERS:
            g=f[f.trial_number.eq(n)].sort_values(x);ax.plot(g[x]/1e6 if x in ['tokens','tokens_processed'] else g[x],g[y],color=COLORS[n],label=str(n),marker='o' if len(g)<10 else None,ms=3,lw=.9)
        ax.set(xlabel='Activation tokens (millions)' if x in ['tokens','tokens_processed'] else x.replace('_',' '),ylabel=y.replace('_',' '))
    def panel(n,title,f,ys,meaning,cohort=None,x='tokens',inputs=''):
        fig,axes=plt.subplots(1,len(ys),figsize=(4*len(ys),3.5),squeeze=False)
        for ax,y in zip(axes[0],ys):curves(ax,f,x,y,cohort)
        axes[0,0].legend(fontsize=7);save(fig,n,title,inputs,meaning);return fig
    t=frames['training_curve_summary'];m=frames['checkpoint_metrics'];e=frames['paired_checkpoint_changes'];d=frames['dictionary_utilization_summary']
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,n in zip(axes.flat,NUMBERS):
        curves(ax,t[t.trial_number.eq(n)],'tokens_processed','normalized_reconstruction_mse');ax.set_yscale('log');ax.set_title(f'Trial {n}')
        for b in [33.554432,67.108864,134.217728]:ax.axvline(b,c='black',ls='--',lw=.6)
    axes.flat[-1].axis('off');save(fig,1,'complete_training_trajectories','training_curve_summary.csv','Measured original training and three continuation stages; no smoothing.')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    curves(axes[0,0],frames['development_curve_summary'],'tokens_processed','development_nmse');axes[0,0].set_title('Original4096 normalized prefix')
    curves(axes[0,1],m,'tokens','nmse','development');axes[0,1].set_title('Development32')
    curves(axes[0,2],m,'tokens','nmse','validation');axes[0,2].set_title('Validation256')
    for ax,y in zip(axes[1],['explained_variance','reconstruction_cosine','mse']):curves(ax,m,'tokens',y,'validation');ax.set_title('Validation256')
    axes[0,0].legend(fontsize=7);save(fig,2,'numerical_validation','checkpoint_metrics.csv;development_curve_summary.csv','Four full-validation checkpoints; normalized prefix and raw-hidden cohorts are distinct.')
    fig,axes=plt.subplots(2,5,figsize=(16,6))
    for row,cohort in enumerate(['development','validation']):
        for ax,y in zip(axes[row],['relative_delta_nll_pct','delta_nll','kl_base_to_patched','top1_agreement','topk_set_overlap']):
            curves(ax,m,'tokens',y,cohort);ax.set_title(cohort+('32' if row==0 else '256'))
            if y in ['relative_delta_nll_pct','kl_base_to_patched']:
                lo,hi=('relative_delta_nll_ci_low','relative_delta_nll_ci_high') if y=='relative_delta_nll_pct' else ('kl_ci_low','kl_ci_high')
                for n in NUMBERS:
                    g=m[(m.trial_number==n)&(m.cohort==cohort)].sort_values('tokens');ax.errorbar(g.tokens/1e6,g[y],yerr=np.vstack([g[y]-g[lo],g[hi]-g[y]]),fmt='none',ecolor=COLORS[n],capsize=2,lw=.6)
                ax.axhline(5 if y=='relative_delta_nll_pct' else .05,c='black',ls='--',lw=.7)
    axes[0,0].legend(fontsize=7);save(fig,3,'behavioral_convergence','checkpoint_metrics.csv','Dense150 mean NLL below5%; no candidate meets all production conditions.')
    fig,axes=plt.subplots(2,4,figsize=(15,6))
    for col,contrast in enumerate(['33to67','67to134','134to268','33to268']):
        g=e[e.contrast.eq(contrast)].set_index('trial_number').loc[NUMBERS]
        for row,key in enumerate(['relative_nll_degradation_pct','kl_base_to_patched']):
            v=-g[key+'_change'];lo=-g[key+'_change_ci_high'];hi=-g[key+'_change_ci_low'];ax=axes[row,col];ax.bar(list(map(str,NUMBERS)),v,color=[COLORS[n] for n in NUMBERS]);ax.errorbar(range(5),v,yerr=np.vstack([v-lo,hi-v]),fmt='none',ecolor='black',capsize=2);ax.axhline(0,c='black',lw=.6);ax.set(title=contrast+(' PRIMARY' if contrast=='134to268' else ''),xlabel='Trial',ylabel='NLL benefit (pp)' if row==0 else 'KL reduction (nats / residue)')
    save(fig,4,'paired_checkpoint_benefit','paired_checkpoint_changes.csv','2000 whole-cluster bootstrap draws, seed42; positive values indicate benefit.')
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,key in zip(axes,['nll_improvement_pp_per_million_tokens','kl_reduction_per_million_tokens','nll_improvement_pp_per_minute']):
        for offset,c,alpha in [(-.25,'33to67',.35),(0,'67to134',.65),(.25,'134to268',1)]:
            g=e[e.contrast.eq(c)].set_index('trial_number').loc[NUMBERS];ax.bar(np.arange(5)+offset,g[key],.25,color=[COLORS[n] for n in NUMBERS],alpha=alpha,label=c)
        ax.set_xticks(range(5),list(map(str,NUMBERS)));ax.set(xlabel='Trial',ylabel=key.replace('_',' '));ax.axhline(0,c='black',lw=.6)
    axes[0].legend(fontsize=7);save(fig,5,'marginal_training_returns','paired_checkpoint_changes.csv','Measured marginal returns; no scaling-law extrapolation.')
    panel(6,'dictionary_recovery',d,['utilization','inactive','rare','supported'],'Seven complete training-residue snapshots; support means >=10 observed firings.',inputs='dictionary_utilization_summary.csv')
    fig,axes=plt.subplots(2,3,figsize=(12,6));extra_axes=axes[1];axes=axes[0];trans=frames['feature_transition_summary']
    for ax,n in zip(axes[:2],[140,40]):
        g=trans[(trans.trial_number==n)&(trans.from_tokens==134217728)&(trans.to_tokens==268435456)];mat=g.pivot(index='before',columns='after',values='dictionary_fraction').reindex(index=['inactive','rare_1_to_9','supported_ge10'],columns=['inactive','rare_1_to_9','supported_ge10']);ax.imshow(mat,cmap='Blues',vmin=0,vmax=1)
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{mat.iloc[i,j]:.1%}',ha='center',va='center')
        ax.set_xticks(range(3),['Inactive','Rare','Supported'],rotation=25);ax.set_yticks(range(3),['Inactive','Rare','Supported']);ax.set(title=f'{n}:134M→268M',xlabel='After',ylabel='Before')
    g=frames['feature_lineage_summary'].set_index('trial_number').loc[NUMBERS];axes[2].bar(list(map(str,NUMBERS)),g.recovered_supported_final,label='Supported');axes[2].bar(list(map(str,NUMBERS)),g.recovered_rare_final,bottom=g.recovered_supported_final,label='Rare');axes[2].set(xlabel='Trial',ylabel='Inactive67M, active268M features');axes[2].legend(fontsize=7)
    for ax,key in zip(extra_axes,['top1pct_mass_share','top5pct_mass_share','effective_mass_features']):curves(ax,d,'tokens',key)
    save(fig,7,'feature_states_concentration','feature_transition_summary.csv;feature_lineage_summary.csv','State recovery is nonmonotonic; activity is not biological interpretation.')
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,x,y in zip(axes,['nmse','nmse','explained_variance'],['relative_delta_nll_pct','kl_base_to_patched','relative_delta_nll_pct']):
        for n in NUMBERS:
            g=m[(m.trial_number==n)&(m.cohort=='validation')].sort_values('tokens');ax.plot(g[x],g[y],'o-',color=COLORS[n],label=str(n),ms=3)
        ax.set(xlabel=x.replace('_',' '),ylabel=y.replace('_',' '))
    axes[0].legend(fontsize=7);save(fig,8,'numerical_behavioral_fidelity','checkpoint_metrics.csv','Numerical fidelity and behavioral preservation are distinct dependent measurements.')
    fig,axes=plt.subplots(2,2,figsize=(9,7));geo=frames['geometry_quantiles']
    for row,n in enumerate([140,40]):
        for ax,direction in zip(axes[row],['decoder','encoder']):
            for group,color in [('reactivated','#D55E00'),('persistent_supported_all7','#009E73'),('persistent_inactive_all7','#777777')]:
                g=geo[(geo.trial_number==n)&(geo.from_tokens==134217728)&(geo.to_tokens==268435456)&(geo.direction==direction)&(geo.group==group)];ax.plot(g.cosine,g['quantile'],label=group.replace('_',' '),color=color)
            ax.set(title=f'{n} {direction}',xlabel='134M vs268M same-index cosine',ylabel='Feature quantile')
    axes[0,0].legend(fontsize=6);save(fig,9,'within_trajectory_feature_geometry','geometry_quantiles.csv;feature_geometry_summary.csv','Same-index geometric drift; no semantic correspondence or splitting claim.')
    fig,axes=plt.subplots(2,3,figsize=(12,6));tail_axes=axes[1];axes=axes[0];p=frames['paired_sequence_changes']
    for n in NUMBERS:
        g=p[p.trial_number==n]
        for ax,key in zip(axes,['relative_nll_degradation_pct_change','delta_nll_change','kl_base_to_patched_change']):
            v=np.sort(g[key]);ax.plot(v,np.arange(1,len(v)+1)/len(v),color=COLORS[n],label=str(n));ax.axvline(0,c='black',lw=.6);ax.set(xlabel=key.replace('_',' '),ylabel='Sequence ECDF')
    tails=frames['sequence_tail_summary']
    for n in NUMBERS:
        g=tails[tails.trial_number==n].set_index('stage').loc[['33M','67M','134M','268M']]
        for ax,key in zip(tail_axes,['relative_nll_degradation_pct_q0.5','relative_nll_degradation_pct_q0.95','relative_nll_degradation_pct_q1']):ax.plot(range(4),g[key],'o-',color=COLORS[n],ms=3);ax.set_xticks(range(4),['33M','67M','134M','268M']);ax.set(xlabel='Checkpoint',ylabel=key.replace('_',' '))
    axes[0].legend(fontsize=7);save(fig,10,'sequence_behavior_heterogeneity','paired_sequence_changes.csv;sequence_tail_summary.csv','Primary134→268M effects include both improved and worsened proteins; tails retained.')
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for ax,x,y in zip(axes,['final_training_corpus_dictionary_utilization','final_training_corpus_dictionary_utilization','mean_l0'],['relative_delta_nll_pct','kl_base_to_patched','relative_delta_nll_pct']):
        for n in NUMBERS:
            g=m[(m.trial_number==n)&(m.cohort=='validation')].sort_values('tokens');ax.plot(g[x],g[y],'o-',color=COLORS[n],label=str(n),ms=3)
        ax.set(xlabel=x.replace('_',' '),ylabel=y.replace('_',' '));ax.axhline(.05 if y=='kl_base_to_patched' else 5,c='black',ls='--',lw=.6)
    axes[0].legend(fontsize=7);save(fig,11,'fidelity_dictionary_quality','checkpoint_metrics.csv','High dictionary utilization alone does not establish fidelity or interpretability.')
    fig,axes=plt.subplots(1,2,figsize=(10,3.5));drift=frames['per_sequence_drift'];ns=frames['numerical_repeatability_summary']
    g=drift[drift.trial_number==140];v=np.sort(g.native_nll_drift);axes[0].plot(v,np.arange(1,len(v)+1)/len(v));axes[0].set(xlabel='Native NLL drift (nats / residue)',ylabel='Sequence ECDF')
    g=ns.set_index('trial_number').loc[NUMBERS]
    for offset,key,marker in [(-.15,'primary_relative_change_mean','o'),(0,'common_denominator_change_mean','s'),(.15,'common_native_change_mean','x')]:axes[1].scatter(np.arange(5)+offset,g[key],label=key.replace('_mean',''),marker=marker)
    axes[1].set_xticks(range(5),list(map(str,NUMBERS)));axes[1].set(xlabel='Trial',ylabel='Mean NLL change (pp)');axes[1].legend(fontsize=6);save(fig,12,'numerical_repeatability','numerical_repeatability_summary.csv;per_sequence_drift.csv','Saved native drift and algebraic sensitivities; no claim of identical cross-process bf16 logits.')
    qual=frames['production_qualification'];criteria=qual.criterion.drop_duplicates();cells=[]
    for c in criteria:
        row=[]
        for n in NUMBERS:
            r=qual[(qual.criterion==c)&(qual.trial_number==n)].iloc[0];row.append(str(r.status)+(f' {r.observed:.4g}' if pd.notna(r.observed) and isinstance(r.observed,(float,int)) else ''))
        cells.append(row)
    fig,ax=plt.subplots(figsize=(12,8));ax.axis('off');table=ax.table(cellText=cells,rowLabels=list(criteria),colLabels=list(map(str,NUMBERS)),loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(6.5);table.scale(1,1.8);save(fig,13,'production_qualification','production_qualification.csv','No production-qualified candidate; dense150 point NLL pass alone insufficient.')
    fig,ax=plt.subplots(figsize=(10,4));ax.axis('off');ax.text(.02,.92,'Completed conventional endpoint: 268,435,456 tokens per candidate',fontsize=13,weight='bold',va='top');ax.text(.02,.72,'Lock trial140: sparse reference (L0≈32)\nLock trial40: utilization contrast (L0≈32)\nLock trial150: dense fidelity diagnostic (L0≈64)\n\nNo automatic536M continuation.\nNext prepared experiment: fresh seeds43/44 for140/40.\nFour full replicas NOT LAUNCHED; no production or causal promotion.',fontsize=11,va='top');save(fig,14,'conventional_research_decision','conventional_campaign_decision.json;reference_checkpoint_lock.json','Close planned conventional campaign and preserve exact reference identities.')
    fig,axes=plt.subplots(2,3,figsize=(12,6));optimizer_axes=axes[0];axes=axes[1]
    for ax,key in zip(optimizer_axes,['gradient_norm','learning_rate','mean_l0']):curves(ax,t,'tokens_processed',key)
    rt=frames['runtime'].set_index('trial_number').loc[NUMBERS];axes[0].bar(list(map(str,NUMBERS)),rt.approx_tokens_per_second/1000,color=[COLORS[n] for n in NUMBERS]);axes[0].set(xlabel='Trial',ylabel='Measured training throughput (1000tokens/s)');axes[1].bar(list(map(str,NUMBERS)),rt.observed_candidate_window_seconds/60,color=[COLORS[n] for n in NUMBERS]);axes[1].set(xlabel='Trial',ylabel='Measured final134M stage (minutes)');proj=frames['replication_resource_projection'];labels=[f'{r.trial_number}/{r.seed}' for r in proj.itertuples()];axes[2].bar(labels,proj.total_estimated_seconds/60,label='Estimate');axes[2].errorbar(range(4),proj.total_estimated_seconds/60,yerr=np.vstack([np.zeros(4),(proj.planning_seconds20pct-proj.total_estimated_seconds)/60]),fmt='none',ecolor='black');axes[2].set(xlabel='Future trial / seed',ylabel='Projected full268M runtime (minutes)');save(fig,15,'optimizer_computational_diagnostics','runtime.csv;replication_resource_projection.csv','Future four-run estimates with20% planning headroom; not measured replica runtimes.','Full-replica peakGPUmemory not measured; bounded smoke recorded separately.')
    pd.DataFrame(manifest).to_csv(OUT/'figure_manifest.csv',index=False)
    pd.DataFrame(manifest).to_csv(SUMMARY/'figure_manifest.csv',index=False)
    (SUMMARY/'README.md').write_text('Sprint6A compact measured conventional summary. Reproduce all15 figures:\n\n    python -m experiments.training_convergence.finalist_268m_figures --from-summary results/summaries/training_convergence_268m\n\nPaired primary134→268M,2000 cluster draws seed42. Positive benefit is minus after-before change. NLL degradation is percentage; KL native||reconstruction nats/residue. Fullvalidation256sequences/256recordedclusters/67783residues. Prefix,development32 and validation scopes differ. No independentseed results, reserved368 outcomes, production qualification or causal claims. References are paths+SHA, never copiedweights. Projections are planning estimates. Full raw histories remain local.\n')
    print('15 figures exported PDF SVG PNG300dpi')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--from-summary');a=parser.parse_args();main(a.from_summary)
