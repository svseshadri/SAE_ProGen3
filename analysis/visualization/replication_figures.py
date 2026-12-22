"""Six focused replication figures consuming one canonical summary directly."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
S=Path('results/summaries/independent_replication');FIG_ROOT=Path('figures');C={140:'#0072B2',40:'#009E73',150:'#E69F00'};STYLE={42:'-',43:'--',44:':'}
FIGURE_TARGETS={
    1:Path('behavioral_fidelity/01_reproducible_behavioral_convergence.png'),
    2:Path('dictionary_quality/01_reproducible_dictionary_formation.png'),
    3:Path('dictionary_quality/02_fidelity_dictionary_tradeoff.png'),
    4:Path('feature_reproducibility/01_cross_seed_geometric_correspondence.png'),
    5:Path('feature_reproducibility/02_heldout_activation_correspondence.png'),
    6:Path('behavioral_fidelity/02_sequence_behavioral_reproducibility.png'),
}
def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white'});manifest=[]
    m=pd.read_csv(S/'seed_checkpoint_metrics.csv');m=m[m.cohort_name.eq('validation')];f=pd.read_csv(S/'final_seed_metrics.csv');ds=pd.read_csv(S/'dictionary_utilization_summary.csv');rec=pd.read_csv(S/'feature_recovery_summary.csv');bs=pd.read_csv(S/'between_seed_summary.csv');geo=pd.read_csv(S/'cross_seed_geometry_summary.csv');gq=pd.read_csv(S/'cross_seed_geometry_quantiles.csv');labels=[f'{n}/{s}' for n in [140,40] for s in [42,43,44]]
    def save(fig,number,title,inputs,purpose,limits):
        for ax,letter in zip(fig.axes,'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):ax.text(-.13,1.04,letter,transform=ax.transAxes,fontweight='bold')
        fig.tight_layout(pad=1.5,w_pad=2.5,h_pad=2)
        p=FIG_ROOT/FIGURE_TARGETS[number];p.parent.mkdir(parents=True,exist_ok=True);fig.savefig(p,dpi=300,bbox_inches='tight')
        plt.close(fig);manifest.append(dict(figure_number=number,title=title,status='COMPLETE',scientific_purpose=purpose,source_tables=';'.join(str(S/i) for i in inputs),command='python -m analysis.visualization.replication_figures',output_paths=str(p),limitations=limits))
    def curves(ax,frame,key,n=None,ylabel=None):
        for (trial,seed),g in frame.groupby(['trial','seed' if 'seed' in frame else 'init_seed']):
            if n is not None and trial!=n:continue
            g=g.sort_values('tokens');ax.plot(g.tokens/1e6,g[key],color=C[trial],ls=STYLE[seed],marker={42:'o',43:'s',44:'^'}[seed],ms=3,lw=1,label=f'{int(trial)}, seed {int(seed)}')
        ax.set(xlabel='Processed activation tokens (millions)',ylabel=ylabel or key.replace('_',' '))
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,n in zip(axes[0,:2],[140,40]):curves(ax,m,'relative_delta_nll_pct',n,'Relative NLL degradation (%)');ax.axhline(5,c='black',ls='--',lw=.7);ax.set_title(f'Trial {n}');ax.legend(fontsize=6)
    curves(axes[0,2],m,'kl_base_to_patched',ylabel='KL(native||reconstruction) (nats/residue)');axes[0,2].axhline(.05,c='black',ls='--',lw=.7)
    for ax,key,label in [(axes[1,0],'relative_delta_nll_pct','Final relative NLL degradation (%)'),(axes[1,1],'kl_base_to_patched','Final KL (nats/residue)')]:
        for i,n in enumerate([140,40]):
            vals=f[f.trial.eq(n)][key];ax.scatter(np.full(3,i)+np.linspace(-.08,.08,3),vals,c=C[n],s=16);ax.errorbar(i,vals.mean(),yerr=vals.std(ddof=1),fmt='D',c='black',capsize=4,ms=4)
        ax.set_xticks([0,1],['140','40']);ax.set(xlabel='Configuration',ylabel=label)
    g=bs[bs.metric.eq('relative_delta_nll_pct')]
    for n in [140,40]:a=g[g.trial.eq(n)].sort_values('tokens');axes[1,2].plot(a.tokens/1e6,a.sd,'o-',c=C[n],label=str(n))
    axes[1,2].set(xlabel='Tokens (millions)',ylabel='Between-seed NLL SD (percentage points)');axes[1,2].legend(fontsize=7)
    save(fig,1,'reproducible_behavioral_convergence',['seed_checkpoint_metrics.csv','final_seed_metrics.csv','between_seed_summary.csv'],'Four matched validation checkpoints; final individual seeds and sample SD.','Internal reused256-protein cohort;3seeds withfixeddataorder; SD isnotproteinCI.')
    fig,axes=plt.subplots(2,4,figsize=(14,7))
    for ax,key,label in zip(axes[0],['utilization','inactive','rare','supported'],['Utilization (fraction)','Inactive fraction','Rare fraction (1–9 firings)','Supported fraction (>=10 firings)']):curves(ax,ds,key,ylabel=label)
    axes[0,0].legend(fontsize=6)
    for ax,key,label in [(axes[1,0],'gross_reactivated67_final','Gross inactive67M→active268M features'),(axes[1,1],'recovered_supported_fraction','Recovered features supported at268M (fraction)')]:
        ax.bar(labels,rec[key],color=[C[n] for n in rec.trial]);ax.tick_params(axis='x',rotation=45);ax.set(xlabel='Trial / seed',ylabel=label)
    curves(axes[1,2],ds,'top1pct_mass_share',ylabel='Top1% activation-mass share');curves(axes[1,3],ds,'effective_mass_features',ylabel='Effective mass features (inverse Simpson)')
    save(fig,2,'reproducible_dictionary_formation',['dictionary_utilization_summary.csv','feature_recovery_summary.csv'],'Seven measured snapshots; gross recovery from saved feature arrays, not net utilization.','Observed activity/support isnotsemanticrecovery; no independentfeature-level inference.')
    fig,axes=plt.subplots(2,3,figsize=(12,7));dense=pd.read_csv('results/summaries/training_convergence_268m/checkpoint_metrics.csv');dense=dense[(dense.trial_number==150)&(dense.tokens==268435456)&dense.cohort.eq('validation')].iloc[0]
    for ax,x,y,xlabel,ylabel in [(axes[0,0],'final_training_corpus_dictionary_utilization','relative_delta_nll_pct','Final dictionary utilization','Relative NLL degradation (%)'),(axes[0,1],'final_training_corpus_dictionary_utilization','kl_base_to_patched','Final dictionary utilization','KL (nats/residue)'),(axes[1,0],'nmse','relative_delta_nll_pct','NMSE (unitless)','Relative NLL degradation (%)'),(axes[1,1],'explained_variance','relative_delta_nll_pct','Explained variance','Relative NLL degradation (%)'),(axes[1,2],'mean_l0','top1_agreement','Mean L0 (features/residue)','Top1 agreement (fraction)')]:
        for r in f.itertuples():ax.scatter(getattr(r,x),getattr(r,y),c=C[r.trial],marker={42:'o',43:'s',44:'^'}[r.init_seed],s=25)
        ax.scatter(dense[x],dense[y],c=C[150],marker='*',s=80,label='Dense150, seed42');ax.set(xlabel=xlabel,ylabel=ylabel)
    axes[0,0].legend(fontsize=6);axes[0,0].axhline(5,c='black',ls='--',lw=.6);axes[0,1].axhline(.05,c='black',ls='--',lw=.6);axes[1,2].axhline(.85,c='black',ls='--',lw=.6)
    axes[0,2].bar(labels,f.mean_l0,color=[C[n] for n in f.trial]);axes[0,2].axhspan(16,32,color='grey',alpha=.1);axes[0,2].axhline(32,c='black',ls='--',lw=.6);axes[0,2].tick_params(axis='x',rotation=45);axes[0,2].set(ylabel='Realized L0 (features/residue)',xlabel='Trial / seed')
    save(fig,3,'fidelity_dictionary_tradeoff',['final_seed_metrics.csv','../training_convergence_268m/checkpoint_metrics.csv'],'Allsixprimaryseeds plusclearlymarkeddensediagnostic.','Configurations differ beyondwidth; no causalarchitectureeffect; no productionqualifiedmodel.')
    fig,axes=plt.subplots(2,3,figsize=(12,7));nullcolors={'actual':'#0072B2','isotropic_width_matched':'#999999','rotated_target_Gram_preserved':'#D55E00','EXPLORATORY_coordinate_moment_matched':'#CC79A7'}
    for row,n in enumerate([140,40]):
        for (kind,sa,sb),g in gq[(gq.trial==n)&gq.direction.eq('forward')].groupby(['kind','seed_a','seed_b']):axes[row,0].plot(g.cosine,g['quantile'],color=nullcolors[kind],alpha=.7,label=kind if (sa,sb)==(42,43) else None)
        for offset,kind in [(-.3,'actual'),(-.1,'isotropic_width_matched'),(.1,'rotated_target_Gram_preserved'),(.3,'EXPLORATORY_coordinate_moment_matched')]:
            g=geo[(geo.trial==n)&geo.kind.eq(kind)&geo.direction.eq('forward')].sort_values(['seed_a','seed_b']);axes[row,1].bar(np.arange(3)+offset,g.reciprocal_fraction,.2,color=nullcolors[kind]);axes[row,2].bar(np.arange(3)+offset,g.ambiguity_fraction_gap_lt02,.2,color=nullcolors[kind])
        axes[row,0].set(title=f'Trial{n}',xlabel='Signed nearest-neighbor decoder cosine',ylabel='Feature ECDF');axes[row,0].legend(fontsize=5)
        for ax,label in zip(axes[row,1:],['Reciprocal-match fraction','Ambiguous gap<.02 fraction']):ax.set_xticks(range(3),['42/43','42/44','43/44']);ax.set(xlabel='Initialization seed pair',ylabel=label)
    save(fig,4,'cross_seed_geometric_correspondence',['cross_seed_geometry_summary.csv','cross_seed_geometry_quantiles.csv'],'Exact signed blockwise matching withwidth/dimensionmatchednulls andreciprocity.','Nulls synthetic, notsemanticnegativecontrols; featureindicesnotassumedaligned; no forcedbijection.')
    path=S/'activation_correspondence_summary.csv'
    if path.exists():
        a=pd.read_csv(path);q=pd.read_csv(S/'activation_correspondence_quantiles.csv');bins=pd.read_csv(S/'geometric_activation_bins.csv');fig,axes=plt.subplots(2,3,figsize=(12,7))
        for row,n in enumerate([140,40]):
            for (kind,sa,sb),g in q[(q.trial==n)&q.metric.eq('pearson')&q.kind.str.startswith('common_eligible')].groupby(['kind','seed_a','seed_b']):axes[row,0].plot(g.value,g['quantile'],color=C[n] if kind.endswith('geometric_match') else '#D55E00',alpha=.7,label='Geometric' if kind.endswith('geometric_match') else 'Prevalence control')
            handles,legend_labels=axes[row,0].get_legend_handles_labels();unique=dict(zip(legend_labels,handles));axes[row,0].legend(unique.values(),unique.keys(),fontsize=6)
            axes[row,0].set(title=f'Trial {n}\nCommon assessable matches',xlabel='Assessment activation r',ylabel='Feature ECDF')
            g=bins[bins.trial.eq(n)];axes[row,1].scatter(g.cosine_bin_center,g.activation_bin_center,s=np.clip(g.n_features/3,2,60),c=C[n],alpha=.3);axes[row,1].set(xlabel='Decoder cosine (binned)',ylabel='Activation Pearson r (binned)')
            g=a[(a.trial==n)&a.kind.eq('geometric_match')];x=np.arange(3);axes[row,2].bar(x,g.eligible_matches,color=C[n],label='Assessable');axes[row,2].bar(x,g.unassessable_matches,bottom=g.eligible_matches,color='#BBBBBB',label='Insufficient/constant');axes[row,2].set_xticks(x,['42/43','42/44','43/44']);axes[row,2].set(xlabel='Seed pair',ylabel='Matched feature count');axes[row,2].legend(fontsize=6)
        save(fig,5,'heldout_activation_correspondence',['activation_correspondence_summary.csv','activation_correspondence_quantiles.csv','geometric_activation_bins.csv'],'Cached32development/32assessmentproteins; common-supportcontrol ECDF; allunassessablematches counted.','Boundedreusedinternalpilot,notexternalconfirmation/semantics. Sparseeligibility andpairedcontrols conditionalonfixedmatches.')
    else:manifest.append(dict(figure_number=5,title='heldout_activation_correspondence',status='NOT RUN',limitations='No validatedheldoutactivationresults'))
    p=pd.read_csv(S/'per_protein_seed_summary.csv');fig,axes=plt.subplots(2,3,figsize=(12,7))
    for row,n in enumerate([140,40]):
        g=p[p.trial==n];axes[row,0].scatter(g.relative_nll_degradation_pct_mean,g.relative_nll_degradation_pct_sd,c=C[n],s=8,alpha=.5);axes[row,0].set(title=f'Trial{n}',xlabel='Per-protein mean NLL degradation (%)',ylabel='Between-seed SD (percentage points)')
        for offset,(key,label) in enumerate([('relative_nll_degradation_pct_mean','NLLdegradation (%)'),('relative_nll_degradation_pct_sd','NLL SD (pp)')]):
            v=np.sort(g[key]);axes[row,offset+1].plot(v,np.arange(1,len(v)+1)/len(v),c=C[n]);axes[row,offset+1].set(xlabel=label,ylabel='Protein ECDF')
    a=p[p.trial==140].set_index(['accession','source_sequence_id','cluster_id']);b=p[p.trial==40].set_index(['accession','source_sequence_id','cluster_id']);delta=a.relative_nll_degradation_pct_mean-b.relative_nll_degradation_pct_mean;axes[1,1].clear();v=np.sort(delta);axes[1,1].plot(v,np.arange(1,len(v)+1)/len(v));axes[1,1].axvline(0,c='black',ls='--',lw=.6);axes[1,1].set(xlabel='140−40 per-protein mean NLL change (pp)',ylabel='Protein ECDF')
    save(fig,6,'sequence_behavioral_reproducibility',['per_protein_seed_summary.csv','sequence_consistency_summary.csv','configuration_comparison.csv'],'All256proteins retained; per-protein seedvariability, pairedconfigurationeffects andtails.','Modelconditionaldescriptive evidence; seedvariation distinctfromclusteruncertainty; nobiologicalcause inferred.')
    pd.DataFrame(manifest).to_csv(S/'figure_manifest.csv',index=False)
    print('Generated focused replication figures from single canonical summary; 300-DPI PNG only')
if __name__=='__main__':main()
