"""Plot measured Sprint5B trajectories with explicit cohort separation."""
from pathlib import Path
import shutil,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('results/20261211/sprint5b');OUT=Path('figures/20261211/sprint5b');DATA=OUT/'plot_data'
COLORS={140:'#0072B2',150:'#E69F00',40:'#009E73',38:'#CC79A7',118:'#D55E00'}
NUMBERS=[140,150,40,38,118]
LABELS={'relative_delta_nll_pct':'Relative NLL degradation (%)','delta_nll':'ΔNLL (nats / residue)','kl_base_to_patched':'KL(native || reconstruction) (nats / residue)',
 'top1_agreement':'Top-1 agreement (fraction)','topk_set_overlap':'Top-5 overlap (fraction)','nmse':'Reconstruction NMSE (unitless)','mse':'Reconstruction MSE (hidden units²)',
 'explained_variance':'Explained variance (fraction)','reconstruction_cosine':'Reconstruction cosine (unitless)','normalized_reconstruction_mse':'Normalized batch training MSE','loss':'Total normalized training objective',
 'gradient_norm':'Gradient L2 norm','learning_rate':'Learning rate','mean_l0':'Mean L0 (features / evaluated token)','regularizer':'Regularization objective (unitless)',
 'development_nmse':'Prefix normalized NMSE (unitless)','utilization':'Final dictionary utilization (fraction)','inactive':'Inactive-feature fraction','rare':'Rare-feature fraction (1–9 firings)',
 'top1pct_mass_share':'Activation mass in top1% features (fraction)','activation_density':'Activation density (fraction)','conditional_nonzero_activation_magnitude':'Conditional magnitude (SAE units)'}

def main(summary=None):
    DATA.mkdir(parents=True,exist_ok=True);manifest=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','svg.fonttype':'none','pdf.fonttype':42})
    def read(name,source):
        origin=(Path(summary)/(name+'.csv')) if summary else ROOT/source
        shutil.copyfile(origin,DATA/(name+'.csv'));return pd.read_csv(DATA/(name+'.csv'))
    training=read('training_curve_summary','histories/training_curve_summary.csv');prefix=read('development_curve_summary','histories/prefix_development.csv');metrics=read('checkpoint_metrics','histories/checkpoint_metrics.csv');effects=read('paired_checkpoint_changes','paired/paired_checkpoint_changes.csv');dictionary=read('dictionary_utilization_summary','dictionary/dictionary_utilization_summary.csv');transitions=read('feature_transition_summary','dictionary/feature_transition_summary.csv');distributions=read('feature_distribution_quantiles','dictionary/distribution_quantiles.csv');paired=read('paired_sequence_changes','paired/paired_sequence_changes.csv');tails=read('sequence_tail_summary','paired/sequence_tail_summary.csv');qualification=read('production_qualification','audit/production_qualification.csv');runtime=read('runtime','audit/runtime.csv');family=read('family_changes','paired/family_changes.csv')
    def save(fig,n,title,purpose,inputs,interpretation,limits):
        for ax,letter in zip(fig.axes,'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):ax.text(-.13,1.06,letter,transform=ax.transAxes,fontweight='bold',fontsize=10)
        fig.tight_layout();base=OUT/f'{n:02d}_{title}';paths=[]
        for ext in ['png']:
            path=base.with_suffix('.'+ext);fig.savefig(path,dpi=300,bbox_inches='tight');paths.append(str(path))
        plt.close(fig);manifest.append({'figure_number':n,'title':title,'scientific_purpose':purpose,'input_artifact':inputs,'plotting_script':'python -m experiments.training_convergence.convergence_134m_figures','output_paths':';'.join(paths),'interpretation':interpretation,'limitations':limits,'status':'COMPLETE'})
    def curve(ax,f,x,y,cohort=None,ci=False):
        if cohort is not None:f=f[f.cohort.eq(cohort)]
        for number in NUMBERS:
            g=f[f.trial_number.eq(number)].sort_values(x);xx=g[x]/1e6 if x in ['tokens','tokens_processed'] else g[x]
            if ci:
                lo='relative_delta_nll_ci_low' if y=='relative_delta_nll_pct' else 'kl_ci_low';hi='relative_delta_nll_ci_high' if y=='relative_delta_nll_pct' else 'kl_ci_high'
                ax.errorbar(xx,g[y],yerr=np.vstack([g[y]-g[lo],g[hi]-g[y]]),color=COLORS[number],fmt='o-',ms=3,lw=1,capsize=2,label=str(number))
            else:ax.plot(xx,g[y],color=COLORS[number],marker='o' if len(g)<10 else None,ms=3,lw=1,label=str(number))
        ax.set_xlabel('Processed activation tokens (millions)' if x in ['tokens','tokens_processed'] else 'Optimizer updates');ax.set_ylabel(LABELS.get(y,y.replace('_',' ')))
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,number in zip(axes.flat[:5],NUMBERS):
        g=training[training.trial_number.eq(number)];ax.plot(g.tokens_processed/1e6,g.normalized_reconstruction_mse,color=COLORS[number],lw=.8);ax.axvline(33.554432,c='black',ls='--',lw=.8);ax.set(title=f'Trial {number}',xlabel='Processed tokens (millions)',ylabel='Normalized batch training MSE',yscale='log')
    curve(axes.flat[5],training,'tokens_processed','normalized_reconstruction_mse');axes.flat[5].set_yscale('log');axes.flat[5].axvline(33.554432,c='black',ls='--',lw=.8);axes.flat[5].legend(fontsize=7)
    save(fig,1,'training_trajectories','Full screening plus continued measured training trace','plot_data/training_curve_summary.csv','Loss falls at different rates; boundary is source checkpoint','Actual measured rows, <=512 per continuation plus all original rows; no smoothing; batch loss differs from cohort estimates')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,y in zip(axes.flat,['normalized_reconstruction_mse','loss','gradient_norm','learning_rate','mean_l0','regularizer']):
        curve(ax,training,'optimizer_step',y)
        if y in ['normalized_reconstruction_mse','loss','gradient_norm']:ax.set_yscale('log')
    axes.flat[0].legend(fontsize=7);save(fig,11,'optimizer_diagnostics','Updates, objective, gradients, constant LR and actual training sparsity','plot_data/training_curve_summary.csv','All finalist regularizers zero; reconstruction and total objective coincide','Batch sizes differ; optimizer-step curves are not equal-token contrasts')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    curve(axes[0,0],prefix,'tokens_processed','development_nmse');axes[0,0].set_title('Fixed 4096-activation prefix: normalized NMSE')
    curve(axes[0,1],metrics,'tokens','nmse','development');axes[0,1].set_title('32-protein development: live hidden NMSE')
    curve(axes[0,2],metrics,'tokens','nmse','validation');axes[0,2].set_title('256-protein validation: live hidden NMSE')
    for ax,y in zip(axes[1],['mse','explained_variance','reconstruction_cosine']):
        curve(ax,metrics,'tokens',y,'validation');ax.set_title('256-protein validation')
    axes[0,0].legend(fontsize=7)
    save(fig,2,'numerical_development_validation','Separate normalized-prefix, live development and full validation metrics','plot_data/development_curve_summary.csv; plot_data/checkpoint_metrics.csv','Numerical fidelity improves across matched full validation endpoints','No 33.55M development cohort result or 50.33M full validation fabricated; prefix normalization differs')
    fig,axes=plt.subplots(2,5,figsize=(15,5.6))
    for row,cohort in enumerate(['development','validation']):
        for ax,y in zip(axes[row],['relative_delta_nll_pct','delta_nll','kl_base_to_patched','top1_agreement','topk_set_overlap']):
            curve(ax,metrics,'tokens',y,cohort,ci=y in ['relative_delta_nll_pct','kl_base_to_patched']);ax.set_title(('32-protein development' if row==0 else '256-protein validation'))
            if y=='relative_delta_nll_pct':ax.axhline(5,c='black',ls='--',lw=.8)
    axes[0,0].legend(fontsize=7)
    save(fig,3,'behavioral_convergence','Cohort-separated next-residue behavioral checkpoint measurements','plot_data/checkpoint_metrics.csv','All five improve on full validation; none reaches5%','Lines connect actual evaluations only; exploratory selected validation, not confirmation')
    fig,axes=plt.subplots(1,5,figsize=(15,3.4));e=effects.set_index('trial_number').loc[NUMBERS];labels=list(map(str,NUMBERS));x=np.arange(5)
    for ax,y,label in zip(axes,['nll_improvement_pp','kl_base_to_patched_change','nll_improvement_pp_per_million_tokens','nll_improvement_pp_per_1000_updates','nll_improvement_pp_per_minute_window'],['NLL improvement (percentage points)','KL change (nats / residue)','NLL improvement (pp / million tokens)','NLL improvement (pp / 1000 updates)','NLL improvement (pp / wall minute)']):
        ax.bar(labels,e[y],color=[COLORS[n] for n in NUMBERS]);ax.set(xlabel='Source trial',ylabel=label)
        if y=='nll_improvement_pp':ax.errorbar(x,e[y],yerr=np.vstack([e[y]+e.relative_nll_degradation_pct_change_ci_high,-e.relative_nll_degradation_pct_change_ci_low-e[y]]),fmt='none',ecolor='black',capsize=2)
        if y=='kl_base_to_patched_change':ax.errorbar(x,e[y],yerr=np.vstack([e[y]-e.kl_base_to_patched_change_ci_low,e.kl_base_to_patched_change_ci_high-e[y]]),fmt='none',ecolor='black',capsize=2)
    save(fig,4,'marginal_convergence_benefit','Paired improvement and resource-normalized benefit','plot_data/paired_checkpoint_changes.csv; plot_data/runtime.csv','NLL paired changes favor improvement for each finalist','2000 whole-cluster bootstrap draws; wall windows include I/O/evaluation; reused validation')
    fig,axes=plt.subplots(2,4,figsize=(14,6))
    for ax,y in zip(axes[0,:3],['utilization','inactive','rare']):curve(ax,dictionary,'tokens',y)
    axes[0,0].legend(fontsize=7);curve(axes[0,3],dictionary,'tokens','top1pct_mass_share')
    for ax,n in zip(axes[1,:3],[140,40,38]):
        g=transitions[(transitions.trial_number==n)&(transitions.from_tokens==50331648)];matrix=g.pivot(index='before',columns='after',values='dictionary_fraction').reindex(index=['inactive','rare_1_to_9','supported_ge10'],columns=['inactive','rare_1_to_9','supported_ge10']);ax.imshow(matrix,cmap='Blues',vmin=0,vmax=1)
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{matrix.iloc[i,j]:.1%}',ha='center',va='center',fontsize=7)
        ax.set_xticks(range(3),['Inactive','Rare','Supported'],rotation=25);ax.set_yticks(range(3),['Inactive','Rare','Supported']);ax.set(title=f'Trial{n}: 50.33M→67.11M',xlabel='After',ylabel='Before')
    for n in NUMBERS:
        g=distributions[(distributions.trial_number==n)&(distributions.tokens==67108864)];axes[1,3].plot(g['quantile'],g.prevalence,color=COLORS[n],label=str(n))
    axes[1,3].set(xlabel='All-feature quantile',ylabel='Residue prevalence (fraction)')
    save(fig,5,'dictionary_utilization_dynamics','Fixed-parameter whole-training-residue dictionary and index transitions','plot_data/dictionary_utilization_summary.csv; plot_data/feature_transition_summary.csv; plot_data/feature_distribution_quantiles.csv','140/40 lose support while38 gains; activity mass concentration measured','Within-trajectory indices correspond by training lineage, not proven unchanged semantics; transitions for all candidates in data')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for row,cohort in enumerate(['development','validation']):
        for ax,x,y in zip(axes[row],['nmse','nmse','explained_variance'],['relative_delta_nll_pct','kl_base_to_patched','relative_delta_nll_pct']):
            for n in NUMBERS:
                g=metrics[(metrics.trial_number==n)&(metrics.cohort==cohort)].sort_values('tokens');ax.plot(g[x],g[y],'o-',color=COLORS[n],label=str(n))
            ax.set(xlabel=LABELS.get(x,x.replace('_',' ')),ylabel=LABELS.get(y,y.replace('_',' ')),title='32-protein development' if cohort=='development' else '256-protein validation')
    axes[0,0].legend(fontsize=7);save(fig,6,'numerical_behavioral_fidelity','Cohort-separated within-candidate checkpoint trajectories','plot_data/checkpoint_metrics.csv','Full validation endpoints improve together; development38 NLL worsens while NMSE improves','Two points per cohort cannot establish objective equivalence or a plateau; dev32 uncertainty is large')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,y in zip(axes[0],['mean_l0','activation_density','conditional_nonzero_activation_magnitude']):curve(ax,metrics,'tokens',y,'validation')
    for n in NUMBERS:
        g=metrics[(metrics.trial_number==n)&(metrics.cohort=='validation')].sort_values('tokens');axes[1,0].plot(g.tokens/1e6,g.l0_median,color=COLORS[n],label=f'{n} median');axes[1,0].fill_between(g.tokens/1e6,g.l0_p05,g.l0_p95,color=COLORS[n],alpha=.1)
        q=distributions[(distributions.trial_number==n)&(distributions.tokens==67108864)];axes[1,1].plot(q['quantile'],q.conditional_magnitude_active,color=COLORS[n]);axes[1,2].plot(q['quantile'],q.prevalence,color=COLORS[n])
    axes[1,0].set(xlabel='Tokens (millions)',ylabel='L0 median and5–95% quantiles');axes[1,1].set(xlabel='Active-feature quantile',ylabel='Conditional activation magnitude');axes[1,2].set(xlabel='All-feature quantile',ylabel='Residue prevalence');axes[0,0].legend(fontsize=7)
    save(fig,7,'sparsity_activation_dynamics','Measure realized sparsity and support, not configured k','plot_data/checkpoint_metrics.csv; plot_data/feature_distribution_quantiles.csv','118 slightly violates L0 upper bound;150 remains dense','Per-feature magnitude conditional on activity; prevalence zeros retained')
    fig,axes=plt.subplots(2,4,figsize=(14,6))
    for n in NUMBERS:
        g=paired[paired.trial_number==n];axes[0,0].scatter(g.relative_nll_degradation_pct_before,g.relative_nll_degradation_pct_after,s=6,alpha=.3,color=COLORS[n],label=str(n));values=np.sort(g.relative_nll_degradation_pct_change);axes[0,1].plot(values,np.arange(1,len(values)+1)/len(values),color=COLORS[n]);values=np.sort(g.delta_nll_change);axes[0,2].plot(values,np.arange(1,len(values)+1)/len(values),color=COLORS[n]);values=np.sort(g.kl_base_to_patched_change);axes[0,3].plot(values,np.arange(1,len(values)+1)/len(values),color=COLORS[n]);axes[1,0].scatter(g.base_nll_before,g.relative_nll_degradation_pct_change,s=6,alpha=.3,color=COLORS[n])
        t=tails[tails.trial_number==n];axes[1,1].plot([0,1],t.set_index('stage').loc[['before','after'],'relative_nll_degradation_pct_q0.95'],'o-',color=COLORS[n]);axes[1,2].plot([0,1],t.set_index('stage').loc[['before','after'],'relative_nll_degradation_pct_q1'],'o-',color=COLORS[n])
    axes[0,0].plot([0,100],[0,100],c='black',ls='--',lw=.7);axes[0,0].set(xlabel='Before relative NLL (%)',ylabel='After relative NLL (%)');axes[0,0].legend(fontsize=7)
    for ax,label in zip(axes[0,1:],['Relative NLL change (pp)','Absolute NLL change (nats / residue)','KL change (nats / residue)']):ax.set(xlabel=label,ylabel='Sequence ECDF');ax.axvline(0,c='black',ls='--',lw=.7)
    axes[1,0].set(xlabel='Baseline NLL (nats / residue)',ylabel='Relative NLL change (pp)')
    for ax,label in [(axes[1,1],'95th percentile relative NLL (%)'),(axes[1,2],'Maximum relative NLL (%)')]:ax.set_xticks([0,1],['33.55M','67.11M']);ax.set_ylabel(label)
    g=family[family.trial_number.eq(140)].sort_values('n_sequences',ascending=False).head(8);axes[1,3].barh(g.family,g.n_sequences,color=COLORS[140]);axes[1,3].set(xlabel='Proteins / homology clusters',title='Family support n≥5; descriptive')
    save(fig,8,'paired_sequence_changes','Compare whole-sequence outcomes without dropping hard proteins','plot_data/paired_sequence_changes.csv; plot_data/sequence_tail_summary.csv; plot_data/family_changes.csv','Improvement fractions and tails differ across candidates','256 recorded clusters; reused validation; separate-run baseline drift retained')
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    for n in NUMBERS:
        g=metrics[(metrics.trial_number==n)&(metrics.cohort=='validation')].sort_values('tokens');axes[0].plot(g.final_training_corpus_dictionary_utilization,g.relative_delta_nll_pct,'o-',color=COLORS[n],label=str(n));axes[1].plot(g.final_training_corpus_dictionary_utilization,g.kl_base_to_patched,'o-',color=COLORS[n]);e=effects[effects.trial_number==n].iloc[0];axes[2].scatter(e.final_training_corpus_dictionary_utilization_change*100,e.nll_improvement_pp,s=25,c=COLORS[n]);axes[2].annotate(str(n),(e.final_training_corpus_dictionary_utilization_change*100,e.nll_improvement_pp),xytext=(3,3),textcoords='offset points')
    axes[0].set(xlabel='Final training utilization (fraction)',ylabel='Relative NLL degradation (%)');axes[0].legend(fontsize=7);axes[0].set_title('33.55M →67.11M trajectory')
    widths={140:32768,150:32768,40:16384,38:8192,118:4096}
    handles,_=axes[0].get_legend_handles_labels();axes[0].legend(handles,[f'{n}: width{widths[n]}' for n in NUMBERS],fontsize=6)
    for n in NUMBERS:
        last=metrics[(metrics.trial_number==n)&(metrics.cohort=='validation')].sort_values('tokens').iloc[-1]
        axes[1].annotate(f'{n}: L0={last.mean_l0:.2f}',(last.final_training_corpus_dictionary_utilization,last.kl_base_to_patched),xytext=(3,3),textcoords='offset points',fontsize=6)
    axes[1].set(xlabel='Final training utilization (fraction)',ylabel='KL(native||reconstruction) (nats)');axes[2].set(xlabel='Utilization change (percentage points)',ylabel='NLL improvement (percentage points)')
    save(fig,9,'fidelity_dictionary_tradeoff','Show fidelity versus dictionary quality across true milestones','plot_data/checkpoint_metrics.csv; plot_data/paired_checkpoint_changes.csv','Better fidelity need not improve final dictionary support','Width/L0/configuration are confounded; exploratory selected candidates')
    fig,ax=plt.subplots(figsize=(11,6));ax.axis('off');criteria=qualification.criterion.drop_duplicates();cells=[]
    for name in criteria:
        row=[]
        for n in NUMBERS:
            r=qualification[(qualification.trial_number==n)&(qualification.criterion==name)].iloc[0];row.append(r.status if pd.isna(r.observed) else f'{r.status}: {r.observed:.5g}')
        cells.append(row)
    target=[]
    for name in criteria:
        r=qualification[qualification.criterion.eq(name)].iloc[0];target.append(name if pd.isna(r.get('target')) else f'{name} ({r.target_direction} {r.target:g})')
    t=ax.table(cellText=cells,rowLabels=target,colLabels=[str(n) for n in NUMBERS],loc='center',cellLoc='center');t.auto_set_font_size(False);t.set_fontsize(7);t.scale(1,1.8)
    for cell in t.get_celld().values():
        text=cell.get_text().get_text()
        if text.startswith('PASS'):cell.set_facecolor('#DDEEE5')
        elif text.startswith('FAIL'):cell.set_facecolor('#F5DECE')
        elif text=='NOT RUN':cell.set_facecolor('#EEEEEE')
    ax.set_title('67.11M checkpoint production requirements: no qualifying candidate',pad=20)
    save(fig,10,'production_qualification','Every frozen target with actual observed value and status','plot_data/production_qualification.csv','MeanNLL/KL/top1 fail; seeds/confirmation not run','150dense and118near-boundary fail strict L0; technical qualification is separate')
    pd.DataFrame(manifest).to_csv(OUT/'figure_manifest.csv',index=False);(DATA/'README.md').write_text('Reproduce: python -m experiments.training_convergence.convergence_134m_figures\nActual measurements only. Training retains <=512 deterministic measured continuation samples per candidate and every original screening log row. No smoothing. Missing cohort/milestone measurements remain absent. Lines are visual guides, not new measurements.\n')
    print('Generated11 figure sets including10 requested sets and optimizer-diagnostic supplement.')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--from-summary');args=parser.parse_args();main(args.from_summary)
