"""Publication plots exclusively from completed Sprint4 artifacts."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path('figures/20261210/sprint4');DATA=OUT/'plot_data';SOURCE=Path('results/20261210/sprint4')
COLORS={'topk':'#0072B2','batchtopk':'#D55E00','jumprelu':'#009E73'}

def main():
    OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(exist_ok=True);manifest=[]
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','font.size':9,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    def read(path,name):
        f=pd.read_csv(path);f.to_csv(DATA/f'{name}.csv',index=False);return f
    def save(fig,name,title,purpose,inputs,limitation):
        outputs=[]
        for extension in ['png']:
            p=OUT/f'{name}.{extension}';fig.savefig(p,dpi=300,bbox_inches='tight');outputs.append(str(p))
        plt.close(fig);manifest.append({'figure_title':title,'scientific_purpose':purpose,'input_artifact':inputs,'plotting_script':__file__,'reproducible_command':'python -m experiments.architecture_screening.screening_figures','output_paths':'|'.join(outputs),'interpretation':purpose,'limitations':limitation})
    pilot=read(SOURCE/'pilot_analysis/pilot_trial_audit.csv','pilot_trials');front=read(SOURCE/'pilot_analysis/pilot_pareto_front_verified.csv','pilot_front')
    fig,ax=plt.subplots(figsize=(7,4))
    for arch,g in pilot.groupby('architecture'):ax.scatter(g.mean_l0,g.relative_delta_nll_pct,c=COLORS[arch],s=18+g.d_sae/500,label=arch,alpha=.65)
    reference=json.loads(Path('topk_sae/sweeps/optuna_20261209/historical_reference.json').read_text())
    ax.scatter(reference['mean_l0'],reference['relative_delta_nll_pct'],marker='*',s=130,c='#CC79A7',label='Historical SAE (different training)')
    for number in [67,47]:
        row=pilot.loc[pilot.trial_number.eq(number)].iloc[0];ax.annotate(f'Trial {number}',(row.mean_l0,row.relative_delta_nll_pct),xytext=(10,12),textcoords='offset points',arrowprops={'arrowstyle':'-','lw':.7})
    f=front.sort_values('mean_l0');ax.plot(f.mean_l0,f.relative_delta_nll_pct,c='black',lw=1,label='Eight non-dominated trials');ax.axhline(5,c='#666666',ls='--',label='Original <5% target')
    ax.set(xlabel='Measured positive coefficients per residue (mean L0)',ylabel='Mean sequence relative ΔNLL (%)');ax.legend(fontsize=8)
    save(fig,'01_pilot_front','Completed pilot sweep','Full100-trial sparsity/fidelity tradeoff.','pilot_trials.csv;pilot_front.csv','Adaptive unequal sampling, one init seed, small pilot corpus; no architecture superiority inferred.')
    importance=read(SOURCE/'pilot_analysis/pilot_hyperparameter_importance.csv','pilot_importance')
    fig,axes=plt.subplots(2,3,figsize=(13,7));axes=axes.flat
    pairs=[('d_sae','Dictionary width'),('mean_l0','Measured mean L0'),('lr','AdamW learning rate'),('batch_size','Activation tokens per batch'),('weight_decay','Weight decay (0 or positive)')]
    for ax,(key,label) in zip(axes,pairs):
        for arch,g in pilot.groupby('architecture'):ax.scatter(g[key],g.relative_delta_nll_pct,s=18,c=COLORS[arch],alpha=.6,label=arch)
        ax.set(xlabel=label,ylabel='Relative ΔNLL (%)')
        if key in ['lr','d_sae']:ax.set_xscale('log')
        if key=='weight_decay':ax.set_xscale('symlog',linthresh=1e-6)
    x=importance.loc[importance.stratum.eq('all')&importance.metric.eq('relative_delta_nll_pct')].sort_values('importance').tail(6)
    ax=fig.axes[-1];ax.barh(x.parameter,x.importance,color='#0072B2');ax.set_xlabel('Exploratory fANOVA importance')
    fig.tight_layout()
    save(fig,'02_hyperparameter_associations','Pilot hyperparameter associations','Full100-trial width, L0, lr, batch, decay and importance associations.','pilot_trials.csv;pilot_importance.csv','Conditional intersection space; adaptive sampling and batch-dependent optimizer-step count are confounded; associations are not causal effects.')
    replicas=read(SOURCE/'replications/replication_metrics.csv','replications')
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,(key,label) in zip(axes.flat,[('relative_delta_nll_pct','Relative ΔNLL (%)'),('kl_base_to_patched','KL (nats/target)'),('mean_l0','Measured mean L0'),('nmse','Raw reconstruction NMSE'),('training_dictionary_utilization','Training dictionary utilization'),('training_dead_feature_fraction','Never-fired training feature fraction')]):
        for i,(trial,g) in enumerate(replicas.groupby('source_trial',sort=True)):
            ax.scatter(np.full(len(g),i)+np.linspace(-.12,.12,len(g)),g[key],c=COLORS[pilot.loc[pilot.trial_number.eq(trial),'architecture'].iloc[0]],s=30)
            ax.errorbar(i,g[key].mean(),yerr=g[key].std(),fmt='s',c='black',capsize=4)
        ax.set_xticks(range(replicas.source_trial.nunique()),[str(n) for n in sorted(replicas.source_trial.unique())]);ax.set(xlabel='Source pilot trial',ylabel=label)
    fig.axes[0].axhline(5,c='#666666',ls='--');fig.tight_layout()
    save(fig,'03_seed_replication','Pilot seed replications','Behavioral, sparsity, numerical and dictionary metrics across completed init seeds.','replications.csv','Black bars are between-init-seed SD, not confidence intervals; Trial67 has3 seeds, others2 including historical reference; data RNG42 fixed.')
    filtering=read(SOURCE/'data/pilot_dataset_filtering_audit.csv','pilot_filtering');t=filtering.loc[filtering.source_split.eq('train')]
    manifest_data=json.loads((SOURCE/'data/data_manifest.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(15,4));ax=axes[0];labels=['All source','Background','Old whitelist','Old cluster sample','New annotated corpus'];values=t.remaining_sequences.tolist()+[manifest_data['partitions']['train']['n_sequences']]
    ax.bar(range(len(values)),values,color=['#999999','#999999','#D55E00','#D55E00','#0072B2']);ax.set_xticks(range(len(values)),labels,rotation=15,ha='right');ax.set_ylabel('Training proteins retained')
    for i,v in enumerate(values):ax.text(i,v+300,f'{v:,}',ha='center',fontsize=8)
    inventory=read(SOURCE/'data/existing_dataset_inventory.csv','existing_dataset_inventory')
    axes[1].bar(inventory.partition,inventory.background_sequences,label='Background',color='#0072B2');axes[1].bar(inventory.partition,inventory.s1a_sequences,bottom=inventory.background_sequences,label='Historical S1A',color='#D55E00');axes[1].set_ylabel('Original split proteins');axes[1].legend(fontsize=7)
    parts=manifest_data['partitions'];axes[2].bar(list(parts),[v['n_sequences'] for v in parts.values()],color='#009E73');axes[2].tick_params(axis='x',rotation=20);axes[2].set_ylabel('Expanded logical partition proteins');fig.tight_layout()
    save(fig,'04_filtering_audit','Why the pilot corpus was small','Whitelist removed24,424/24,732 background proteins; cluster sampling removed124 more.','pilot_filtering.csv;data_manifest.json','New policy is a separate branch, not another historical sequential filter; class0 alone is insufficient eligibility.')
    train=read(SOURCE/'data/train_cohort.csv','expanded_train_metadata');families=read(SOURCE/'data/train_family_diversity.csv','family_diversity');clusters=read(SOURCE/'data/train_cluster_distribution.csv','cluster_distribution')
    fig,axes=plt.subplots(2,3,figsize=(13,7));axes=axes.flat;axes[0].hist(train.residue_count,bins=20,color='#0072B2');axes[0].set(xlabel='Protein length (residues)',ylabel='Training proteins')
    axes[1].hist(clusters.n,bins=np.arange(1,41),color='#009E73');axes[1].set(xlabel='Proteins per recorded training cluster',ylabel='Clusters')
    axes[2].bar(['Pilot','Expanded','Preferred minimum'],[float(t.retained_activation_tokens.iloc[-1])/1e6,manifest_data['partitions']['train']['activation_tokens']/1e6,5],color=['#D55E00','#0072B2','#CCCCCC']);axes[2].set_ylabel('Unique indexed training tokens (million)')
    ranked=families.sort_values('n',ascending=False).head(12);axes[3].barh(ranked.family.iloc[::-1],ranked.n.iloc[::-1],color='#0072B2');axes[3].set_xlabel('Training proteins per InterPro family')
    reuse=manifest_data['cache_reuse'];axes[4].bar(['Reused','New extraction'],[reuse['activation_tokens']/1e6,reuse['newly_extracted_activation_tokens']/1e6],color=['#009E73','#D55E00']);axes[4].set_ylabel('Activation tokens (million; excludes final use)')
    taxa=train.taxon_id.value_counts();axes[5].hist(taxa.values,bins=20,color='#0072B2');axes[5].set(xlabel='Training proteins per recorded taxon',ylabel='Taxa');fig.tight_layout()
    save(fig,'05_corpus_coverage','Expanded corpus coverage and limits','Training corpus expands31.8-fold in token rows while remaining below preferred size.','expanded_train_metadata.csv;cluster_distribution.csv','178 assigned InterPro families/eight functional groups; current annotation-name catalog maps historical memberships. Recorded70% clustering does not imply remote-homology independence.')
    curve_files=list((SOURCE/'budget_diagnostics').glob('*/behavior_*.json'))
    if curve_files:
        curves=pd.DataFrame([json.loads(p.read_text()) for p in curve_files]);curves.to_csv(DATA/'budget_curves.csv',index=False)
        fig,axes=plt.subplots(2,3,figsize=(13,7))
        for ax,(key,ylabel) in zip(axes.flat,[('relative_delta_nll_pct','Mean sequence relative ΔNLL (%)'),('kl_base_to_patched','KL (nats/target)'),('nmse','Raw NMSE'),('mean_l0','Measured mean L0'),('explained_variance','Explained variance'),('validation_dictionary_utilization','Validation observed-feature fraction')]):
            for case,g in curves.groupby('case'):
                g=g.sort_values('tokens_processed')
                cfg=next(v['config'] for v in json.loads((SOURCE/'budget_diagnostics/prespecified_configurations.json').read_text())['candidate_configs'] if v['name']==case)
                ax.plot(g.tokens_processed/1e6,g[key],'o-',label=f"{cfg['architecture']} (k={cfg['k']})",color=COLORS[cfg['architecture']])
            ax.set(xlabel='Processed activation tokens (million)',ylabel=ylabel);ax.legend(fontsize=7)
        axes[0,0].axhline(5,c='#666666',ls='--');axes[0,1].axhline(.05,c='#666666',ls='--')
        unique=manifest_data['partitions']['train']['activation_tokens']/1e6
        secondary=axes[0,0].secondary_xaxis('top',functions=(lambda x:x/unique,lambda x:x*unique));secondary.set_xlabel('Effective eligible-corpus passes')
        fig.tight_layout()
        save(fig,'06_behavioral_learning_curves','Expanded-data training-budget diagnostics','Prespecified numerical AND behavioral checkpoints, sparsity and dictionary support.','budget_curves.csv','32 development sequences/clusters; not sweep/final validation; configs differ in sparsity/capacity; validation inactivity is not global death; no convergence claim.')
    cache=json.loads((SOURCE/'budget_diagnostics/expanded_cache_live_validation.json').read_text());checks=pd.DataFrame(cache['cache_comparisons']);checks.to_csv(DATA/'cache_live_comparisons.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(9,3));axes[0].hist(checks.relative_l2_error,bins=12,color='#0072B2');axes[0].axvline(.01,c='#666666',ls='--');axes[0].set(xlabel='Cache/live relative L2 error',ylabel='Benign references')
    axes[1].scatter(checks.mean_cosine,checks.max_abs_difference,c='#009E73');axes[1].set(xlabel='Cache/live cosine similarity',ylabel='Maximum absolute hidden difference')
    save(fig,'07_cache_validation','Cache/live activation validation','All36 representative eligible cache mappings meet fp16/bf16 tolerances; same-run identity exact.','cache_live_comparisons.csv','Representative sample, not bitwise cross-process equality; historical caches do not embed exact backbone revision, so compatibility relies on metadata/mapping/live comparisons.')
    resource=SOURCE/'architecture_resources/resource_measurements.csv'
    if resource.exists():
        r=read(resource,'architecture_resources');fig,axes=plt.subplots(1,2,figsize=(10,3))
        for arch,g in r.groupby('architecture'):
            axes[0].scatter(g.batch_size,g.peak_gpu_memory_bytes/1024**3,c=COLORS[arch],label=arch)
            axes[1].scatter(g.batch_size,g.training_tokens_per_second,c=COLORS[arch],label=arch)
        axes[0].set(xlabel='Activation tokens per batch',ylabel='Peak allocated GPU memory (GiB)');axes[1].set(xlabel='Activation tokens per batch',ylabel='Measured training tokens/s')
        for ax in axes:ax.legend(fontsize=7)
        save(fig,'supplement_resources','Largest-width resource smokes','Measured expanded indexed-data feasibility at width32768.','architecture_resources.csv','Short smokes include checkpoint/evaluation overhead; unequal token budgets not an architecture ranking; projected200-trial costs separately labeled.')
    fig,axes=plt.subplots(1,4,figsize=(16,3.5))
    for ax,(x,y) in zip(axes,[('nmse','relative_delta_nll_pct'),('explained_variance','relative_delta_nll_pct'),('reconstruction_cosine','kl_base_to_patched'),('top1_agreement','kl_base_to_patched')]):
        for arch,g in pilot.groupby('architecture'):ax.scatter(g[x],g[y],c=COLORS[arch],s=15,alpha=.7,label=arch)
        ax.set(xlabel=x.replace('_',' '),ylabel='Relative ΔNLL (%)' if y=='relative_delta_nll_pct' else 'KL (nats/target)')
    axes[0].legend(fontsize=7);fig.tight_layout()
    save(fig,'08_numerical_behavior','Numerical versus behavioral fidelity','Activation reconstruction does not guarantee behavioral preservation across100 pilot trials.','pilot_trials.csv','Same pilot cohort, descriptive associations; best-candidate bootstrap uncertainty saved separately, no iid-token inference.')
    coverage_path=SOURCE/'final_dictionary_check/full_budget_pilot67.json'
    if coverage_path.exists():
        fixed=json.loads(coverage_path.read_text());optimized=json.loads((SOURCE/'budget_diagnostics/pilot67/training_metrics.json').read_text());validation=json.loads((SOURCE/'full_validation_pilot67/metrics.json').read_text())
        definitions=pd.DataFrame({'scope':['Ever during optimizer steps','Final parameters: all training residues','Final parameters:256 validation proteins'],'observed_feature_fraction':[optimized['training_dictionary_utilization'],fixed['final_training_corpus_dictionary_utilization'],validation['validation_dictionary_utilization']]});definitions.to_csv(DATA/'dictionary_coverage_definitions.csv',index=False)
        fig,ax=plt.subplots(figsize=(8,4));ax.barh(definitions.scope,definitions.observed_feature_fraction,color=['#999999','#0072B2','#009E73']);ax.axvline(.95,c='#666666',ls='--',label='Target for final training pass');ax.set(xlabel='Dictionary feature fraction observed active',xlim=(0,1.02));ax.legend(fontsize=8);fig.tight_layout()
        save(fig,'supplement_dictionary_coverage','Final-snapshot dictionary coverage','Cumulative training activity conceals13.24% final training-corpus inactive features.','dictionary_coverage_definitions.csv','One prespecified expanded-data full-budget TopK checkpoint. Validation inactivity is not global death; final snapshot is distinct from transient optimizer history.')
    pd.DataFrame(manifest).to_csv(OUT/'figure_manifest.csv',index=False)
    print('Generated',len(manifest),'figure sets')
if __name__=='__main__':main()
