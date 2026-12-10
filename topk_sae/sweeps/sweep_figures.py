"""Artifact-driven screening plots; unavailable analyses remain explicitly absent."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def generate_figures(directory):
    directory=Path(directory);out=directory/'figures';out.mkdir(exist_ok=True)
    data=out/'plotting_data';data.mkdir(exist_ok=True)
    frame=pd.read_csv(directory/'trials.csv');frame.to_csv(data/'trials.csv',index=False)
    manifest=[]
    if frame.empty:return
    complete=frame.loc[frame.state.eq('COMPLETE')].copy()
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','font.size':9,'svg.fonttype':'none'})
    colors={'topk':'#0072B2','batchtopk':'#D55E00','jumprelu':'#009E73'}
    def save(fig,name,purpose,limitation='Exploratory screening; unequal hyperparameter sampling; no final confirmation.'):
        paths=[]
        for extension in ['pdf','svg','png']:
            path=out/f'{name}.{extension}';fig.savefig(path,dpi=300,bbox_inches='tight');paths.append(str(path))
        plt.close(fig);manifest.append({'figure_title':name,'scientific_purpose':purpose,'input_artifact':str(data/'trials.csv'),
            'plotting_script':__file__,'output_paths':'|'.join(paths),'interpretation':purpose,'limitations':limitation})
    fig,axes=plt.subplots(1,2,figsize=(9,3))
    for state in ['COMPLETE','FAIL','PRUNED']:
        axes[0].step(frame.trial_number,(frame.state==state).cumsum(),where='post',label=state)
    front_sizes=[]
    for number in frame.trial_number:
        points=complete.loc[complete.trial_number<=number,['relative_delta_nll_pct','mean_l0']].to_numpy()
        front_sizes.append(sum(not np.any(np.all(points<=point,axis=1)&np.any(points<point,axis=1)) for point in points))
    axes[0].step(frame.trial_number,front_sizes,where='post',ls=':',c='black',label='Pareto size')
    axes[0].set(xlabel='Trial number',ylabel='Cumulative terminal attempts');axes[0].legend()
    if len(complete):
        axes[1].plot(complete.trial_number,complete.relative_delta_nll_pct.cummin(),label='All complete')
        q=complete.loc[complete.qualified.eq(True)]
        axes[1].plot(q.trial_number,q.relative_delta_nll_pct.cummin(),label='Qualified');axes[1].legend()
    axes[1].set(xlabel='Trial number',ylabel='Best relative ΔNLL (%)');save(fig,'01_progress','Persistent trial outcomes and best observed fidelity.')
    if not len(complete):
        pd.DataFrame(manifest).to_csv(directory/'figure_manifest.csv',index=False);pd.DataFrame(manifest).to_csv(out/'figure_manifest.csv',index=False);return
    def scatter(ax,x,y):
        for architecture,group in complete.groupby('architecture'):
            ax.scatter(group[x],group[y],c=colors[architecture],label=architecture,s=15+group.d_sae/300,alpha=.75)
        ax.set(xlabel=x.replace('_',' '),ylabel=y.replace('_',' '));ax.legend(fontsize=7)
    fig,ax=plt.subplots(figsize=(6,4));scatter(ax,'mean_l0','relative_delta_nll_pct')
    front=pd.read_csv(directory/('sparsity_fidelity_front.csv' if (directory/'sparsity_fidelity_front.csv').exists() else 'pareto_front.csv')).sort_values('mean_l0')
    ax.plot(front.mean_l0,front.relative_delta_nll_pct,c='black',lw=.8,label='Non-dominated')
    if (directory/'sparsity_fidelity_front.csv').exists():
        primary=pd.read_csv(directory/'pareto_front.csv').sort_values('relative_delta_nll_pct')
        primaryfig,primaryax=plt.subplots(figsize=(6,4));scatter(primaryax,'relative_delta_nll_pct','kl_base_to_patched')
        primaryax.plot(primary.relative_delta_nll_pct,primary.kl_base_to_patched,c='black',lw=.8)
        primaryax.set(xlabel='Mean sequence relative ΔNLL (%)',ylabel='KL(native || reconstruction) (nats/residue target)')
        primaryax.axvline(5,c='#666666',ls='--');primaryax.axhline(.05,c='#666666',ls=':')
        save(primaryfig,'10_nll_kl_frontier','Primary constrained NLL–KL frontier; sparsity feasible16–32. Screening only.')
    unqualified=complete.loc[~complete.qualified.eq(True)]
    ax.scatter(unqualified.mean_l0,unqualified.relative_delta_nll_pct,marker='x',c='black',label='Unqualified')
    reference=directory/'historical_reference.json'
    if reference.exists():
        r=json.loads(reference.read_text());ax.scatter(r['mean_l0'],r['relative_delta_nll_pct'],marker='*',s=120,c='#CC79A7',label='Historical (different training data)')
    ax.axhline(5,c='#666666',ls='--',label='Original 5% target');ax.legend(fontsize=7)
    save(fig,'02_pareto','Measured sparsity versus paired behavioral degradation.')
    for name,pairs,purpose in [
        ('03_hyperparameters',[('d_sae','relative_delta_nll_pct'),('k','mean_l0'),('lr','relative_delta_nll_pct'),('batch_size','nmse')],'Observed hyperparameter relationships.'),
        ('04_numerical_behavior',[('nmse','relative_delta_nll_pct'),('explained_variance','relative_delta_nll_pct'),('reconstruction_cosine','kl_base_to_patched'),('top1_agreement','relative_delta_nll_pct')],'Numerical and behavioral fidelity are distinct.'),
        ('05_architectures',[('architecture','relative_delta_nll_pct'),('architecture','mean_l0'),('architecture','training_dictionary_utilization'),('architecture','training_dead_feature_fraction')],'Descriptive architecture outcomes, not controlled comparisons.'),
        ('08_efficiency',[('total_trial_wall_seconds','relative_delta_nll_pct'),('d_sae','peak_gpu_memory_bytes'),('d_sae','checkpoint_bytes'),('batch_size','training_tokens_per_second')],'Measured runtime, memory, checkpoint size and training efficiency.')]:
        pairs=[p for p in pairs if all(c in complete for c in p)]
        if not pairs:continue
        fig,axes=plt.subplots(1,len(pairs),figsize=(4*len(pairs),3),squeeze=False)
        for ax,(x,y) in zip(axes.flat,pairs):scatter(ax,x,y)
        save(fig,name,purpose)
    # Importance requires sufficient completed trials and variation, never invented for smoke data.
    if len(complete)>=20:
        try:
            import optuna
            from topk_sae.sweeps.study_state import create_study
            import yaml
            config=yaml.safe_load((directory/'sweep_config.yaml').read_text());study=create_study(directory,config['study_name'],42)
            fig,axes=plt.subplots(1,2,figsize=(10,4))
            for index,ax in enumerate(axes):
                values=optuna.importance.get_param_importances(study,target=lambda t:t.values[index],evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42))
                ax.barh(list(values),list(values.values()));ax.set_xlabel(f'Exploratory objective {index+1} importance')
            save(fig,'06_importance','Exploratory conditional-space importance; sampling limited.')
        except (ValueError,RuntimeError) as error:(out/'importance_not_available.txt').write_text(str(error))
    fig,axes=plt.subplots(1,3,figsize=(11,3));plotted=False
    for number in front.trial_number.head(6):
        path=directory/'trials'/f'trial_{number:04d}'/'training_history.csv'
        if path.exists():
            history=pd.read_csv(path)
            for ax,key in zip(axes,['loss','mean_l0','dictionary_utilization']):
                if key in history:ax.plot(history.tokens_processed,history[key],label=str(number));plotted=True
    for ax,key in zip(axes,['loss','mean_l0','dictionary_utilization']):ax.set(xlabel='Training activation tokens',ylabel=key.replace('_',' '))
    if plotted:save(fig,'07_training','Recorded training dynamics; behavioral validation measured at final budget only.')
    else:plt.close(fig)
    q=front.loc[front.qualified.eq(True)]
    if len(q):
        fig,ax=plt.subplots(figsize=(7,max(2,len(q)*.35)));ax.axis('off')
        columns=['trial_number','architecture','d_sae','mean_l0','relative_delta_nll_pct','nmse']
        ax.table(cellText=q[columns].round(4).values,colLabels=columns,loc='center');save(fig,'09_candidates','Qualified non-dominated screening candidates; no independent confirmation.')
    pd.DataFrame(manifest).to_csv(directory/'figure_manifest.csv',index=False);pd.DataFrame(manifest).to_csv(out/'figure_manifest.csv',index=False)
