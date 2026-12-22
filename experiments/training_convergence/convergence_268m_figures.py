"""Measured134M figures, reusable compact inputs, no extrapolated behavioral data."""
from pathlib import Path
import json,shutil,argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.training_convergence.convergence_134m_figures import COLORS,LABELS,NUMBERS
ROOT=Path('results/20261211/sprint5c');OUT=Path('figures/20261211/sprint5c');DATA=OUT/'plot_data'
FILES={'checkpoint_metrics':'histories/checkpoint_metrics.csv','training_curve_summary':'histories/training_curve_summary.csv','development_curve_summary':'histories/development_curve_summary.csv','paired_checkpoint_changes':'paired/paired_checkpoint_changes.csv','paired_sequence_changes':'paired/paired_sequence_changes.csv','development_checkpoint_changes':'paired/development_checkpoint_changes.csv','marginal_convergence_summary':'convergence/marginal_convergence_summary.csv','dictionary_utilization_summary':'dictionary_dynamics/dictionary_utilization_summary.csv','feature_transition_summary':'dictionary_dynamics/feature_transition_summary.csv','feature_lineage_summary':'dictionary_dynamics/feature_lineage_summary.csv','activation_concentration_summary':'dictionary_dynamics/dictionary_utilization_summary.csv','feature_distribution_quantiles':'dictionary_dynamics/distribution_quantiles.csv','recovered_features':'dictionary_dynamics/recovered_features.csv','feature_geometry_summary':'feature_geometry/feature_geometry_summary.csv','geometry_quantiles':'feature_geometry/geometry_quantiles.csv','sequence_tail_summary':'sequence_heterogeneity/sequence_tail_summary.csv','sequence_longitudinal_summary':'sequence_heterogeneity/sequence_longitudinal_summary.csv','numerical_repeatability_summary':'numerical_repeatability/numerical_repeatability_summary.csv','per_sequence_drift':'numerical_repeatability/per_sequence_drift.csv','production_qualification':'production_qualification/production_qualification.csv','continuation_gate_results':'continuation_decision/continuation_gate_results.csv','runtime':'audit/runtime.csv','next_stage_runtime_projection':'protocols/next_stage_runtime_projection.csv','family_changes':'sequence_heterogeneity/family_changes.csv'}


def main(summary=None):
    DATA.mkdir(parents=True,exist_ok=True);frames={};manifest=[]
    for name,path in FILES.items():
        origin=Path(summary)/(name+'.csv') if summary else ROOT/path;shutil.copyfile(origin,DATA/(name+'.csv'));frames[name]=pd.read_csv(DATA/(name+'.csv'))
    t=frames['training_curve_summary'];m=frames['checkpoint_metrics'];effects=frames['paired_checkpoint_changes'];ds=frames['dictionary_utilization_summary'];tr=frames['feature_transition_summary'];lineage=frames['feature_lineage_summary'];q=frames['feature_distribution_quantiles'];p=frames['paired_sequence_changes'];tails=frames['sequence_tail_summary'];qual=frames['production_qualification'];gate=frames['continuation_gate_results'];geo=frames['geometry_quantiles'];drift=frames['per_sequence_drift'];ns=frames['numerical_repeatability_summary'];rt=frames['runtime'];proj=frames['next_stage_runtime_projection'];width={140:32768,150:32768,40:16384,38:8192,118:4096}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none','pdf.fonttype':42})
    def save(fig,n,title,purpose,inputs,interpretation,limits):
        for ax,letter in zip(fig.axes,'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):ax.text(-.13,1.06,letter,transform=ax.transAxes,fontweight='bold',fontsize=10)
        fig.tight_layout();paths=[]
        for ext in ['png']:
            path=(OUT/f'{n:02d}_{title}').with_suffix('.'+ext);fig.savefig(path,dpi=300,bbox_inches='tight');paths.append(str(path))
        plt.close(fig);manifest.append({'figure_number':n,'title':title,'scientific_purpose':purpose,'input_artifact':inputs,'plotting_script':'python -m experiments.training_convergence.convergence_268m_figures','output_paths':';'.join(paths),'interpretation':interpretation,'limitations':limits,'status':'COMPLETE'})
    def curve(ax,f,x,y,cohort=None,ci=False):
        if cohort:f=f[f.cohort.eq(cohort)]
        for n in NUMBERS:
            g=f[f.trial_number.eq(n)].sort_values(x);xx=g[x]/1e6 if x in ['tokens','tokens_processed'] else g[x]
            if ci:
                low,high=('relative_delta_nll_ci_low','relative_delta_nll_ci_high') if y=='relative_delta_nll_pct' else ('kl_ci_low','kl_ci_high')
                ax.errorbar(xx,g[y],yerr=np.vstack([g[y]-g[low],g[high]-g[y]]),fmt='o-',color=COLORS[n],ms=3,capsize=2,lw=1,label=f'{n}'+(' (dense)' if n==150 else ''))
            else:ax.plot(xx,g[y],color=COLORS[n],marker='o' if len(g)<10 else None,ms=3,lw=.8,label=str(n))
        ax.set_xlabel('Processed activation tokens (millions)' if x in ['tokens','tokens_processed'] else 'Optimizer updates');ax.set_ylabel(LABELS.get(y,y.replace('_',' ')))
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,n in zip(axes.flat[:5],NUMBERS):
        g=t[t.trial_number.eq(n)];ax.plot(g.tokens_processed/1e6,g.normalized_reconstruction_mse,color=COLORS[n],lw=.8);ax.set(title=f'Trial{n}, width{width[n]}',xlabel='Tokens (millions)',ylabel='Normalized training MSE',yscale='log')
        for b in [33.554432,67.108864]:ax.axvline(b,c='black',ls='--',lw=.6)
    curve(axes.flat[5],t,'tokens_processed','loss');axes.flat[5].set_yscale('log');axes.flat[5].legend(fontsize=7)
    save(fig,1,'complete_training_trajectories','Original and two continued measured loss traces','plot_data/training_curve_summary.csv','Numerical training rates differ; total objective equals MSE for all finalists','Actual deterministic measured-row subset, no smoothing; full local histories retained; batchloss not cohortmetric')
    fig,axes=plt.subplots(2,3,figsize=(12,6));curve(axes[0,0],frames['development_curve_summary'],'tokens_processed','development_nmse');axes[0,0].set_title('Original4096-activation normalized prefix')
    curve(axes[0,1],m,'tokens','nmse','development');axes[0,1].set_title('32-protein live development');curve(axes[0,2],m,'tokens','nmse','validation');axes[0,2].set_title('256-protein live validation')
    for ax,y in zip(axes[1],['explained_variance','reconstruction_cosine','mse']):curve(ax,m,'tokens',y,'validation');ax.set_title('256-protein validation')
    axes[0,0].legend(fontsize=7);save(fig,2,'numerical_development_validation','Separate incompatible metric/cohort scopes','plot_data/development_curve_summary.csv; plot_data/checkpoint_metrics.csv','Leading numerical validation metrics improve;38latestregresses','Missing full validation at50/100M remains missing; prefixnormalizedspace differs from rawhidden')
    fig,axes=plt.subplots(2,5,figsize=(15,5.8))
    for row,cohort in enumerate(['development','validation']):
        for ax,y in zip(axes[row],['relative_delta_nll_pct','delta_nll','kl_base_to_patched','top1_agreement','topk_set_overlap']):
            curve(ax,m,'tokens',y,cohort,ci=y in ['relative_delta_nll_pct','kl_base_to_patched']);ax.set_title('32-protein development' if row==0 else '256-protein validation')
            if y=='relative_delta_nll_pct':ax.axhline(5,c='black',ls='--',lw=.7)
            if y=='kl_base_to_patched':ax.axhline(.05,c='black',ls='--',lw=.7)
    axes[0,0].legend(fontsize=6);save(fig,3,'behavioral_convergence','Actual next-residue behavioral checkpoints and frozen thresholds','plot_data/checkpoint_metrics.csv','150mean below5 but dense;140continues improving;38/118 latestbenefits weak','Lines connect actual points only; exploratory reusedvalidation CIs; no future predictions')
    fig,axes=plt.subplots(2,3,figsize=(12,6));labels=list(map(str,NUMBERS))
    for col,contrast in enumerate(['33to67','67to134','33to134']):
        e=effects[effects.contrast.eq(contrast)].set_index('trial_number').loc[NUMBERS]
        for row,metric,title in [(0,'relative_nll_degradation_pct','NLL improvement (percentage points)'),(1,'kl_base_to_patched','KL reduction (nats / residue)')]:
            value=-e[metric+'_change'];lo=-e[metric+'_change_ci_high'];hi=-e[metric+'_change_ci_low'];axes[row,col].bar(labels,value,color=[COLORS[n] for n in NUMBERS]);axes[row,col].errorbar(np.arange(5),value,yerr=np.vstack([value-lo,hi-value]),fmt='none',ecolor='black',capsize=2);axes[row,col].axhline(0,c='black',lw=.6);axes[row,col].set(title=contrast+(' PRIMARY' if contrast=='67to134' else ''),xlabel='Trial',ylabel=title)
    save(fig,4,'paired_checkpoint_benefit','Paired whole-cluster primary and cumulative contrasts','plot_data/paired_checkpoint_changes.csv','140/40 latestimprovements have intervals favoring benefit','2000drawseed42primary; overlapping contrasts not independent replications')
    fig,axes=plt.subplots(1,4,figsize=(14,3.5))
    for ax,key,label in zip(axes,['nll_improvement_pp_per_million_tokens','kl_reduction_per_million_tokens','nll_improvement_pp_per_1000_updates','nll_improvement_pp_per_minute'],['NLL improvement (pp / milliontokens)','KL reduction (nats / milliontokens)','NLL improvement (pp /1000updates)','NLL improvement (pp / wallminute)']):
        for offset,contrast,alpha in [(-.18,'33to67',.4),(.18,'67to134',1.)]:
            e=effects[effects.contrast.eq(contrast)].set_index('trial_number').loc[NUMBERS];ax.bar(np.arange(5)+offset,e[key],.35,color=[COLORS[n] for n in NUMBERS],alpha=alpha,label=contrast)
        ax.set_xticks(np.arange(5),labels);ax.set(xlabel='Trial',ylabel=label);ax.axhline(0,c='black',lw=.6)
    axes[0].legend(fontsize=7);save(fig,5,'marginal_training_returns','Actual unequal additional-token budgets and measuredwall costs','plot_data/paired_checkpoint_changes.csv; plot_data/marginal_convergence_summary.csv','Leading candidates have diminishing per-token returns;38negative,118nearzero','Not a fitted scalinglaw; wall includes I/O/evaluation, not isolatedoptimizercost')
    fig,axes=plt.subplots(1,4,figsize=(14,3.5))
    for ax,y in zip(axes,['utilization','inactive','rare','supported']):curve(ax,ds,'tokens',y)
    axes[0].axhline(.95,c='black',ls='--',lw=.7);axes[1].axhline(.05,c='black',ls='--',lw=.7);axes[0].legend([f'{n}: W{width[n]}' for n in NUMBERS],fontsize=6)
    save(fig,6,'dictionary_recovery','Same complete training-residue snapshot corpus at five milestones','plot_data/dictionary_utilization_summary.csv','140/40 recovery is nonmonotonic; zero and rare support separate','Supported means>=10observedfirings, not confirmedbiologicalconcept')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,n in zip(axes[0,:2],[140,40]):
        g=tr[(tr.trial_number==n)&(tr.from_tokens==67108864)&(tr.to_tokens==134217728)];matrix=g.pivot(index='before',columns='after',values='dictionary_fraction').reindex(index=['inactive','rare_1_to_9','supported_ge10'],columns=['inactive','rare_1_to_9','supported_ge10']);ax.imshow(matrix,cmap='Blues',vmin=0,vmax=1)
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{matrix.iloc[i,j]:.1%}',ha='center',va='center',fontsize=7)
        ax.set_xticks(range(3),['Inactive','Rare','Supported'],rotation=25);ax.set_yticks(range(3),['Inactive','Rare','Supported']);ax.set(title=f'{n}:67M→134M',xlabel='After',ylabel='Before')
    for n in NUMBERS:
        g=q[(q.trial_number==n)&(q.tokens==134217728)];axes[0,2].plot(g['quantile'],g.prevalence,color=COLORS[n])
    axes[0,2].set(xlabel='All-feature quantile',ylabel='Trainingresidueprevalence (fraction)')
    for ax,y in zip(axes[1,:2],['top1pct_mass_share','effective_mass_features']):curve(ax,ds,'tokens',y)
    a=lineage.set_index('trial_number').loc[NUMBERS];axes[1,2].bar(labels,a.recovered_supported_at134,label='Recovered supported',color='#0072B2');axes[1,2].bar(labels,a.recovered_rare_at134,bottom=a.recovered_supported_at134,label='Recovered rare',color='#E69F00');axes[1,2].set(xlabel='Trial',ylabel='Features inactive67M, active134M');axes[1,2].legend(fontsize=7)
    save(fig,7,'feature_states_concentration','Endpointstate flows, longitudinalrecovery andactivationmass','plot_data/feature_transition_summary.csv; plot_data/feature_lineage_summary.csv; plot_data/dictionary_utilization_summary.csv; plot_data/feature_distribution_quantiles.csv','Most140recovered features have>=10firings; concentration neednot track activity exactly','Alladjacent matrices andtop5%mass indata; indices sharelineage, not proven semantics')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for row,cohort in enumerate(['development','validation']):
        for ax,x,y in zip(axes[row],['nmse','nmse','explained_variance'],['relative_delta_nll_pct','kl_base_to_patched','relative_delta_nll_pct']):
            for n in NUMBERS:
                g=m[(m.trial_number==n)&(m.cohort==cohort)].sort_values('tokens');ax.plot(g[x],g[y],'o-',color=COLORS[n],ms=3,label=str(n))
            ax.set(xlabel=LABELS.get(x,x),ylabel=LABELS.get(y,y),title='Development32' if row==0 else 'Validation256')
    axes[0,0].legend(fontsize=7);save(fig,8,'numerical_behavioral_fidelity','Cohort-separated within-candidate dependencies','plot_data/checkpoint_metrics.csv','Numerical improvement does not uniformly translate into each behavioralmetric','Descriptive dependent trajectories; no causalobjective claim or extrapolatedthresholdcrossing')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    groupcolors={'reactivated':'#D55E00','persistent_supported_all5':'#009E73','persistent_inactive_all5':'#777777'}
    for row,n in enumerate([140,40]):
        for group,color in groupcolors.items():
            for ax,direction in zip(axes[row,:2],['decoder','encoder']):
                g=geo[(geo.trial_number==n)&(geo.direction==direction)&(geo.group==group)];ax.plot(g.cosine,g['quantile'],color=color,label=group.replace('_',' '));ax.set(title=f'{n} same-index {direction}',xlabel='67M vs 134M cosine (unitless)',ylabel='Feature quantile')
            g=geo[(geo.trial_number==n)&(geo.direction=='encoder')&(geo.group==group)];axes[row,2].plot(g.norm_change,g['quantile'],color=color,label=group)
        axes[row,2].set(title=f'{n} encoder norm change',xlabel='Encoder L2 norm change',ylabel='Feature quantile')
    axes[0,0].legend(fontsize=6);save(fig,9,'within_trajectory_feature_geometry','Recovered versuspersistentsupport same-indexdirectiondrift','plot_data/geometry_quantiles.csv; plot_data/feature_geometry_summary.csv','140reactivated decoder directions drift much more than persistentsupported group','Geometry isnot semantic stability; empty/zero-norm groups excluded withcounts')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for n in NUMBERS:
        g=p[p.trial_number==n];axes[0,0].scatter(g.relative_nll_degradation_pct_before,g.relative_nll_degradation_pct_after,s=6,alpha=.3,c=COLORS[n],label=str(n))
        for ax,key in [(axes[0,1],'relative_nll_degradation_pct_change'),(axes[0,2],'delta_nll_change'),(axes[1,0],'kl_base_to_patched_change')]:
            vals=np.sort(g[key]);ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),color=COLORS[n]);ax.axvline(0,c='black',ls='--',lw=.6)
        g=tails[tails.trial_number==n].set_index('stage').loc[['67M','134M']];axes[1,1].plot([0,1],g['relative_nll_degradation_pct_q0.95'],'o-',color=COLORS[n]);axes[1,2].plot([0,1],g['relative_nll_degradation_pct_q1'],'o-',color=COLORS[n])
    axes[0,0].plot([0,100],[0,100],c='black',ls='--',lw=.6);axes[0,0].set(xlabel='67M relativeNLL (%)',ylabel='134M relativeNLL (%)');axes[0,0].legend(fontsize=7)
    for ax,label in [(axes[0,1],'RelativeNLL change (pp)'),(axes[0,2],'Signed ΔNLLchange (nats /residue)'),(axes[1,0],'KLchange (nats /residue)')]:ax.set(xlabel=label,ylabel='SequenceECDF')
    for ax,label in [(axes[1,1],'95thpercentile relativeNLL (%)'),(axes[1,2],'Maximum relativeNLL (%)')]:ax.set_xticks([0,1],['67M','134M']);ax.set_ylabel(label)
    save(fig,10,'sequence_behavior_heterogeneity','Primary paired effects and tails withoutdropping proteins','plot_data/paired_sequence_changes.csv; plot_data/sequence_tail_summary.csv; plot_data/sequence_longitudinal_summary.csv','Mean benefits do not imply every protein improves; longitudinalgroups indata','Oneprotein perrecordedcluster; shared67Minduces cross-stageeffect dependence')
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for n in NUMBERS:
        g=m[(m.trial_number==n)&(m.cohort=='validation')].sort_values('tokens');axes[0].plot(g.final_training_corpus_dictionary_utilization,g.relative_delta_nll_pct,'o-',color=COLORS[n],label=f'{n} W{width[n]}');axes[1].plot(g.final_training_corpus_dictionary_utilization,g.kl_base_to_patched,'o-',color=COLORS[n]);axes[2].plot(g.mean_l0,g.relative_delta_nll_pct,'o-',color=COLORS[n]);last=g.iloc[-1];axes[1].annotate(f'{n} L0={last.mean_l0:.2f}',(last.final_training_corpus_dictionary_utilization,last.kl_base_to_patched),xytext=(3,3),textcoords='offset points',fontsize=6)
    axes[0].axhline(5,c='black',ls='--',lw=.7);axes[1].axhline(.05,c='black',ls='--',lw=.7)
    for ax in axes[:2]:ax.axvline(.95,c='black',ls='--',lw=.7)
    axes[0].set(xlabel='Finaltrainingutilization (fraction)',ylabel='RelativeNLL degradation (%)',title='33M→67M→134M');axes[0].legend(fontsize=6);axes[1].set(xlabel='Finaltrainingutilization (fraction)',ylabel='KL(native||reconstruction) (nats /residue)');axes[2].set(xlabel='MeanL0 (features /residue)',ylabel='RelativeNLL degradation (%)');axes[2].axvspan(16,32,color='#0072B2',alpha=.1)
    save(fig,11,'fidelity_dictionary_quality','Traininglineage,width,sparsity and qualitytargets','plot_data/checkpoint_metrics.csv','140/40 recover dictionarysupport;150pointtargetpass remainsdense','Different configs confound cross-candidate rankings; noarchitecturesuperiority')
    fig,axes=plt.subplots(1,3,figsize=(13,3.8));g=drift[drift.trial_number==140];vals=np.sort(g.native_nll_drift);axes[0].plot(vals,np.arange(1,len(vals)+1)/len(vals),color=COLORS[140]);axes[0].set(xlabel='NativeNLL drift (nats /residue)',ylabel='SequenceECDF',title='Same savednative drift across5candidates')
    for n in [140,40]:
        g=drift[drift.trial_number==n];axes[1].scatter(g.native_relative_drift_pct,g.primary_relative_change,s=8,alpha=.4,color=COLORS[n],label=str(n))
    axes[1].set(xlabel='NativeNLL relative drift (%)',ylabel='PrimarypairedNLLchange (pp)');axes[1].legend(fontsize=7)
    f=ns.set_index('trial_number').loc[NUMBERS]
    for offset,key,marker in [(-.15,'primary_relative_change_mean','o'),(0,'common_denominator_change_mean','s'),(.15,'common_native_change_mean','x')]:axes[2].scatter(np.arange(5)+offset,f[key],marker=marker,label=key.replace('_mean','').replace('_',' '))
    axes[2].set_xticks(np.arange(5),labels);axes[2].set(xlabel='Trial',ylabel='MeanpairedNLLchange (pp)');axes[2].legend(fontsize=6)
    save(fig,12,'numerical_repeatability','Native scalarNLLdrift and algebraic denominator sensitivities','plot_data/per_sequence_drift.csv; plot_data/numerical_repeatability_summary.csv','Leading140 conclusionrobust; smallmean drift doesnotremoveindividualvariability','Native logits/agreementNOTSAVED; same-processrepeatedcheckpointcontrol NOTRUN; nohypotheticalcontrolplotted')
    def status_table(frame,criterion,value,target,status,number,title,inputs,interpretation,limits):
        criteria=frame[criterion].drop_duplicates();cells=[];rowlabels=[]
        for key in criteria:
            group=frame[frame[criterion].eq(key)];rowlabel=key
            if target in group and pd.notna(group.iloc[0][target]):rowlabel+=f' ({group.iloc[0][target]:g})'
            rowlabels.append(rowlabel);row=[]
            for n in NUMBERS:
                r=group[group.trial_number.eq(n)].iloc[0];text=str(r[status]);
                if value in r and pd.notna(r[value]):
                    try:observed=f'{float(r[value]):.5g}'
                    except (TypeError,ValueError):observed=str(r[value])
                    text+=' '+observed
                if 'signed_margin' in r and pd.notna(r['signed_margin']):text+=f'\nmargin {float(r.signed_margin):+.3g}'
                row.append(text)
            cells.append(row)
        fig,ax=plt.subplots(figsize=(11,7));ax.axis('off');table=ax.table(cellText=cells,rowLabels=rowlabels,colLabels=labels,loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(6.5);table.scale(1,2.1)
        for cell in table.get_celld().values():
            text=cell.get_text().get_text()
            if text.startswith('PASS'):cell.set_facecolor('#DDEEE5')
            elif text.startswith('FAIL'):cell.set_facecolor('#F5DECE')
            elif text.startswith('INCONCLUSIVE') or text.startswith('NOT RUN'):cell.set_facecolor('#EEEEEE')
        ax.set_title(interpretation,pad=20);save(fig,number,title,'Every frozen condition separately evaluated',inputs,interpretation,limits)
    status_table(qual,'criterion','observed','target','status',13,'production_qualification','plot_data/production_qualification.csv','No production-qualified SAE;150meanNLLpointtargetPASS','Signedmargins inunderlyingCSV; independentseeds/confirmationNOTRUN; complementaryutil/inactivity not independentrankvotes')
    extra=[]
    for n,g in gate.groupby('trial_number'):
        extra.extend([{'trial_number':n,'criterion':'Formal overall','observed':np.nan,'required':np.nan,'status':g.formal_candidate_gate.iloc[0]}, {'trial_number':n,'criterion':'Contextual overall','observed':np.nan,'required':np.nan,'status':g.contextual_candidate_gate.iloc[0]}])
    dashboard=pd.concat([gate,pd.DataFrame(extra)],ignore_index=True);dashboard.to_csv(DATA/'gate_dashboard_rows.csv',index=False)
    status_table(dashboard,'criterion','observed','required','status',14,'frozen_268m_decision','plot_data/continuation_gate_results.csv','Gate X: PASS through trial140; trial40 retains a development caveat','Exactfrozenprotocol; sparse eligibility required; sciencejustification isnot authorization orproductionqualification')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,y in zip(axes[0],['gradient_norm','learning_rate','mean_l0']):curve(ax,t,'tokens_processed',y)
    curve(axes[1,0],t,'optimizer_step','normalized_reconstruction_mse');axes[1,0].set_yscale('log')
    r=rt.set_index('trial_number').loc[NUMBERS];axes[1,1].bar(labels,r.approx_tokens_per_second/1e3,color=[COLORS[n] for n in NUMBERS]);axes[1,1].set(xlabel='Trial',ylabel='Approxtrainingthroughput (thousandtokens /s)');axes[1,1].text(.05,.95,'CampaignGPUpeak: NOT RECORDED',transform=axes[1,1].transAxes,va='top',fontsize=7)
    axes[1,2].bar(np.arange(5)-.18,r.observed_candidate_window_seconds/60,.35,label='Measured134Mstage');r2=proj.set_index('trial_number').loc[NUMBERS];axes[1,2].bar(np.arange(5)+.18,r2.projected_candidate_seconds/60,.35,label='Projected268Mstage');axes[1,2].set_xticks(np.arange(5),labels);axes[1,2].set(xlabel='Trial',ylabel='Candidatewalltime (minutes)');axes[1,2].legend(fontsize=6);axes[0,0].legend(fontsize=7)
    save(fig,15,'optimizer_computational_diagnostics','Actualgradient/LR/token/update traces and measuredcost model','plot_data/training_curve_summary.csv; plot_data/runtime.csv; plot_data/next_stage_runtime_projection.csv','Projectedcost based on measured134Mstage, not prior46minestimate','Approxtrainingclock includescheckpointI/O; memoryunavailable, nohistoricalsmoke substituted')
    pd.DataFrame(manifest).to_csv(OUT/'figure_manifest.csv',index=False);(DATA/'README.md').write_text('Reproduce: python -m experiments.training_convergence.convergence_268m_figures --from-summary results/summaries/training_convergence_134m\nAll actualobservations. Deterministic <=512measured points per continuationstage plusalloriginalsparse rows. No smoothing. Lines arevisualguides betweenrealmeasurements, not interpolatedobservations. Development32 separate fromvalidation256 andoriginalnormalizedprefix.\n')
    print('Generated15 measured figure sets asPDF/SVG/300dpiPNG')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--from-summary');args=parser.parse_args();main(args.from_summary)
