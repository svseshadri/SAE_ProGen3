"""Reproduce sprint figures exclusively from saved data; PDF/SVG/300-dpi PNG."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS={1:'#777777',727:'#CC79A7',1644:'#009E73',2942:'#E69F00',3256:'#0072B2',3228:'#56B4E9'}


def make_figures(results='results/20261209',figures='figures/20261209'):
    results=Path(results);figures=Path(figures);figures.mkdir(parents=True,exist_ok=True)
    data_dir=figures/'plot_data';data_dir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'none','pdf.fonttype':42})
    manifest=[]
    def read(path,name):
        f=pd.read_csv(path);f.to_csv(data_dir/f'{name}.csv',index=False);return f
    def save(fig,name,sources,meaning):
        fig.tight_layout()
        for ext in ['png']: fig.savefig(figures/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        manifest.append({'figure':name,'sources':sources,'outputs':';'.join(str(figures/f'{name}.{e}') for e in ['png']),
                         'meaning':meaning,'reproduce':'python -m experiments.behavioral_fidelity.baseline_fidelity_figures'})
        plt.close(fig)
    def label(axes):
        for x,a in zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ',np.ravel(axes)):a.set_title(x,loc='left',fontweight='bold')
    fidelity=read(results/'fidelity_summary.csv','fidelity_summary').iloc[0]
    residual=read(results/'residual_summary.csv','residual_summary')
    recon=read('results/reconstruction_evaluation.csv','reconstruction')
    identity=read('results/identity_patch_evaluation.csv','identity')
    fig,ax=plt.subplots(1,4,figsize=(14,3.4));label(ax)
    ax[0].bar(['Baseline','Full SAE'],[fidelity.mean_base_nll,fidelity.mean_patched_nll],color=['#777777','#D55E00'])
    ax[0].set_ylabel('Mean sequence NLL (nats/token)');ax[0].set_ylim(0,3)
    ax[0].text(.03,.98,f'n = {int(fidelity.n_sequences):,} sequences; mean ΔNLL = {fidelity.mean_delta_nll:.3f}',transform=ax[0].transAxes,va='top',fontsize=7)
    ax[1].plot(residual['lambda'],residual.mean_delta_nll,'o-',color='#0072B2',label='Residual restored')
    ax[1].plot(residual['lambda'],residual.mean_random_delta_nll,'--',color='#999999',label='Matched random noise')
    ax[1].axhline(0,color='black',lw=.5);ax[1].set_xlabel('Fraction of residual restored');ax[1].set_ylabel('Mean ΔNLL (nats/token)')
    ax[1].legend(fontsize=7);ax[1].text(.4,.9,f'n = {int(residual.n_sequences.iloc[0])} sequences',transform=ax[1].transAxes)
    ax[2].bar(['Mean of\nsequence ratios','Ratio of\nmean NLLs'],[fidelity.mean_sequence_relative_pct,fidelity.relative_of_means_pct],color=['#0072B2','#56B4E9'])
    ax[2].set_ylabel('Relative NLL degradation (%)');ax[2].set_ylim(0,45)
    ax[2].text(.03,.98,f'Corrected identity: max |ΔNLL|\n= {identity.delta_nll.abs().max():.1g} (n={len(identity)})',transform=ax[2].transAxes,va='top',fontsize=8)
    checkpoint_metrics=json.loads((results/'atlas/metadata.json').read_text())['training_metrics']
    metric_data=pd.DataFrame([{'metric':'normalized_validation_NMSE','value':checkpoint_metrics['val_nmse']},
                             {'metric':'normalized_validation_explained_variance','value':checkpoint_metrics['val_explained_variance']}])
    metric_data.to_csv(data_dir/'checkpoint_validation_metrics.csv',index=False)
    ax[3].bar(['Validation\nNMSE','Validation\nexplained variance'],metric_data.value,color=['#56B4E9','#009E73'])
    ax[3].set_ylim(0,1);ax[3].set_ylabel('Normalized SAE validation metric (unitless)')
    ax[3].text(.03,.98,'Stored checkpoint metrics;\nnormalized input space',transform=ax[3].transAxes,va='top',fontsize=7)
    fig.suptitle('Historical off-training-layer behavior; full reconstruction SAE(h) differs from additive h + Wdec Δz',fontsize=9,y=1.03)
    save(fig,'figure1_reconstruction_behavioral_fidelity','fidelity_summary;residual_summary;reconstruction;identity;checkpoint_validation_metrics',
         'Full reconstruction is behaviorally disruptive; additive displacements are a separate operation. No new backbone run.')
    atlas=read(results/'atlas/feature_atlas.csv','feature_atlas');seq=read(results/'atlas/sequence_features.csv','sequence_features')
    pos=read(results/'atlas/position_profiles.csv','position_profiles');assoc=read(results/'atlas/associations.csv','associations')
    ex=read(results/'atlas/representative_activations.csv','representative_activations');pairs=read(results/'atlas/pair_diagnostics.csv','pair_diagnostics')
    features=[1,727,1644,2942,3256]; test=atlas.loc[atlas.split=='test'].set_index('feature_id')
    fig,ax=plt.subplots(2,2,figsize=(10,7));label(ax)
    a=ax[0,0];a.bar([str(f) for f in features],[test.loc[f,'zero_fraction'] for f in features],color=[COLORS[f] for f in features])
    a.set_ylim(0,1);a.set_ylabel('Fraction of residue tokens inactive');a.set_xlabel('SAE feature')
    for i,f in enumerate(features):a.text(i,.94,f'{100*test.loc[f,"zero_fraction"]:.2f}%',ha='center',fontsize=7)
    a=ax[0,1]
    for i,f in enumerate(features):
        r=test.loc[f];a.plot([i,i],[r.nonzero_q25,r.nonzero_q75],color=COLORS[f],lw=6)
        a.plot(i,r.nonzero_q50,'o',color='black',ms=3)
        a.plot(i,r.conditional_mean_activation,'D',color=COLORS[f],ms=5)
    a.set_xticks(range(len(features)),features);a.set_ylabel('Nonzero activation (SAE units)');a.set_xlabel('Feature; bar = IQR, dot = median, ◇ = mean');a.set_ylim(bottom=0)
    a=ax[1,0];s=seq.loc[seq.split=='test']
    a.boxplot([s.loc[s.feature_id==f,'mean_activation'] for f in features],tick_labels=features,showfliers=True,
              flierprops={'marker':'.','markersize':3})
    a.set_ylabel('Sequence mean activation (SAE units)');a.set_xlabel('Feature; n = 128 sequences each');a.set_ylim(bottom=0)
    a=ax[1,1]
    for f in features:
        g=pos.loc[(pos.split=='test')&(pos.feature_id==f)];a.plot((g.position_decile+.5)/10,g.mean_activation,label=str(f),color=COLORS[f])
    a.set_xlabel('Relative sequence position (decile centers)');a.set_ylabel('Token-weighted mean activation');a.set_ylim(bottom=0);a.legend(ncol=3,fontsize=7)
    save(fig,'figure2_native_activation_characteristics','feature_atlas;sequence_features;position_profiles',
         'Residue-only descriptive observations on 128 sampled test sequences; nonzero intervals are IQRs, not confidence intervals.')
    stats=read(results/'refit_statistics.csv','refit_statistics');boot=read('results/confirmatory_causal_bootstrap.csv','historical_bootstrap')
    loo=read(results/'leave_one_sequence_out.csv','leave_one_sequence_out');homology=read(results/'homology_robust_sensitivity.csv','homology_sensitivity')
    convergence=read(results/'bootstrap_prefix_stability.csv','bootstrap_prefix_stability')
    fig,ax=plt.subplots(1,3,figsize=(12,3.8));label(ax)
    for i,f in enumerate([1644,2942,3256]):
        r=stats.loc[stats.feature_id==f].iloc[0];h=homology.loc[homology.feature_id==f].iloc[0]
        ax[0].errorbar(r.beta_dose_x_concept,i+.12,xerr=[[r.beta_dose_x_concept-r.interaction_ci_low],[r.interaction_ci_high-r.beta_dose_x_concept]],fmt='o',color=COLORS[f],capsize=3)
        ax[0].errorbar(h.beta_dose_x_concept,i-.12,xerr=[[h.beta_dose_x_concept-h.ci_low],[h.ci_high-h.beta_dose_x_concept]],fmt='s',mfc='white',color=COLORS[f],capsize=3)
        b=boot.loc[boot.feature_id==f,'beta_dose_x_concept'];ax[1].hist(b,bins=45,histtype='step',density=True,label=str(f),color=COLORS[f])
        a=loo.loc[loo.feature_id==f,'beta_dose_x_concept'];ax[2].plot(a,np.full(len(a),i),'.',color=COLORS[f],alpha=.5,ms=3)
    ax[0].set_yticks(range(3),['1644 / PS00135','2942 / both motifs','3256 / PS00134']);ax[0].set_xlabel('Interaction coefficient (legacy response / target dose)')
    ax[0].text(.10,1.03,'● Sequence clustered  □ Homology clustered',transform=ax[0].transAxes,fontsize=7)
    ax[1].set_xlabel('Sequence bootstrap interaction coefficient');ax[1].set_ylabel('Density (5,000 saved replicates)');ax[1].legend(fontsize=7)
    ax[2].set_yticks(range(3),['1644','2942','3256']);ax[2].set_xlabel('Leave-one-sequence-out coefficient')
    for a in ax:a.axvline(0,color='black',lw=.7)
    fig.suptitle('Historical off-training-layer perturbations: unsigned same-position concentration\nNo biological localization or directionality established',fontsize=9,y=1.09)
    save(fig,'figure3_historical_unsigned_statistical_evidence','refit_statistics;historical_bootstrap;leave_one_sequence_out;homology_sensitivity',
         'Historical interactions reproduced; homology-robust interval for 3256 crosses zero. Legacy readout uses same-position labels and unsigned changes.')
    fig,ax=plt.subplots(2,3,figsize=(13,7));label(ax)
    a=ax[0,0];a.hist(test.activation_frequency,bins=45,color='#0072B2');a.set_xlabel('Residue token activation frequency');a.set_ylabel('Number of features (4,096)')
    a=ax[0,1];a.scatter(test.activation_frequency,test.conditional_mean_activation,s=4,alpha=.35,color='#0072B2');a.set_xlabel('Residue token activation frequency');a.set_ylabel('Conditional mean activation')
    a=ax[0,2];m=assoc.loc[(assoc.split=='test')&(assoc.annotation=='has_ps00134')].merge(test.reset_index(),on='feature_id')
    a.scatter(m.activation_frequency,m.auroc,s=4,alpha=.3,color='#0072B2');a.axhline(.5,color='grey',lw=.5);a.set_ylim(0,1);a.set_xlabel('Activation frequency');a.set_ylabel('Sequence-max AUROC\n(PS00134 cross-reference)')
    a=ax[1,0];f=ex.loc[(ex.split=='test')&(ex.feature_id==3256)];
    for i,(sid,g) in enumerate(f.groupby('sequence_id')):
        im=a.scatter(g.relative_position,np.full(len(g),i),c=g.activation,cmap='viridis',vmin=0,vmax=max(f.activation.max(),1),s=8,marker='s')
    fig.colorbar(im,ax=a,fraction=.046,label='Activation (SAE units)')
    a.set_yticks(range(f.sequence_id.nunique()),[str(x) for x in f.sequence_id.unique()]);a.set_xlabel('Relative residue position');a.set_ylabel('Example test sequence ID (feature 3256)')
    for a,column,title in [(ax[1,1],'sequence_jaccard','Sequence coactivation Jaccard'),(ax[1,2],'decoder_cosine','Decoder cosine similarity')]:
        matrix=pairs.pivot(index='feature_a',columns='feature_b',values=column)
        im=a.imshow(matrix,cmap='viridis' if column=='sequence_jaccard' else 'coolwarm',vmin=0 if column=='sequence_jaccard' else -1,vmax=1)
        a.set_xticks(np.arange(0,len(matrix),4),matrix.columns[::4],rotation=90,fontsize=6);a.set_yticks(np.arange(0,len(matrix),4),matrix.index[::4],fontsize=6);a.set_xlabel(f'{len(matrix)} candidate / prevalent directions');a.set_ylabel(title);fig.colorbar(im,ax=a,fraction=.046)
    save(fig,'figure4_observational_feature_atlas','feature_atlas;associations;representative_activations;pair_diagnostics',
         'Dictionary-wide features, sampled sequences. Similarity does not establish redundancy or polysemanticity; annotation absence is not verified biological absence.')
    loc=read(results/'native_3256_localization_summary.csv','native_localization');cohort=read(results/'native_3256_cohort_sequences.csv','native_cohort')
    fig,ax=plt.subplots(1,2,figsize=(9,3.5));label(ax)
    g=cohort.loc[cohort.has_ps00134]
    ax[0].scatter(g.nonmotif_mean_activation,g.motif_mean_activation,s=18,color=COLORS[3256]);lim=max(g.nonmotif_mean_activation.max(),g.motif_mean_activation.max())*1.05
    ax[0].plot([0,lim],[0,lim],color='grey',lw=.7);ax[0].set_xlim(0,lim);ax[0].set_ylim(0,lim)
    ax[0].set_xlabel('Non-pattern residue mean activation');ax[0].set_ylabel('PS00134 pattern residue mean activation')
    for i,r in loc.iterrows():
        ax[1].errorbar(r.mean_paired_activation_difference,i,xerr=[[r.mean_paired_activation_difference-r.ci_low],[r.ci_high-r.mean_paired_activation_difference]],fmt='o',color=COLORS[3256],capsize=3)
    ax[1].set_yticks(range(len(loc)),loc.resampling_unit);ax[1].axvline(0,color='grey',lw=.7);ax[1].set_xlabel('Sequence mean paired activation difference\n(percentile 95% bootstrap CI)')
    save(fig,'supplement_native_3256_pattern_localization','native_localization;native_cohort',
         'Observational input-residue localization in selected historical cohort, not causal control or independent confirmation.')
    fig,ax=plt.subplots(1,2,figsize=(10,3.4));label(ax)
    for f in [1644,2942,3256]:
        g=convergence.loc[convergence.feature_id==f];ax[0].plot(g.n_replicates,g.ci_low,'o-',color=COLORS[f],label=str(f));ax[0].plot(g.n_replicates,g.ci_high,'s--',color=COLORS[f])
    ax[0].set_xlabel('Saved bootstrap prefix size');ax[0].set_ylabel('95% interval endpoints (legacy coefficient)');ax[0].legend(fontsize=7)
    counts=stats.loc[stats.feature_id.isin([1644,2942,3256])]
    ax[1].bar(counts.feature_id.astype(str),counts.n_concept_positive_sequences,label='Annotation present',color='#0072B2')
    ax[1].bar(counts.feature_id.astype(str),counts.n_concept_negative_sequences,bottom=counts.n_concept_positive_sequences,label='Annotation absent',color='#E69F00')
    ax[1].set_ylim(0,80);ax[1].set_ylabel('Unique sequences');ax[1].set_xlabel('Feature-specific historical cohorts');ax[1].legend(fontsize=7)
    save(fig,'supplement_bootstrap_and_cohort_support','bootstrap_prefix_stability;refit_statistics',
         'Prefix endpoint stability is a diagnostic, not proof of bootstrap convergence; cohorts are selected and imbalanced.')
    fig,ax=plt.subplots(1,3,figsize=(12,3.6));label(ax)
    compare=atlas.pivot(index='feature_id',columns='split',values='activation_frequency')
    ax[0].scatter(compare.train,compare.test,s=4,alpha=.3,color='#0072B2')
    limit=max(compare.max())*1.05
    ax[0].plot([0,limit],[0,limit],color='grey',lw=.7);ax[0].set_xlim(0,limit);ax[0].set_ylim(0,limit)
    ax[0].set_xlabel('Discovery-split token prevalence');ax[0].set_ylabel('Test-split token prevalence')
    for i,f in enumerate(features):
        for split,offset,marker in [('train',-.1,'o'),('test',.1,'s')]:
            r=assoc.loc[(assoc.feature_id==f)&(assoc.split==split)&(assoc.annotation=='has_ps00134')].iloc[0]
            ax[1].plot(i+offset,r.auroc,marker,color=COLORS[f],mfc='white' if split=='train' else COLORS[f])
    ax[1].set_xticks(range(len(features)),features);ax[1].set_ylim(0,1);ax[1].set_ylabel('PS00134 cross-reference AUROC')
    ax[1].set_xlabel('Feature; ○ train, ■ test (sequence maxima)')
    composition=seq.drop_duplicates(['split','sequence_id']).groupby(['split','class_label']).size().unstack(fill_value=0)
    ax[2].bar(composition.index,composition[1],color='#0072B2',label='S1A class proxy')
    ax[2].bar(composition.index,composition[0],bottom=composition[1],color='#999999',label='Background')
    ax[2].set_ylabel('Sampled sequences');ax[2].set_ylim(0,160);ax[2].legend(fontsize=7)
    fig.suptitle('Descriptive split comparison: test data are not independent confirmation after historical candidate selection',fontsize=9,y=1.05)
    save(fig,'supplement_discovery_test_comparison','feature_atlas;associations;sequence_features',
         'Train/test comparison without independent-validation claim; 128 uniformly selected sequences per split, not balanced by class.')
    pd.DataFrame(manifest).to_csv(figures/'figure_manifest.csv',index=False)
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default='results/20261209');p.add_argument('--figures',default='figures/20261209')
    a=p.parse_args();make_figures(a.results,a.figures)
