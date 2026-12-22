"""Normally trackable134M summaries and model-free figure reproduction."""
from pathlib import Path
import json,shutil
import pandas as pd
from experiments.training_convergence.convergence_268m_figures import FILES
ROOT=Path('results/20261211/sprint5c');DEST=Path('results/summaries/training_convergence_134m')

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    for name,source in FILES.items():shutil.copyfile(ROOT/source,DEST/(name+'.csv'))
    for name,source in {'campaign_audit.csv':'audit/campaign_audit.csv','checkpoint_audit.csv':'audit/checkpoint_audit.csv','sample_stream_audit.csv':'audit/sample_stream_audit.csv','milestone_reconciliation.csv':'audit/milestone_reconciliation.csv','candidate_configurations.json':'audit/candidate_configurations.json','continuation_decision.json':'continuation_decision/continuation_decision.json','recovered_support_summary.csv':'dictionary_dynamics/recovered_support_summary.csv','qualification_tiers.csv':'production_qualification/qualification_tiers.csv','cross_candidate_associations.csv':'convergence/cross_candidate_associations.csv','numerical_behavior_associations.csv':'convergence/numerical_behavior_associations.csv'}.items():shutil.copyfile(ROOT/source,DEST/name)
    m=pd.read_csv(DEST/'checkpoint_metrics.csv');m[m.cohort.eq('validation')].to_csv(DEST/'behavioral_validation_summary.csv',index=False)
    shutil.copyfile('figures/20261211/sprint5c/figure_manifest.csv',DEST/'figure_manifest.csv')
    decision=json.loads((DEST/'continuation_decision.json').read_text())
    (DEST/'README.md').write_text(f'''# Finalist convergence through134,217,728 tokens

Versioned Sprint5C summaries. Original67M summary directory is preserved. Source commit036e130f2234465c4d03ad5be25ff6bd5bb27903. Canonical campaign results/20261211/sprint5/convergence; frozen200-trial source topk_sae/sweeps/optuna_20261210_large_corpus. No checkpoints, SQLite or raw/tokenactivation arrays here.

Decision: **{decision['recommendation']}** ScientificgateX{decision['gate_X']}; no campaign launched, no independentseed runs or reserved368outcomes. Original frozen268M decision protocolSHA256:{decision['frozen_protocol_sha256']}. Full-validation formalpass140/40;140 corroborated bydevelopment,40hasdevelopment disagreement. Dense150cannottrigger sparsegate,118strictL0violationcannotberoundedaway. No productionqualifiedSAE. Allfive remain in frozen design, no silent subsetselection.

Audit reconciles all5latest134Mcheckpoints,all20retained milestone evaluations andreportJSON,normalization/dataset/design/backbone/config/optimizer/sampler state. Everylogged batchhash replayed fromsource33Mcoverage state,67Mboundary and134Mfinal states match. Original andprior67Moutputs unchanged. Actual134Mcampaign2940.803729s. CUDApeak NOT RECORDED. Conditional268M cost projection~93minutes(~112with20%headroom), not measuredfuturebehavior or runtime. Timingmodel:2× lateststage traininginterval lessrecordedintermediateevaluators plusunchangedevaluationpattern andI/Oresidual; firstupdateexcluded,periodiccheckpointI/Oincluded. Storage twoadditionalretainedmilestonespercandidate~1.737GiB plusatomictemps/logs;20GiBguard.

Primaryestimand: mean across256proteins of100*(patchedNLL−freshnativeNLL)/freshnativeNLL oncorrectnextresiduetargets. KL(native||reconstructed),nats pertarget,sequenceweighted. Pairedchange=AFTER−BEFORE;negative favorsfidelity. nll_improvement_pp andkl_reduction negatechange,positive favorable. Whole-recorded-cluster pairedbootstrap2000draws/seed42,256one-percluster,allvalid;10000drawssecondarysensitivity only.33→67,67→134(primary),33→134overlap andarenot independentreplications. Cohortwasdevelopment-informed/adaptivelyselected;CIsarenot confirmation or numerical-rununcertainty.

NativeNLLdriftmean+0.0000474548,SD.00226525,maxabsolute.01076698nats; individualeffectsarenotguaranteednegligible. Common-denominator sensitivity keeps eachcheckpointpairednumerator anduses67Mnative denominator. Common-native sensitivity compares scalarpatchedNLLs relative to67Mnative; it also retainsnative drift andisnot aprimaryreplacement orlogitcomparison. Bothleave140conclusionunchanged. Nativelogits/KL/agreementacrossruns NOT SAVED. Optionalsame-processrepeatedcheckpointcontrol NOT RUN; noexactcross-processbackboneclaim.

Separatecohorts: fixed4096-activation normalized-space prefix(originalscreeningonly); live32development at50,67,100,134M; full256validation at33,67,134M(67783targets). Missingfullvalidation50/100Mremainsabsent. RawhiddenNMSE/EV/cosine notsame as normalizedtraining MSE. Trainingall-CLM normalizedMSE,totalobjectiveequalsMSE(allfinalistregularizers0),constantlr,float32SAE/bf16backbone,TF32off,tuple6=block5out/block6in. Compacttrainingtable retainsalloriginalsparse rows and<=512actualmeasured continuation rows perstage pertrial,includingendpoints,nosmoothingorfabricatedcoordinates. Fullhistories localSprint5C/histories andrawlogs untouched.

Dictionaryfixedsnapshots use samefull1,361,206trainingresidues/5136proteins,whole-proteinCLMpooling,fourspecialsexcluded. Inactive0,rare1–9,supported>=10,disjoint/exhaustive. Historicalcumulativefiring andvalidationnonobservationseparate. Top1%/5%mass shares selectceil(width*fraction)largestactivationmassfeatures;effectivemasscount1/sum(shares²). Same-indexgeometrycompares continuedparameterlineage,notsemantics. Reactivated=count67zero,count134positive; persistent supported/inactiveacrossall5snapshots,repeatstatechangescountsthree-categorychanges. Zero-normgeometryexcludedwithsupportcounts. RecoveredfeaturesCSVpreservescounts33/50/67/100/134,prevalence/conditionalmagnitude. No absorption/splitting/polysemanticity/biologicalcausalclaim.

Everyproductiontargetandsignedmargininproduction_qualification.csv.150mean4.57196<5ispointPASS,butsparse/robustCI/KL/top1/utilizationfail.140bestfeasible5.92278stillfails5.40nowmeetsL0/EV/utilizationbutnotNLL/KL/top1. Independentseeds/confirmationNOTRUN. Frozen268Mconditions>=.25ppNLLimprovement,upperpairedNLLchangeCI<0,>=.003KLreduction,upperKLchangeCI<0,utilizationloss<=.02,L016–32,identityexact,hook/backbone/numericsvalid. Strictzeros/boundariesnotrounded. Additionaldevelopmentdisagreementfor40isexplicit;globalPASSvia140.

Reproduce measuredfigures withoutmodels/checkpoints/SQLite:

    python -m experiments.training_convergence.convergence_268m_figures --from-summary results/summaries/training_convergence_134m

Regenerate canonicalnewanalysis(readonlysources): python -m experiments.training_convergence.convergence_268m_analysis. Compactexport: python -m experiments.training_convergence.convergence_268m_summary.15setsPDF/SVG/300dpiPNGandcopiedplotdata infigures/20261211/sprint5c;figure_manifest.csvrecordsinputs/purpose/script/interpretation/limitations. Linesconnectactualobservationsonly. No extrapolatedbehavior/scalinglaw. No forceadd/commit/push;frozenhistorypreserved.
''')
    print('Prepared',len(list(DEST.iterdir())),'compact134Mfiles')
if __name__=='__main__':main()
