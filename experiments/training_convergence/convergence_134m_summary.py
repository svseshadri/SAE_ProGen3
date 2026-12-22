"""Prepare normally trackable compact Sprint5B summaries without payloads."""
from pathlib import Path
import shutil
import pandas as pd
ROOT=Path('results/20261211/sprint5b');DEST=Path('results/summaries/training_convergence_67m')
FILES={'checkpoint_metrics.csv':'histories/checkpoint_metrics.csv','training_curve_summary.csv':'histories/training_curve_summary.csv','development_curve_summary.csv':'histories/prefix_development.csv','paired_checkpoint_changes.csv':'paired/paired_checkpoint_changes.csv','dictionary_utilization_summary.csv':'dictionary/dictionary_utilization_summary.csv','feature_transition_summary.csv':'dictionary/feature_transition_summary.csv','sequence_tail_summary.csv':'paired/sequence_tail_summary.csv','production_qualification.csv':'audit/production_qualification.csv','candidate_configurations.json':'audit/candidate_configurations.json','feature_distribution_quantiles.csv':'dictionary/distribution_quantiles.csv','paired_sequence_changes.csv':'paired/paired_sequence_changes.csv','family_changes.csv':'paired/family_changes.csv','runtime.csv':'audit/runtime.csv','feature_lineage_summary.csv':'dictionary/feature_lineage_summary.csv','next_stage_runtime_projection.csv':'protocols/next_stage_runtime_projection.csv','development_checkpoint_changes.csv':'paired/development_checkpoint_changes.csv'}

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    for name,source in FILES.items():shutil.copyfile(ROOT/source,DEST/name)
    m=pd.read_csv(DEST/'checkpoint_metrics.csv');m[m.cohort.eq('validation')].to_csv(DEST/'behavioral_validation_summary.csv',index=False)
    shutil.copyfile('figures/20261211/sprint5b/figure_manifest.csv',DEST/'figure_manifest.csv')
    (DEST/'README.md').write_text('''# Frozen finalist convergence through67,108,864 tokens

Source commit6f2b54af8ba750ecc8f537f2c0eb8054697df1bd; source campaign results/20261211/sprint5/convergence and original screening topk_sae/sweeps/optuna_20261210_large_corpus. Analysis: python -m analysis.statistics.convergence_statistics; summaries: python -m experiments.training_convergence.convergence_134m_summary. Exact source/config/normalization/design fingerprints in candidate_configurations.json and local audit/checkpoint_hashes.csv. No checkpoint, database or activation payload is included.

All5 reached67,108,864 total tokens from33,554,432; all10 report milestones/checkpoint evaluations reconcile; original settings and sample stream unchanged. Actual campaign1541.716835s. No candidate meets5% meanNLL;150 L0~64 and118 L032.057241 violate strict16–32. Technical qualification does not imply production eligibility. Next134,217,728 stage READY_NOT_LAUNCHED, reserved368 and independent finalist seeds NOT RUN, causal promotion BLOCKED.

Training: normalized all-CLM activation MSE per optimizer batch; total objective identical for theseTopK/BatchTopK finalists (regularizer0). Full measured source+continued rows preserved locally under results/20261211/sprint5b/histories/trial_NNNN_full_history.csv and raw sources unchanged. training_curve_summary retains every sparse original row and deterministic <=512 actual continuation observations per finalist, including endpoints. No smoothing, invented coordinates or metric interpolation. Every continuation batch hash was replayed from original source coverage state.

Development_curve_summary is the distinct fixed4096-normalized-activation-prefix diagnostic at original33.55M budget checkpoints, NOT32-protein live behavioral development. checkpoint_metrics separates cohort=development(32proteins,50.33M/67.11M) and validation(256proteins/256recordedclusters/67783residues,33.55M/67.11M). There is NO33.55M32-protein measurement or50.33Mfullvalidation measurement; those remain missing. Trial38 development50.33M→67.11M NLL worsens+0.195801pp (paired95%CI−0.588794to1.056719) whileNMSE improves; this is inconclusive local divergence, not full validation worsening. Numerical live representation metrics use original hidden coordinates; prefix NMSE is normalized-space and must not be joined as a continuous common validation trace.

Behavior: next-residue targets, exclude pads/four CLM specials, full replacement tuple6=block5out/block6in; fresh native/identity in same process per sequence/checkpoint. Primary NLL=mean_i100*(patchedNLL_i−nativeNLL_i)/nativeNLL_i. KL=nats/native||reconstructed, sequence mean. delta_nll is signed per-sequence mean NLL change, not mean absolute change. Paired checkpoint effects are AFTER−BEFORE; negative favors fidelity. nll_improvement_pp is BEFORE−AFTER, positive favorable. PairedCI:2000whole-recorded-cluster bootstrap draws seed42; all256one-per-cluster. These are exploratory selected/reused validation comparisons, not confirmation. Separate-run native mean drift−0.0000474548nats, maxper-sequence absolute drift0.01076698; exact cross-process backbone equivalence not established. Paired bootstrap does not remove numerical drift or adaptive selection bias.

Dictionary: fixed parameters evaluated on samefull1,361,206 training residue positions in5136proteins; whole-protein CLM pooling; inactivecount0, rare1–9,supported>=10,disjoint. Cumulative optimizer firing and validation non-observation separate. Transition tables identify same-index within continued lineage, not cross-init correspondence or proven unchanged semantic meaning. Quantiles include inactive zeros for prevalence; conditional magnitude uses active features only. top1pct_mass_share=sum of largest ceil(width*.01) activation sums divided by all activation mass. effective_mass_features=1/sum(feature_mass_share**2). Descriptive concentration is not proof of semantic redundancy, absorption, splitting or polysemanticity.

Qualification table has every frozen target/observed value and signed margin (positive favorable); strict mean/upperCI<5 and L016–32 are not rounded. Independent initseeds and confirmation are NOT RUN. Candidate150 diagnostic only. Runtime intervals subtract saved intermediate evaluator clocks from measured step spans, include checkpoint I/O, exclude firstupdate; candidate windows include loading/hash/evaluation. Campaign CUDApeak NOT RECORDED. Nextstage extrapolation~46.3min plus contention;20%planningheadroom~55.5min, not measured outcome.

Recreate principal figures from these compact numerical files without models/checkpoints/SQLite:

    python -m experiments.training_convergence.convergence_134m_figures --from-summary results/summaries/training_convergence_67m

Outputs: figures/20261211/sprint5b, PDF/SVG/300dpiPNG plus copied plotting data and complete figure manifest. Lines are visual guides between actual observations. Trials maintain distinct colorblind-accessible colors. New analyses do not modify frozen campaign modules/readiness. Original experiments preserved. Normal tracking rules only; no force-add/commit/push.
''')
    print('Prepared',len(list(DEST.iterdir())),'compact files')
if __name__=='__main__':main()
