# Independent initialization replication and cross-seed dictionary characterization

This is the single canonical compact Sprint 6B summary. Original checkpoint/metric artifacts remain under `results/20261213/independent_replications/`; seed 42 remains the historical locked reference, not a newly selected best seed. Exact paths/hashes/configurations and original source fingerprints are in `replicated_reference_manifest.json`. No weights or raw activation matrices are distributed here.

Four fresh replicas completed268435456tokens each. All28milestones reconcile; technical qualification is repaired from original cumulative firing tensors, not by substituting final-snapshot inactivity. No numerical measurements were changed or training rerun. Allsixprimarymodels remain outside productionqualification.

Primary estimand: mean over256proteins/256recordedclusters/67783residue targets of relativeNLLdegradation(%). KL direction=native||reconstructed, nats/residue. Seedmeans/SD(ddof1)/ranges summarize3testedinitializations atfixeddataorder42; bootstrap2000draws seed 42 resamples wholeproteinclusters retaining all comparedmodeloutcomes. Conditional mean-over-seedCI isnotinitialization-populationuncertainty. Nativebaseline sensitivity tables preserve measured numerical drift.

Dictionarystates:inactive0,rare1–9,supported>=10. Grossreactivation derivesfromsavedfeaturecounts. Effectiveactivationmass=1/sum(p²), preservinghistoricalinverse-Simpsondefinition. Samefeatureindices trackonlyonecontinuedinitialization.

Cross-seedgeometry: exactsignedcosine, 512query/4096candidatechunks,FP32/TF32off, lowestcandidateindex tie, sixwithin-configurationpairs. Isotropicandrotated-targetGram-preservingnulls wereprespecified. Additionalcoordinate-moment-matchedGaussian null is explicitly exploratory afterprimaryoutcomes; allresultsretained. Oppositedirections arenotequivalent fornonnegativecoefficients.

Activationpilot:32correspondence-development/32assessmentcluster-disjointproteins fromexistingbenigndevelopmentcache;8502/8471residues. Geometryselectsmatches independentlyofactivity. Developmentprevalencecontrols arefixedbeforeassessment. Bothfeaturesneed>=10assessmentfirings/nonzerovariance. Reportallunassessablematches andcommon-eligiblecontrolcomparisons. These internalpanels werehistoricallyreused; noexternalsemanticconfirmation. Rawper-featurearrays/codesremainlocal.

Reproduceall6focusedPDF+300dpiPNGfiguresfromrepositoryroot:

    python -m analysis.sprint6b_figures

No duplicateplot-datadirectory. Figure3 additionallyuseshistoricalSprint 6A dense150summary. Numericfilesarecanonicalinputs, notdashboardvalues. Original15-figureSprint 6A suite andallnegativehistoricalfindingsremainunchanged. See datedreport forcommands,limitations,failedimplementationchecks,resourceuse andnextgates.
