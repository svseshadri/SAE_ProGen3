"""Final-snapshot dictionary coverage; optimizer-history firing is a different metric."""
import time
from pathlib import Path
import numpy as np
import torch
from topk_sae.dataset.indexed_cache import IndexedActivationCache

@torch.inference_mode()
def evaluate_final_dictionary(sae,mean,std,data_directory,device='cuda:0'):
    view=IndexedActivationCache(Path(data_directory)/'train_index.csv');sae.eval()
    firing=torch.zeros(sae.d_sae,device=device,dtype=torch.long);magnitude=torch.zeros(sae.d_sae,device=device,dtype=torch.float64)
    start=time.perf_counter();residues=0
    for index in range(len(view.index)):
        x=torch.tensor(view.sequence(index),dtype=torch.float32,device=device);encoded=sae((x-mean)/std)
        # Whole-protein all-CLM inference pooling for BatchTopK; only residues count toward dictionary support.
        z=encoded['z'][2:-2]
        if not torch.isfinite(z).all():
            from topk_sae.sweeps.evaluation import CandidateNumerics
            raise CandidateNumerics('Nonfinite final-snapshot training-corpus dictionary activations')
        active=z>0;firing+=active.sum(0);magnitude+=z.double().sum(0);residues+=len(z)
    if residues!=int(view.index.residue_count.sum()):raise RuntimeError('Final dictionary support mismatch')
    counts=firing.cpu().numpy();sums=magnitude.cpu().numpy()
    metrics={'final_training_corpus_dictionary_utilization':float((counts>0).mean()),
      'final_training_corpus_dead_feature_fraction':float((counts==0).mean()),
      'final_training_corpus_rare_feature_fraction_lt10':float(((counts>0)&(counts<10)).mean()),
      'final_training_corpus_high_prevalence_fraction_ge10pct':float((counts/residues>=.1).mean()),
      'final_training_corpus_residue_tokens':residues,'final_training_corpus_sequences':len(view.index),
      'final_dictionary_evaluation_seconds':time.perf_counter()-start,
      'dictionary_quality_scope':'fixed final parameters on every eligible training residue; pool whole-protein CLM, exclude four specials from firing; separate from cumulative optimizer-history and validation inactivity'}
    return metrics,{'final_training_feature_firing_counts':counts,'final_training_feature_activation_sum':sums}
