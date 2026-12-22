"""Cumulative optimizer-history activity; distinct from final-snapshot coverage."""
import math
import torch

def cumulative_dictionary_metrics(counts,width,reported=None):
    counts=torch.as_tensor(counts)
    if counts.ndim!=1 or counts.shape[0]!=width or width<=0:raise ValueError('Incorrect cumulative dictionary width')
    if not torch.isfinite(counts).all() or (counts<0).any() or (counts!=counts.floor()).any():raise ValueError('Invalid cumulative firing counts')
    utilization=float((counts>0).double().mean());dead=1.-utilization
    result={'training_dictionary_utilization':utilization,'training_dead_feature_fraction':dead}
    if reported is not None:
        for key,value in result.items():
            if key in reported and (not math.isfinite(float(reported[key])) or abs(float(reported[key])-value)>1e-7):raise ValueError('Inconsistent cumulative accounting')
    return result
