"""Seed-level descriptive statistics and explicit dictionary state accounting."""
import numpy as np
from analysis.statistics.convergence_statistics import paired_bootstrap,paired_sequences

def seed_summary(values):
    a=np.asarray(values,dtype=float)
    if a.ndim!=1 or len(a)<2 or not np.isfinite(a).all():raise ValueError('At least two finite seed values required')
    return dict(n_seeds=len(a),mean=float(a.mean()),sd=float(a.std(ddof=1)),median=float(np.median(a)),minimum=float(a.min()),maximum=float(a.max()),range=float(np.ptp(a)))

def validate_schedule(tokens,expected):
    if list(tokens)!=list(expected) or len(set(tokens))!=len(expected):raise ValueError('Missing/duplicate milestone')

def recovery_summary(counts,tokens):
    a=np.asarray(counts)
    if a.ndim!=2 or len(a)!=len(tokens) or not np.isfinite(a).all() or (a<0).any():raise ValueError('Invalid snapshot counts')
    states=np.where(a==0,0,np.where(a<10,1,2));util=(a>0).mean(1);idx=int(np.argmin(util));r=(a[2]==0)&(a[-1]>0)
    return {'initial_utilization':util[0],'minimum_measured_utilization':util[idx],'minimum_tokens':tokens[idx],'loss_to_minimum':util[0]-util[idx],'recovery_from_minimum':util[-1]-util[idx],'final_utilization':util[-1],'gross_reactivated67_final':int(r.sum()),'net_active_change67_final':int((a[-1]>0).sum()-(a[2]>0).sum()),'recovered_supported':int((r&(a[-1]>=10)).sum()),'recovered_supported_fraction':float((a[-1,r]>=10).mean()) if r.any() else np.nan,'persistent_inactive':int((a==0).all(0).sum()),'persistent_supported':int((a>=10).all(0).sum()),'repeated_state_changes':int(((states[1:]!=states[:-1]).sum(0)>=2).sum()),'newly_supported_first_final':int(((a[0]<10)&(a[-1]>=10)).sum()),'losing_support_first_final':int(((a[0]>=10)&(a[-1]<10)).sum())}

def conditional_seed_mean_bootstrap(array,clusters):
    a=np.asarray(array,dtype=float)
    if a.ndim!=2 or a.shape[0]!=len(clusters):raise ValueError('Protein by seed matrix required')
    return paired_bootstrap(a.mean(1),clusters)

def activation_mass_summary(mass):
    a=np.asarray(mass,dtype=float)
    if a.ndim!=1 or not np.isfinite(a).all() or (a<0).any() or a.sum()<=0:raise ValueError('Invalid activation mass')
    share=a/a.sum();ordered=np.sort(share)[::-1]
    return {'top1pct_mass_share':ordered[:max(1,int(np.ceil(.01*len(a))))].sum(),'top5pct_mass_share':ordered[:max(1,int(np.ceil(.05*len(a))))].sum(),'effective_mass_features':1/(share**2).sum()}
