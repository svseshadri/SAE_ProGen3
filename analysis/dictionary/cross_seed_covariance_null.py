"""Exploratory shared-coordinate moment-matched null, after primary matching."""
import os,json,time,itertools
import numpy as np
import pandas as pd
import torch
from analysis.dictionary.dictionary_correspondence import unit_directions,nearest_directions,reciprocal
from experiments.independent_replication.replication_analysis import OUT,SUMMARY,TOKENS,checkpoint
from topk_sae.sweeps.hardware import check_gpu
from topk_sae.sweeps.study_state import atomic_json

def moment_matched_dictionary(x,seed):
    x=unit_directions(x).cpu().double();mean=x.mean(0);center=x-mean;cov=center.T@center/len(x);e,v=torch.linalg.eigh(cov);factor=v*e.clamp_min(0).sqrt()[None,:];assert torch.allclose(factor@factor.T,cov,atol=1e-8,rtol=1e-6)
    gen=torch.Generator().manual_seed(seed);raw=torch.randn(x.shape,generator=gen,dtype=torch.float64)@factor.T+mean
    return raw.float()

def main():
    hardware=check_gpu('7',authorized_uuid=os.environ['CUDA_VISIBLE_DEVICES']);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True);start=time.perf_counter();rows=[];qrows=[]
    for n in [140,40]:
        for a,b in itertools.combinations([42,43,44],2):
            matrices=[]
            for s in [a,b]:
                p=torch.load(checkpoint(n,s,TOKENS[-1]),map_location='cpu',mmap=True,weights_only=False);matrices.append(moment_matched_dictionary(p['model_state_dict']['decoder.weight'].T,42+n*100+s).cuda())
            vals,ids=nearest_directions(*matrices);rev,rids=nearest_directions(*matrices[::-1])
            for direction,v,i,back in [('forward',vals,ids,rids),('reverse',rev,rids,ids)]:
                row=dict(trial=n,seed_a=a,seed_b=b,kind='EXPLORATORY_coordinate_moment_matched',direction=direction,n_queries=len(i),mean_cosine=v[:,0].mean(),median_cosine=np.median(v[:,0]),reciprocal_fraction=reciprocal(i[:,0],back[:,0]).mean(),median_gap=np.median(v[:,0]-v[:,1]),ambiguity_fraction_gap_lt02=((v[:,0]-v[:,1])<.02).mean(),target_coverage=len(np.unique(i[:,0]))/len(i),seconds=time.perf_counter()-start)
                for t in [.8,.9,.95]:row[f'fraction_ge{t}']=(v[:,0]>=t).mean()
                rows.append(row)
                for q in np.linspace(0,1,101):qrows.append(dict(trial=n,seed_a=a,seed_b=b,kind=row['kind'],direction=direction,quantile=q,cosine=np.quantile(v[:,0],q),gap=np.quantile(v[:,0]-v[:,1],q)))
            if time.perf_counter()-start>180:raise RuntimeError('Exploratory180s cap')
    for name,items in [('cross_seed_geometry_summary',rows),('cross_seed_geometry_quantiles',qrows)]:
        old=pd.read_csv(SUMMARY/(name+'.csv'));old=old[~old.kind.str.startswith('EXPLORATORY')];pd.concat([old,pd.DataFrame(items)],ignore_index=True).to_csv(SUMMARY/(name+'.csv'),index=False)
    atomic_json(OUT/'cross_seed_geometry/covariance_null_result.json',{'status':'COMPLETE_EXPLORATORY','hardware':hardware,'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'factor_covariance_reconstruction_validated':True,'interpretation':'Gaussian draws match empiricalpre-normalization directionmean/covariance insharedcoordinates; renormalization changes moments; doesnotpreserve exacthigher-ordergeometry orsemantics','seed':'42+100trial+seedlabel, fixedallpairs','primary_results_preserved':True})
if __name__=='__main__':main()
