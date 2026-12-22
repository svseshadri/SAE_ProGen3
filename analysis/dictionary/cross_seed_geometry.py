"""Resource-bounded exact geometric matching; cached activation assessment separate."""
import os,time,json,itertools,gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from analysis.dictionary.dictionary_correspondence import nearest_directions,reciprocal
from experiments.independent_replication.replication_analysis import OUT,SUMMARY,TOKENS,checkpoint
from topk_sae.sweeps.hardware import check_gpu
from topk_sae.sweeps.study_state import atomic_json

def main():
    out=OUT/'cross_seed_geometry';assert json.loads((OUT/'audit/replication_integrity.json').read_text())['status']=='PASS'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c'
    hardware=check_gpu('7',authorized_uuid=os.environ['CUDA_VISIBLE_DEVICES']);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    estimate={'status':'PREFLIGHT','memory_plan':'two384x32768float32 dictionaries≈101MB plus512x4096tile8.4MB; no32Ksquarematrix; expected<1GiB; timecap600s','runtime_plan':'small exactsubset smoke then six real+12null pair comparisons; no training/backbone','query_chunk':512,'candidate_chunk':4096,'precision':'float32 TF32off','authorization':'Sprint6B bounded dictionary computation on previously authorized idleGPU7'};atomic_json(out/'resource_preflight.json',estimate)
    a=torch.eye(12,device='cuda');p=torch.tensor([5,2,10,0,7,6,8,1,4,3,9,11],device='cuda');v,i=nearest_directions(a,a[p],4,5);assert np.array_equal(p.cpu().numpy()[i[:,0]],np.arange(12));assert np.allclose(v[:,0],1)
    start=time.perf_counter();summary=[];quantiles=[];rng=np.random.default_rng(42)
    for n in [140,40]:
        for sa,sb in itertools.combinations([42,43,44],2):
            matrices=[]
            for seed in [sa,sb]:
                m=torch.load(checkpoint(n,seed,TOKENS[-1]),map_location='cpu',mmap=True,weights_only=False)['model_state_dict'];matrices.append(m['decoder.weight'].T.contiguous().cuda())
            original_a,original_b=matrices;w=len(original_a);d=original_a.shape[1];assert d==384 and original_a.shape==original_b.shape
            for kind in ['actual','isotropic_width_matched','rotated_target_Gram_preserved']:
                begin=time.perf_counter()
                if kind=='actual':a,b=original_a,original_b
                elif kind=='isotropic_width_matched':a=torch.tensor(rng.standard_normal((w,d)).astype('float32'),device='cuda');b=torch.tensor(rng.standard_normal((w,d)).astype('float32'),device='cuda')
                else:
                    q,r=np.linalg.qr(rng.standard_normal((d,d)));q=q*np.sign(np.diag(r))[None,:];a=original_a;b=original_b@torch.tensor(q.astype('float32'),device='cuda')
                vals,idx=nearest_directions(a,b);rev,ridx=nearest_directions(b,a)
                if kind=='actual':
                    # Exact deterministic subset compared to a full candidate product.
                    subset=torch.nn.functional.normalize(a[:32],dim=1)@torch.nn.functional.normalize(b,dim=1).T
                    assert np.allclose(vals[:32,0],subset.max(1).values.cpu().numpy(),atol=2e-6)
                    np.savez_compressed(out/f'trial{n}_seed{sa}_to{sb}_actual.npz',scores=vals,indices=idx,reverse_scores=rev,reverse_indices=ridx)
                for direction,v,i,back in [('forward',vals,idx,ridx),('reverse',rev,ridx,idx)]:
                    rec=reciprocal(i[:,0],back[:,0]);gap=v[:,0]-v[:,1];row=dict(trial=n,seed_a=sa,seed_b=sb,kind=kind,direction=direction,n_queries=w,mean_cosine=v[:,0].mean(),median_cosine=np.median(v[:,0]),reciprocal_fraction=rec.mean(),median_gap=np.median(gap),ambiguity_fraction_gap_lt02=(gap<.02).mean(),target_coverage=len(np.unique(i[:,0]))/w,seconds=time.perf_counter()-begin)
                    for threshold in [.8,.9,.95]:row[f'fraction_ge{threshold}']=(v[:,0]>=threshold).mean()
                    summary.append(row)
                    for q in np.linspace(0,1,101):quantiles.append(dict(trial=n,seed_a=sa,seed_b=sb,kind=kind,direction=direction,quantile=q,cosine=np.quantile(v[:,0],q),gap=np.quantile(gap,q)))
                print(n,sa,sb,kind,time.perf_counter()-begin,flush=True)
                if time.perf_counter()-start>600:raise RuntimeError('Prespecified600s resource cap')
                del a,b;torch.cuda.empty_cache()
            del matrices,original_a,original_b;gc.collect();torch.cuda.empty_cache()
    pd.DataFrame(summary).to_csv(SUMMARY/'cross_seed_geometry_summary.csv',index=False);pd.DataFrame(quantiles).to_csv(SUMMARY/'cross_seed_geometry_quantiles.csv',index=False);atomic_json(out/'validation.json',{'status':'COMPLETE','hardware':hardware,'smoke_permuted_identity_pass':True,'exact_subset_validation':True,'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'no_training':True,'precision':'FP32,TF32off','ties':'lowest candidate index','secondary_cross_configuration':'PREPARED_NOT_RUN; unequalwidth interface validated synthetically','semantics':'NOT ESTABLISHED'})
if __name__=='__main__':main()
