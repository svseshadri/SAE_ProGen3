"""Bounded cached benign-panel assessment of frozen geometric matches."""
from pathlib import Path
import json,time,gc,os
import itertools
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from experiments.independent_replication.replication_analysis import DATA,OUT,SUMMARY,TOKENS,checkpoint
from analysis.dictionary.dictionary_correspondence import verify_panel_separation,sparse_activation_pairs
from topk_sae.dataset.indexed_cache import IndexedActivationCache
from topk_sae.models.screening_sae import build_screening_sae
from topk_sae.sweeps.hardware import check_gpu
from topk_sae.sweeps.study_state import atomic_json

def prepare():
    f=pd.read_csv(DATA/'development_index.csv');excluded=pd.read_csv(DATA/'budget_development_cohort.csv').cluster_id;f=f[~f.cluster_id.isin(excluded)].sort_values(['cluster_id','accession']).head(64).copy();assert len(f)==f.cluster_id.nunique()==64;f['role']=['correspondence_development']*32+['heldout_correspondence_assessment']*32;verify_panel_separation(f.iloc[:32].cluster_id,f.iloc[32:].cluster_id);f[['accession','source_sequence_id','cluster_id','residue_count','role']].to_csv(OUT/'protocols/activation_panels.csv',index=False);atomic_json(OUT/'activation_correspondence/resource_preflight.json',{'status':'FROZEN_BEFORE_ASSESSMENT','panel':'protocols/activation_panels.csv','maximum_proteins':64,'maximum_token_chunk':1024,'estimated_gpu_peak':'<2GiB, oneSAE atatime; no backbone','source':'existing tuple6 memmaps; TopK per-tokenencoding, specialpositions2:-2 only, same trainnormalization','normalization':'frozen trainmean/std; model cloned, decoder normalizedonce thenfixed; TopKcoefficients independentofbatchlayout','controls':'development-panel target-prevalence-nearest other feature; excludegeometricNN, deterministiclowestindex tie; noassessmentselection','matching':'geometricNNonly, useallmatches; assessmenteligibility>=10firingsboth and nonzero variance; all unassessable counted','corpus_scope':'64reused internal developmentproteins, disjointclusters betweenroles, no trainingpartition or reserved368 outcomes','time_cap_seconds':600});return f

def controls(counts,match):
    groups={v:np.flatnonzero(counts==v)[:2] for v in np.unique(counts)};values=np.array(sorted(groups));result=[]
    for target in match:
        value=counts[target];pos=np.searchsorted(values,value);near=values[max(0,pos-1):min(len(values),pos+2)];pool=[int(i) for v in near for i in groups[v] if i!=target];result.append(min(pool,key=lambda i:(abs(counts[i]-value),i)))
    return np.array(result)

def main():
    panelpath=OUT/'protocols/activation_panels.csv';f=prepare() if not panelpath.exists() else pd.read_csv(panelpath).merge(pd.read_csv(DATA/'development_index.csv'),on=['accession','source_sequence_id','cluster_id','residue_count'],validate='one_to_one');verify_panel_separation(f.iloc[:32].cluster_id,f.iloc[32:].cluster_id)
    hardware=check_gpu('7',authorized_uuid=os.environ['CUDA_VISIBLE_DEVICES']);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True);start=time.perf_counter();cache=IndexedActivationCache(DATA/'development_index.csv');lookup={r.accession:i for i,r in cache.index.iterrows()};states=[cache.sequence(lookup[r.accession],residues_only=True) for r in f.itertuples()];x=torch.tensor(np.concatenate(states),dtype=torch.float32,device='cuda');boundary=sum(map(len,states[:32]));norm=torch.load(DATA/'normalization.pt',weights_only=False);x=(x-norm['input_mean'].cuda())/norm['input_std'].cuda();matrices={}
    for n,s in itertools.product([140,40],[42,43,44]):
        p=torch.load(checkpoint(n,s,TOKENS[-1]),map_location='cpu',mmap=True,weights_only=False);model=build_screening_sae(p['config']).cuda().eval();model.load_state_dict(p['model_state_dict']);model.normalize_decoder_weights_();model.normalize_decoder=False;parts=[]
        with torch.no_grad():
            for i in range(0,len(x),1024):
                z=model(x[i:i+1024])['z'];assert torch.isfinite(z).all();parts.append(sparse.csr_matrix(z.cpu().numpy()))
        z=sparse.vstack(parts,format='csr');matrices[n,s]=(z[:boundary].tocsr(),z[boundary:].tocsr());sparse.save_npz(OUT/'activation_correspondence'/f'trial{n}_seed{s}_cached_codes.npz',z);del model,p;gc.collect();torch.cuda.empty_cache()
    rows=[];quant=[];bins=[]
    for n in [140,40]:
        for sa,sb in itertools.combinations([42,43,44],2):
            geo=np.load(OUT/'cross_seed_geometry'/f'trial{n}_seed{sa}_to{sb}_actual.npz');match=geo['indices'][:,0];cos=geo['scores'][:,0];dev_a,a=matrices[n,sa];dev_b,b=matrices[n,sb];control=controls(np.asarray((dev_b>0).sum(0)).ravel(),match)
            for kind,idx in [('geometric_match',match),('development_prevalence_control',control)]:
                result=sparse_activation_pairs(a,b[:,idx]);eligible=result['eligible'];raw=pd.DataFrame(result);raw['geometric_cosine']=cos;raw.to_csv(OUT/'activation_correspondence'/f'trial{n}_{sa}_{sb}_{kind}_per_feature.csv',index=False)
                summary=dict(trial=n,seed_a=sa,seed_b=sb,kind=kind,all_matches=len(match),eligible_matches=int(eligible.sum()),unassessable_matches=int((~eligible).sum()),assessment_residues=a.shape[0],development_residues=dev_a.shape[0],geometric_activation_pearson=pd.Series(cos[eligible]).corr(pd.Series(result['pearson'][eligible])) if eligible.sum()>2 else np.nan,geometric_activation_spearman=pd.Series(cos[eligible]).corr(pd.Series(result['pearson'][eligible]),method='spearman') if eligible.sum()>2 else np.nan)
                top=[];ac=a.tocsc();bc=b[:,idx].tocsc()
                for j in np.flatnonzero(eligible):
                    def select(c):
                        lo,hi=c.indptr[j:j+2];return set(c.indices[lo:hi][np.lexsort((c.indices[lo:hi],-c.data[lo:hi]))[:10]])
                    top.append(len(select(ac)&select(bc))/10)
                summary['mean_top10_overlap']=np.mean(top) if top else np.nan
                for key in ['pearson','jaccard','conditional_cosine','cooccurrence']:
                    vals=result[key][eligible];summary[key+'_mean']=np.mean(vals) if len(vals) else np.nan
                    for q in np.linspace(0,1,101):quant.append(dict(trial=n,seed_a=sa,seed_b=sb,kind=kind,metric=key,quantile=q,value=np.quantile(vals,q) if len(vals) else np.nan))
                for half,(lo,hi) in enumerate([(0,a.shape[0]//2),(a.shape[0]//2,a.shape[0])]):
                    h=sparse_activation_pairs(a[lo:hi],b[lo:hi,idx]);summary[f'subset{half}_eligible']=int(h['eligible'].sum());summary[f'subset{half}_mean_pearson']=float(np.nanmean(h['pearson'])) if h['eligible'].any() else np.nan
                rows.append(summary)
                if kind=='geometric_match' and eligible.any():
                    hist,xe,ye=np.histogram2d(cos[eligible],result['pearson'][eligible],bins=20,range=[[0,1],[-1,1]])
                    for i,j in zip(*np.nonzero(hist)):bins.append(dict(trial=n,seed_a=sa,seed_b=sb,cosine_bin_center=(xe[i]+xe[i+1])/2,activation_bin_center=(ye[j]+ye[j+1])/2,n_features=hist[i,j]))
            print('assessment',n,sa,sb,flush=True)
            if time.perf_counter()-start>600:raise RuntimeError('Bounded600s cap exceeded')
    pd.DataFrame(rows).to_csv(SUMMARY/'activation_correspondence_summary.csv',index=False);pd.DataFrame(quant).to_csv(SUMMARY/'activation_correspondence_quantiles.csv',index=False);pd.DataFrame(bins).to_csv(SUMMARY/'geometric_activation_bins.csv',index=False);atomic_json(OUT/'activation_correspondence/validation.json',{'status':'COMPLETE_BOUNDED_INTERNAL_PILOT','hardware':hardware,'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'n_proteins':64,'development_residues':boundary,'assessment_residues':len(x)-boundary,'no_new_backbone_extraction':True,'matching_assessment_clusters_disjoint':True,'matching':'geometryonly, controlssetfromdevelopment','semantic_evidence':'NOT ESTABLISHED','minimum_support':10})
if __name__=='__main__':main()
