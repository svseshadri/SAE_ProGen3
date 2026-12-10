"""Full reconstruction evaluated against fresh same-process paired baselines."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from analysis.autoregressive_metrics import clm_residue_mask
from analysis.fidelity_metrics import behavior_metrics, representation_metrics
from analysis.numerical_reproducibility import backbone_fingerprint
from analysis.representation_validation import capture_boundaries, audit_boundaries, compare_tensors
from scripts.evaluate_reconstruction import (ProGen3BatchPreparer, ProGen3ForCausalLM,
    get_hidden_state_by_index, forward_with_replaced_hidden_index)


class ProtocolFailure(RuntimeError):
    """Fatal shared evaluation error; continuing could invalidate the study."""


class CandidateNumerics(RuntimeError):
    """Trial-specific nonfinite/unstable candidate behavior."""


class EvaluationContext:
    def __init__(self,data_directory,device='cuda:0',cohort='validation',rich_metrics=False):
        self.data_directory=Path(data_directory);self.device=device;self.cohort_name=cohort;self.rich_metrics=rich_metrics;self.last_diagnostics={}
        self.cohort=pd.read_csv(self.data_directory/f'{cohort}_cohort.csv')
        self.model=ProGen3ForCausalLM.from_pretrained('Profluent-Bio/progen3-112m',
            revision='006a4f9bde532c0813d7b7d52838b24f9f3adfb1',local_files_only=True,
            torch_dtype=torch.bfloat16).to(device).eval().requires_grad_(False)
        self.preparer=ProGen3BatchPreparer();self.fingerprint=backbone_fingerprint(self.model)
        self.tokenizer_fingerprint=hashlib.sha256(self.preparer.tokenizer.to_str().encode()).hexdigest()
        self.preflight=self.verify_protocol()

    def batch(self,sequence):
        return self.preparer.get_batch_kwargs([sequence],device=torch.device(self.device),reverse=False)

    @torch.inference_mode()
    def verify_protocol(self):
        raw_by_split={};comparisons=[];boundaries=[]
        for index,row in self.cohort.iterrows():
            batch=self.batch(row.sequence)
            if index==0:
                with capture_boundaries(self.model) as observed:
                    outputs=self.model(**batch,return_dict=True,output_hidden_states=True,use_cache=False)
                boundaries=audit_boundaries(self.model,outputs,observed,6)
                if not all(r['passed'] for r in boundaries):raise ProtocolFailure('Live hidden-index hook equivalence failed')
            else:outputs=self.model(**batch,return_dict=True,output_hidden_states=True,use_cache=False)
            h=get_hidden_state_by_index(outputs,6)
            identity=forward_with_replaced_hidden_index(self.model,batch,6,h)
            if float((identity.float()-outputs.logits.float()).abs().max())>1e-6:
                raise ProtocolFailure('Same-run identity failed during startup')
            split=row.source_split
            if split not in raw_by_split:
                raw=torch.load(f'data/embeddings/s1a70_{split}_layer6_raw.pt',map_location='cpu',mmap=True,weights_only=False)
                raw_by_split[split]=(raw,np.r_[0,np.cumsum(raw['lengths'].numpy())])
            raw,offsets=raw_by_split[split];sid=int(row.source_sequence_id);a,b=offsets[sid:sid+2]
            metric=compare_tensors(h,raw['activations'][a:b].to(self.device).unsqueeze(0))
            if metric['relative_l2_error']>.01 or metric['mean_cosine']<.999:raise ProtocolFailure('Cache/live activation mismatch')
            comparisons.append({'source_sequence_id':sid,**metric})
        if backbone_fingerprint(self.model)!=self.fingerprint:raise ProtocolFailure('Backbone changed in protocol check')
        return {'hook_equivalence_pass':True,'identity_max_abs_logit_difference':0.,'cache_comparisons':comparisons,
                'boundaries':boundaries,'backbone_fingerprint':self.fingerprint,'tokenizer_fingerprint':self.tokenizer_fingerprint,
                'paired_protocol':'fresh same-process unmodified baseline per candidate and protein; no cross-process logits'}

    @torch.inference_mode()
    def evaluate(self,sae,input_mean,input_std):
        start=time.perf_counter();sae.eval();rows=[];firing=torch.zeros(sae.d_sae,device=self.device,dtype=torch.long)
        l0_sum=0.;valid_tokens=0;max_identity=0.;baseline_seconds=0.;replacement_seconds=0.
        l0_values=[];error_values=[];activation_sum=0.;bias_sum=torch.zeros(384,device=self.device,dtype=torch.float64)
        for _,row in self.cohort.iterrows():
            batch=self.batch(row.sequence)
            torch.cuda.synchronize();forward_start=time.perf_counter()
            outputs=self.model(**batch,return_dict=True,output_hidden_states=True,use_cache=False)
            torch.cuda.synchronize();baseline_seconds+=time.perf_counter()-forward_start
            hidden=get_hidden_state_by_index(outputs,6)
            identity=forward_with_replaced_hidden_index(self.model,batch,6,hidden)
            difference=float((outputs.logits.float()-identity.float()).abs().max());max_identity=max(max_identity,difference)
            if difference>1e-6:raise ProtocolFailure('Exact paired identity failed; refusing to continue candidates')
            mask=clm_residue_mask(torch.arange(hidden.shape[1],device=self.device)[None],len(row.sequence))
            torch.cuda.synchronize();replacement_start=time.perf_counter()
            x=(hidden.float()-input_mean)/input_std
            encoded=sae(x.reshape(-1,384))
            h_hat=(encoded['x_hat'].reshape_as(hidden)*input_std+input_mean)
            if not torch.isfinite(h_hat).all():raise CandidateNumerics('Nonfinite full SAE reconstruction')
            patched=forward_with_replaced_hidden_index(self.model,batch,6,h_hat)
            torch.cuda.synchronize();replacement_seconds+=time.perf_counter()-replacement_start
            behavior,_=behavior_metrics(outputs.logits,patched,batch['labels'],mask)
            representation,token_representation=representation_metrics(hidden,h_hat.to(hidden.dtype),mask)
            z=encoded['z'][mask.reshape(-1)];active=z>0
            firing+=active.sum(0);l0_sum+=float(active.sum());valid_tokens+=len(z)
            if self.rich_metrics:
                l0_values.append(active.sum(-1).cpu().numpy());activation_sum+=float(z.sum())
                error_values.append(token_representation['relative_error_norm'])
                bias_sum+=(h_hat.to(hidden.dtype)[mask].float()-hidden[mask].float()).double().sum(0)
                representation['reconstruction_norm_ratio']=float(h_hat.to(hidden.dtype)[mask].float().norm(dim=-1).mean()/hidden[mask].float().norm(dim=-1).mean())
            rows.append({'source_sequence_id':int(row.source_sequence_id),'accession':row.accession,'cluster_id':row.cluster_id,
                         'mean_l0':float(active.sum(-1).float().mean()),**behavior,**representation})
        dataframe=pd.DataFrame(rows)
        numeric=['base_nll','patched_nll','delta_nll','mse','nmse','explained_variance','reconstruction_cosine',
                 'kl_base_to_patched','top1_agreement','topk_set_overlap','entropy_difference']
        metrics={key:float(dataframe[key].mean()) for key in numeric}
        rng=np.random.default_rng(42)
        bootstrap=dataframe.relative_nll_degradation_pct.to_numpy()[rng.integers(len(dataframe),size=(2000,len(dataframe)))].mean(1)
        metrics.update(absolute_delta_nll=float(dataframe.delta_nll.abs().mean()),
            relative_delta_nll_ci_low=float(np.quantile(bootstrap,.025)),relative_delta_nll_ci_high=float(np.quantile(bootstrap,.975)),
            uncertainty_scope='sequence bootstrap; one sequence per homology cluster; exploratory selected-screening uncertainty',
            baseline_forward_seconds=baseline_seconds,reconstruction_forward_seconds=replacement_seconds,
            reconstruction_inference_overhead_seconds=replacement_seconds-baseline_seconds,
            relative_delta_nll_pct=float(dataframe.relative_nll_degradation_pct.mean()),
            mean_l0=l0_sum/valid_tokens,activation_density=l0_sum/valid_tokens/sae.d_sae,
            validation_dictionary_utilization=float((firing>0).float().mean()),
            validation_unobserved_feature_fraction=float((firing==0).float().mean()),
            n_sequences=len(dataframe),n_clusters=int(dataframe.cluster_id.nunique()),n_valid_residue_tokens=valid_tokens,
            identity_max_abs_logit_difference=max_identity,hook_equivalence_pass=True,
            validation_wall_seconds=time.perf_counter()-start,
            backbone_preserved=backbone_fingerprint(self.model)==self.fingerprint)
        if self.rich_metrics:
            weights=dataframe.n_target_residues.to_numpy();total=int(weights.sum())
            metrics.update(token_weighted_base_nll=float(np.average(dataframe.base_nll,weights=weights)),
                token_weighted_patched_nll=float(np.average(dataframe.patched_nll,weights=weights)),
                token_weighted_kl=float(np.average(dataframe.kl_base_to_patched,weights=weights)),
                relative_of_sequence_aggregate_nll_pct=float(100*(dataframe.patched_nll.mean()-dataframe.base_nll.mean())/dataframe.base_nll.mean()),
                mean_l1_activation=activation_sum/valid_tokens,conditional_nonzero_activation_magnitude=activation_sum/max(l0_sum,1),
                high_frequency_validation_latent_fraction=float((firing/valid_tokens>=.1).float().mean()),
                reconstruction_bias_l2=float((bias_sum/valid_tokens).norm()),
                relative_error_l2=float(dataframe.relative_error_l2.mean()),reconstruction_norm_ratio=float(dataframe.reconstruction_norm_ratio.mean()))
            for label,value in zip(['min','p05','median','p95','max'],np.quantile(np.concatenate(l0_values),[0,.05,.5,.95,1])):metrics['l0_'+label]=float(value)
            for label,value in zip(['p05','median','p95'],np.quantile(np.concatenate(error_values),[.05,.5,.95])):metrics['relative_error_'+label]=float(value)
            kl_bootstrap=dataframe.kl_base_to_patched.to_numpy()[rng.integers(len(dataframe),size=(2000,len(dataframe)))].mean(1)
            metrics['kl_ci_low'],metrics['kl_ci_high']=[float(v) for v in np.quantile(kl_bootstrap,[.025,.975])]
            metrics['worst_sequence_relative_nll_pct']=float(dataframe.relative_nll_degradation_pct.max())
            metrics['worst_sequence_kl']=float(dataframe.kl_base_to_patched.max())
            dec=torch.nn.functional.normalize(sae.decoder.weight.float(),dim=0)
            chosen=torch.linspace(0,sae.d_sae-1,min(128,sae.d_sae),device=self.device).long()
            similarity=dec[:,chosen].T@dec;similarity[torch.arange(len(chosen),device=self.device),chosen]=-float('inf')
            metrics['sampled_decoder_nearest_cosine_median']=float(similarity.max(-1).values.median())
            metrics['decoder_similarity_scope']='128 evenly indexed query directions vs all directions; geometry only'
            self.last_diagnostics={'feature_prevalence_validation':(firing/valid_tokens).cpu().numpy(),'validation_firing_counts':firing.cpu().numpy(),
                'token_l0':np.concatenate(l0_values),'token_relative_reconstruction_error':np.concatenate(error_values),
                'encoder_direction_norms':sae.encoder.weight.norm(dim=1).cpu().numpy(),'decoder_direction_norms':sae.decoder.weight.norm(dim=0).cpu().numpy()}
        if not metrics['backbone_preserved']:raise ProtocolFailure('Frozen backbone fingerprint changed')
        if not all(np.isfinite(metrics[key]) for key in numeric+['relative_delta_nll_pct','mean_l0']):
            raise CandidateNumerics('Invalid behavioral objective or additional metrics')
        return metrics,dataframe
