"""Bounded fresh-replica closed-stdin SIGTERM/resume validation."""
from pathlib import Path
import json,os,signal,subprocess,time
import torch
from topk_sae.sweeps.continuation import RestorableTrainer,maximum_state_difference
from topk_sae.sweeps.replication import advance_replica
from topk_sae.dataset.indexed_cache import IndexedActivationCache
from topk_sae.sweeps.study_state import atomic_json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/20261213/sprint6a/replication_preparation/launcher_smoke';DATA=ROOT/'results/20261210/sprint4/data'
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    base=['nohup','bash',str(ROOT/'scripts/launch_independent_replication.sh'),'--gpu','7','--experiment-dir',str(OUT)]
    def launch(steps):
        with (OUT/'campaign.log').open('a') as log:p=subprocess.Popen(base+['--smoke-steps',str(steps)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (OUT/'campaign.pid').write_text(str(p.pid)+'\n');return p
    first=launch(64);deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        if first.poll() is not None:raise RuntimeError('Smoke ended before stop')
        if (OUT/'status.json').exists():
            s=json.loads((OUT/'status.json').read_text())
            if s.get('PID')==first.pid and s.get('process_status')=='RUNNING':break
        time.sleep(.05)
    else:raise RuntimeError('No progress')
    first.send_signal(signal.SIGTERM);assert first.wait(timeout=90)==0
    s=json.loads((OUT/'status.json').read_text());assert s['process_status']=='STOPPED';before=s['tokens']
    from topk_sae.sweeps.hardware import check_gpu
    deadline=time.monotonic()+45
    while True:
        try:check_gpu('7',authorized_uuid='GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c');break
        except RuntimeError:
            if time.monotonic()>deadline:raise
            time.sleep(.5)
    second=launch(4);assert second.wait(timeout=120)==0
    actual=torch.load(OUT/'trial0140_seed43/latest.pt',map_location='cpu',weights_only=False)
    assert actual['tokens_processed']==before+16384
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    raw=IndexedActivationCache(DATA/'train_index.csv');dev=IndexedActivationCache(DATA/'development_index.csv')[:4096];norm=torch.load(DATA/'normalization.pt',weights_only=False)
    reference=RestorableTrainer.fresh(actual['config'],raw,norm['input_mean'],norm['input_std'],'cuda:0')
    for _ in range(actual['step']):advance_replica(reference,raw,dev)
    expected=reference.payload(actual['protocol_hash'],actual['backbone_fingerprint'])
    differences={k:maximum_state_difference(expected[k],actual[k]) for k in ['model_state_dict','optimizer_state_dict','coverage_sampler','training_firing_counts','rng_numpy','rng_python','rng_torch','rng_cuda']}
    assert all(v==0 for v in differences.values()),differences
    atomic_json(OUT/'launcher_validation.json',{'status':'PASS','closed_stdin_nohup':True,'SIGTERM_status':'STOPPED','PID_matches_status':True,'resumed_token_increment':16384,'total_smoke_steps':actual['step'],'state_differences':differences,'full_replicas_launched':False,'smoke_evaluation_completed':True,'peak_gpu_memory_bytes':json.loads((OUT/'status.json').read_text())['peak_gpu_memory_bytes']})
    print(json.dumps(differences))
if __name__=='__main__':main()
