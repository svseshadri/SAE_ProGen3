"""Actual short nohup/SIGTERM/resume smoke and cross-process SAE-state comparison."""
from pathlib import Path
import copy,json,os,signal,subprocess,time,gc
import torch
from topk_sae.sweeps.continuation import RestorableTrainer,maximum_state_difference
from topk_sae.dataset.indexed_cache import IndexedActivationCache
from topk_sae.sweeps.study_state import atomic_json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/20261211/sprint5/continuation_validation/launcher_smoke';DATA=ROOT/'results/20261210/sprint4/data'

def main():
    OUT.mkdir(exist_ok=True)
    base=['nohup','bash',str(ROOT/'scripts/launch_sprint5_convergence.sh'),'--gpu','7','--experiment-dir',str(OUT)]
    def launch(extra):
        log=(OUT/'campaign.log').open('a');p=subprocess.Popen(base+extra,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close();(OUT/'campaign.pid').write_text(str(p.pid)+'\n');return p
    existing=json.loads((OUT/'status.json').read_text()) if (OUT/'status.json').exists() else {}
    if existing.get('process_status')=='STOPPED':
        first_tokens=existing['tokens_processed']
    else:
        first=launch(['--smoke-steps','256']);deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            if first.poll() is not None:raise RuntimeError('Smoke ended before stop point')
            if (OUT/'status.json').exists():
                status=json.loads((OUT/'status.json').read_text())
                if status.get('PID')==first.pid and status.get('process_status')=='RUNNING':break
            time.sleep(.1)
        else:raise RuntimeError('No training progress')
        first.send_signal(signal.SIGTERM);assert first.wait(timeout=90)==0
        stopped=json.loads((OUT/'status.json').read_text());assert stopped['process_status']=='STOPPED'
        first_tokens=stopped['tokens_processed']
    # NVIDIA utilization is a moving window and may remain elevated after our exited process.
    # Keep the strict shared eligibility rule unchanged; wait for actual idle eligibility.
    from topk_sae.sweeps.hardware import check_gpu
    deadline=time.monotonic()+45
    while True:
        try:check_gpu('7',authorized_uuid='GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c');break
        except RuntimeError:
            if time.monotonic()>=deadline:raise
            time.sleep(.5)
    second=launch(['--smoke-steps','2','--smoke-evaluate']);assert second.wait(timeout=120)==0
    actual=torch.load(OUT/'trial_0140/latest.pt',map_location='cpu',weights_only=False);assert actual['tokens_processed']==first_tokens+8192
    assert json.loads((OUT/'status.json').read_text())['process_status']=='SMOKE_COMPLETE'
    # No backbone loaded here: compare training state, separately from bf16 model repeatability.
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
    raw=IndexedActivationCache(DATA/'train_index.csv');source=ROOT/'topk_sae/sweeps/optuna_20261210_large_corpus/checkpoints/trial_0140.pt'
    reference=RestorableTrainer.restore(torch.load(source,map_location='cpu',weights_only=False),len(raw),'cuda:0')
    steps=(actual['tokens_processed']-33554432)//4096
    for _ in range(steps):reference.advance(raw)
    expected=reference.payload(actual['protocol_hash'],actual['backbone_fingerprint'])
    differences={k:maximum_state_difference(expected[k],actual[k]) for k in ['model_state_dict','optimizer_state_dict','coverage_sampler','training_firing_counts','rng_numpy','rng_python','rng_torch','rng_cuda']}
    assert differences['model_state_dict']<=1e-6 and differences['optimizer_state_dict']<=1e-6,differences
    assert all(differences[k]==0 for k in ['coverage_sampler','training_firing_counts','rng_numpy','rng_python','rng_torch','rng_cuda']),differences
    atomic_json(OUT/'launcher_validation.json',{'status':'PASS','closed_stdin_nohup':True,'actual_PID_matches_status':True,'SIGTERM_status':'STOPPED',
      'resumed_tokens_increment':8192,'actual_additional_steps':steps,'state_differences_vs_uninterrupted_separate_process':differences,
      'parameter_optimizer_tolerance':1e-6,'sampler_counters_RNG_exact':True,'same_device':'GPU7 logicalcuda:0','backbone_cross_process_bitwise_claim':False,
      'long_campaign_launched':False,'smoke_evaluation_completed':True})
    print(json.dumps(json.loads((OUT/'launcher_validation.json').read_text()),indent=2))
if __name__=='__main__':main()
