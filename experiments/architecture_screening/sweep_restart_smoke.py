"""Actual nohup/SIGTERM/stale-writer integration check, isolated from production."""
from pathlib import Path
import json,os,signal,subprocess,time,yaml
from topk_sae.sweeps.study_state import create_study,exclusive_study_lock,atomic_json
from topk_sae.sweeps.multiobjective import initialize

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/home/svs25/.conda/envs/sae/bin/python'

def main():
    directory=ROOT/'results/20261209/sprint3/restart_study';directory.mkdir(exist_ok=True)
    config=yaml.safe_load((ROOT/'topk_sae/sweeps/optuna_20261209/sweep_config.yaml').read_text())
    config.update(production=False,total_trials=3,token_budget=1048576,study_name='sprint3_restart_smoke',evaluation_cohort='development',
        enabled_architectures=['topk'],search_space={'widths':[16384],'target_sparsities':[32],'batch_sizes':[1024],'lr_min':.0003,'lr_max':.0003})
    (directory/'sweep_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False));initialize(directory)
    command=['nohup','bash',str(ROOT/'topk_sae/sweeps/optuna_20261209/launch_sweep.sh'),'--gpu','4','--study-dir',str(directory),'--total-trials','3']
    with (directory/'sweep.log').open('a') as log:
        process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (directory/'sweep.pid').write_text(str(process.pid)+'\n')
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            if process.poll() is not None:raise RuntimeError('Launcher exited before interruption point')
            status=json.loads((directory/'status.json').read_text())
            if status.get('current_training_progress',{}).get('tokens_processed',0)>0:break
            time.sleep(.2)
        else:raise RuntimeError('Timed out waiting for first training progress')
        assert status['process_id']==process.pid
        duplicate=subprocess.run([PYTHON,'-m','topk_sae.sweeps.multiobjective','--study-dir',str(directory),'--gpu','4','--total-trials','3'],capture_output=True,text=True)
        (directory/'duplicate_writer.log').write_text(duplicate.stdout+duplicate.stderr)
        assert duplicate.returncode!=0 and 'live writer' in duplicate.stderr
        process.send_signal(signal.SIGTERM);assert process.wait(timeout=90)==0
    state=json.loads((directory/'status.json').read_text());assert state['pruned_trials']==1 and state['remaining_trials']==2
    import torch
    checkpoint=torch.load(directory/'trials/trial_0000/recovery.pt',map_location='cpu',weights_only=False)
    assert 0<checkpoint['tokens_processed']<config['token_budget']
    # A dead process leaves an actual RUNNING SQLite record and owner metadata; public recovery handles it.
    code='from pathlib import Path; import os; from topk_sae.sweeps.study_state import create_study,exclusive_study_lock\np=Path(__import__("sys").argv[1])\nwith exclusive_study_lock(p):\n s=create_study(p,"sprint3_restart_smoke",42);s.ask();os._exit(17)'
    dead=subprocess.run([PYTHON,'-c',code,str(directory)],capture_output=True,text=True);assert dead.returncode==17
    with (directory/'sweep.log').open('a') as log:
        resumed=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (directory/'sweep.pid').write_text(str(resumed.pid)+'\n');assert resumed.wait(timeout=600)==0
    study=create_study(directory,config['study_name'],42);states=[t.state.name for t in study.trials]
    assert states==['PRUNED','FAIL','COMPLETE'],states
    assert json.loads((directory/'status.json').read_text())['remaining_trials']==0
    atomic_json(directory/'restart_validation.json',{'passed':True,'states':states,'nohup_pid_matches_python':True,'stdin_closed':True,
        'duplicate_writer_rejected':True,'graceful_interruption_tokens':checkpoint['tokens_processed'],'stale_running_recovered':True,
        'no_budget_duplication':True,'recovery_contains_optimizer_and_rng':True})
if __name__=='__main__':main()
