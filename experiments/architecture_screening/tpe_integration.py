"""Actual isolated constrained-TPE nohup, failure, SIGTERM and stale recovery test."""
from pathlib import Path
import os,json,time,signal,subprocess,yaml
import optuna
from topk_sae.sweeps.multiobjective import initialize
from topk_sae.sweeps.study_state import create_study,atomic_json
ROOT=Path(__file__).resolve().parents[1];PYTHON='/home/svs25/.conda/envs/sae/bin/python'

def main():
    directory=ROOT/'results/20261210/sprint4/tpe_integration';directory.mkdir(exist_ok=True)
    config=yaml.safe_load((ROOT/'topk_sae/sweeps/optuna_20261210_large_corpus/sweep_config.yaml').read_text())
    config.update(production=False,total_trials=8,token_budget=1048576,startup_trials=2,study_name='sprint4_isolated_constrained_tpe',evaluation_cohort='tpe_smoke',injected_failure_trials=[3],
        search_space={'widths':[4096],'target_sparsities':[16,24,32],'batch_sizes':[1024],'lr_min':.0003,'lr_max':.003})
    (directory/'sweep_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    import pandas as pd
    data=Path(config['data_directory']);pd.read_csv(data/'development_cohort.csv').sample(n=8,random_state=42).to_csv(data/'tpe_smoke_cohort.csv',index=False)
    initialize(directory);study=create_study(directory,config['study_name'],42)
    for arch in ['topk','batchtopk','jumprelu']:study.enqueue_trial({'architecture':arch,'k':24,'weight_decay_enabled':False})
    base=['nohup','bash',str(ROOT/'topk_sae/sweeps/optuna_20261210_large_corpus/launch_sweep.sh'),'--gpu','7','--study-dir',str(directory),'--total-trials','8']
    def launch(extra=[]):
        log=(directory/'sweep.log').open('a');p=subprocess.Popen(base+extra,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close();(directory/'sweep.pid').write_text(str(p.pid)+'\n');return p
    first=launch(['--max-attempts-this-run','4']);assert first.wait(timeout=600)==0
    status=json.loads((directory/'status.json').read_text());assert status['completed_trials']==3 and status['failed_trials']==1 and status['remaining_trials']==4
    second=launch();deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        if second.poll() is not None:raise RuntimeError('Premature launcher exit')
        status=json.loads((directory/'status.json').read_text())
        if status['process_id']==second.pid and status.get('current_training_progress',{}).get('tokens_processed',0)>0:break
        time.sleep(.1)
    else:raise RuntimeError('No training heartbeat')
    duplicate=subprocess.run([PYTHON,'-m','topk_sae.sweeps.multiobjective','--study-dir',str(directory),'--gpu','7'],capture_output=True,text=True)
    (directory/'duplicate_writer.log').write_text(duplicate.stdout+duplicate.stderr);assert duplicate.returncode and 'live writer' in duplicate.stderr
    second.send_signal(signal.SIGTERM);assert second.wait(timeout=120)==0
    status=json.loads((directory/'status.json').read_text());assert status['pruned_trials']==1 and status['terminal_attempts']==5,status
    code='from pathlib import Path; import os; from topk_sae.sweeps.study_state import create_study,exclusive_study_lock\np=Path(__import__("sys").argv[1])\nwith exclusive_study_lock(p):\n s=create_study(p,"sprint4_isolated_constrained_tpe",42);s.ask();os._exit(17)'
    dead=subprocess.run([PYTHON,'-c',code,str(directory)],capture_output=True,text=True);assert dead.returncode==17
    third=launch();assert third.wait(timeout=600)==0
    loaded=create_study(directory,config['study_name'],42);states=[t.state.name for t in loaded.trials]
    assert len(states)==8 and states.count('COMPLETE')==5 and states.count('FAIL')==2 and states.count('PRUNED')==1,states
    complete=[t for t in loaded.trials if t.state==optuna.trial.TrialState.COMPLETE]
    assert all(abs(t.values[1]-t.user_attrs['metrics']['kl_base_to_patched'])<1e-12 for t in complete)
    assert all(t.user_attrs['metrics']['tokens_processed']==1048576 for t in complete)
    assert all(all(v<=0 for v in t.user_attrs['sparsity_constraints']) for t in loaded.best_trials)
    assert (directory/'trials/trial_0004/recovery.pt').exists() and (directory/'smoke_completion.json').exists()
    atomic_json(directory/'integration_validation.json',{'passed':True,'states':states,'terminal_attempts':len(states),'production_trials_consumed':0,
      'two_objectives':'NLL/KL, never L0 substituted for KL','constraints_verified':True,'after_startup_TPE_exercised':True,
      'actual_nohup_closed_stdin':True,'SIGTERM_recovery':True,'dead_writer_recovery':True,'duplicate_writer_rejected':True,'exact_pid':True,'figures_generated':(directory/'figure_manifest.csv').exists()})
if __name__=='__main__':main()
