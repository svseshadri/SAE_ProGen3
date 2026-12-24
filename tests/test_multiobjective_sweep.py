import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import optuna
from optuna.trial import TrialState
import pytest
import torch
from topk_sae.models.screening_sae import ScreeningSAE, _Jump, _CountGate, build_screening_sae
from topk_sae.models.train_topk_sae import TopKSAE
from topk_sae.sweeps.search_protocol import suggest_configuration, validate_configuration, qualify
from topk_sae.sweeps.study_state import atomic_json, create_study, remaining_budget, recover_stale_running, exclusive_study_lock, sqlite_locking_probe
from topk_sae.sweeps.training import atomic_checkpoint


def test_topk_screening_preserves_historical_math():
    torch.manual_seed(42);old=TopKSAE(4,8,2)
    new=ScreeningSAE(4,8,2);new.load_state_dict(old.state_dict(),strict=False)
    x=torch.randn(6,4)
    a,b=old(x),new(x)
    assert torch.equal(a['z'],b['z']) and torch.equal(a['x_hat'],b['x_hat'])


def test_batchtopk_allocates_globally_and_l0_is_measured():
    model=ScreeningSAE(3,3,1,'batchtopk',jump_penalty=.001)
    with torch.no_grad():
        model.encoder.weight.copy_(torch.eye(3));model.encoder.bias.zero_()
    z=model(torch.tensor([[3.,2.,0.],[1.,0.,0.]]))['z']
    assert torch.equal(z,torch.tensor([[3.,2.,0.],[0.,0.,0.]]))
    assert (z[0]>0).sum()==2  # valid subset can differ from configured k=1


def test_jumprelu_forward_and_threshold_surrogate_gradients():
    x=torch.tensor([[.95,1.05,2.]],requires_grad=True)
    threshold=torch.ones(3,requires_grad=True);width=torch.full((3,),.2)
    out=_Jump.apply(x,threshold,width)
    assert torch.equal(out,torch.tensor([[0.,1.05,2.]]))
    out.sum().backward()
    assert torch.equal(x.grad,torch.tensor([[0.,1.,1.]]))
    assert torch.isfinite(threshold.grad).all() and threshold.grad[0]<0 and threshold.grad[1]<0
    threshold.grad=None
    _CountGate.apply(x,threshold,width).sum().backward()
    assert threshold.grad[0]<0 and threshold.grad[1]<0


@pytest.mark.parametrize('architecture',['topk','batchtopk','jumprelu'])
def test_architecture_gradients_and_checkpoint_roundtrip(tmp_path,architecture):
    torch.manual_seed(42);model=ScreeningSAE(4,16,3,architecture)
    x=torch.randn(12,4);model.calibrate_from_training(x)
    output=model(x);loss=(output['x_hat']-x).square().mean()+output['regularizer'];loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    config={'d_in':4,'d_sae':16,'k':3,'architecture':architecture}
    atomic_checkpoint(tmp_path/'model.pt',{'config':config,'state':model.state_dict()})
    checkpoint=torch.load(tmp_path/'model.pt',weights_only=False)
    loaded=build_screening_sae(checkpoint['config']);loaded.load_state_dict(checkpoint['state'])
    assert torch.allclose(model(x)['x_hat'],loaded(x)['x_hat'],atol=1e-6)


def test_conditional_search_space_and_exact_budget():
    study=optuna.create_study(directions=['minimize','minimize'],sampler=optuna.samplers.NSGAIISampler(seed=42))
    for architecture in ['topk','batchtopk','jumprelu']:
        study.enqueue_trial({'architecture':architecture,'weight_decay_enabled':False})
        trial=study.ask();config=suggest_configuration(trial)
        validate_configuration(config,4194304)
        assert config['weight_decay']==0 and 'weight_decay' not in trial.params
        assert ('jump_penalty' in config)==(architecture=='jumprelu')
        study.tell(trial,[10.,float(config['k'])])
    with pytest.raises(ValueError):validate_configuration(config,1000)


def test_storage_terminal_budget_waiting_and_recovery(tmp_path):
    study=create_study(tmp_path,'test')
    trial=study.ask();study.tell(trial,[1.,2.])
    failed=study.ask();study.tell(failed,state=TrialState.FAIL)
    pruned=study.ask();study.tell(pruned,state=TrialState.PRUNED)
    stale=study.ask()
    study.enqueue_trial({'architecture':'topk'})
    assert remaining_budget(study,5)==2
    with pytest.raises(RuntimeError):recover_stale_running(study,False)
    recovered=recover_stale_running(study,True)
    assert recovered==[stale.number] and remaining_budget(study,5)==1
    loaded=create_study(tmp_path,'test')
    assert len(loaded.trials)==5 and loaded.trials[-1].state==TrialState.WAITING
    assert loaded.metric_names==['relative_delta_nll_pct','mean_l0']
    with pytest.raises(RuntimeError):remaining_budget(loaded,3)


def test_sqlite_writer_lock_and_study_process_lock(tmp_path):
    assert sqlite_locking_probe(tmp_path)['conflicting_writer_blocked']
    with exclusive_study_lock(tmp_path):
        code='from topk_sae.sweeps.study_state import exclusive_study_lock\nwith exclusive_study_lock(__import__("sys").argv[1]): pass'
        result=subprocess.run([sys.executable,'-c',code,str(tmp_path)],capture_output=True,text=True)
        assert result.returncode!=0 and 'live writer' in result.stderr
    with exclusive_study_lock(tmp_path):pass


def test_atomic_status_and_qualification(tmp_path):
    path=tmp_path/'status.json';atomic_json(path,{'state':'RUNNING'});atomic_json(path,{'state':'COMPLETE'})
    assert json.loads(path.read_text())['state']=='COMPLETE'
    assert not list(tmp_path.glob('*.tmp'))
    metrics={key:1. for key in ['relative_delta_nll_pct','mean_l0','nmse','mse','explained_variance',
         'kl_base_to_patched','top1_agreement','topk_set_overlap','training_dictionary_utilization']}
    metrics.update(training_dead_feature_fraction=0.,activation_density=.01,tokens_processed=4096,
                   hook_equivalence_pass=True,identity_max_abs_logit_difference=0.,backbone_preserved=True)
    assert qualify(metrics,4096)['below_original_5pct_target']
    metrics['training_dictionary_utilization']=.01
    assert not qualify(metrics,4096)['qualified']
    metrics['relative_delta_nll_pct']=float('nan')
    assert not qualify(metrics,4096)['qualified']


def test_exports_preserve_failure_pareto_and_explicit_zero_decay(tmp_path):
    from topk_sae.sweeps.exports import export_study
    study=create_study(tmp_path,'exports')
    for values in [[2.,10.],[3.,20.],[4.,5.]]:
        trial=study.ask();trial.set_user_attr('configuration',{'weight_decay':0.,'architecture':'topk'})
        study.tell(trial,values)
    failed=study.ask();failed.set_user_attr('failure_reason','controlled');study.tell(failed,state=TrialState.FAIL)
    status=export_study(study,tmp_path,6,'STOPPED')
    import pandas as pd
    frame=pd.read_csv(tmp_path/'trials.csv');front=pd.read_csv(tmp_path/'pareto_front.csv')
    assert set(front.trial_number)=={0,2} and status['remaining_trials']==2
    assert frame.loc[0,'weight_decay']==0 and frame.loc[3,'failure_reason']=='controlled'


def test_training_interruption_keeps_recovery_state(tmp_path):
    from topk_sae.sweeps.training import train_candidate,InterruptedTrial
    data=tmp_path/'data';data.mkdir();rng=np.random.default_rng(42)
    for split in ['train','development']:np.save(data/f'{split}_activations.npy',rng.normal(size=(32,384)).astype('float16'))
    torch.save({'input_mean':torch.zeros(384),'input_std':torch.ones(384)},data/'normalization.pt')
    config={'architecture':'topk','d_in':384,'d_sae':1024,'k':16,'lr':.0003,'weight_decay':0.,'batch_size':1024}
    with pytest.raises(InterruptedTrial):train_candidate(config,8192,data,tmp_path/'trial','cpu','protocol','backbone',stop_requested=lambda:True)
    checkpoint=torch.load(tmp_path/'trial/recovery.pt',weights_only=False)
    assert checkpoint['tokens_processed']==0 and checkpoint['optimizer_state_dict'] is not None
    assert checkpoint['rng_numpy'] and checkpoint['protocol_hash']=='protocol'


def test_production_readiness_missing_and_configuration_integrity(tmp_path):
    from topk_sae.sweeps.multiobjective import verify_readiness,ProtocolFailure
    with pytest.raises(ProtocolFailure,match='not finalized'):verify_readiness(tmp_path,{'production':True})
    launcher=Path('topk_sae/sweeps/optuna_20261209/launch_sweep.sh').read_text()
    assert 'set -euo pipefail' in launcher and 'exec "$PYTHON"' in launcher
    assert 'pip install' not in launcher and 'CUBLAS_WORKSPACE_CONFIG=:4096:8' in launcher


def test_report_append_receipt_is_idempotent_and_preserves_prefix(tmp_path):
    from topk_sae.sweeps.finalization import append_once
    report=tmp_path/'report.md';report.write_bytes(b'Historical report\n')
    assert append_once(report,'<!-- unique -->','\n<!-- unique -->\nMeasured result\n',tmp_path/'lock')
    assert not append_once(report,'<!-- unique -->','duplicate',tmp_path/'lock')
    assert report.read_bytes().startswith(b'Historical report\n') and 'duplicate' not in report.read_text()


def test_frozen_partition_disjointness_and_hashes():
    import hashlib,pandas as pd
    root=Path('topk_sae/sweeps/optuna_20261209/data')
    if not root.exists():pytest.skip('Local frozen preflight data unavailable')
    manifest=json.loads((root/'data_manifest.json').read_text());cohorts={}
    for name,record in manifest['partitions'].items():
        path=root/f'{name}_cohort.csv';assert hashlib.sha256(path.read_bytes()).hexdigest()==record['cohort_sha256']
        cohorts[name]=pd.read_csv(path)
    for a,first in cohorts.items():
        for b,second in cohorts.items():
            if a>=b:continue
            for column in ['accession','cluster_id','sequence']:assert not set(first[column])&set(second[column])


def test_completion_finalization_report_once(tmp_path,monkeypatch):
    import types
    import topk_sae.sweeps.finalization as module
    monkeypatch.setattr(module,'__file__',str(tmp_path/'topk_sae/sweeps/finalization.py'))
    monkeypatch.setattr(module,'generate_figures',lambda directory:None)
    (tmp_path/'project_reports').mkdir();directory=tmp_path/'study';directory.mkdir();(directory/'manifests').mkdir()
    (directory/'best_configurations.json').write_text('{}')
    from datetime import datetime
    from zoneinfo import ZoneInfo
    date=datetime.now(ZoneInfo('America/New_York'))
    report=tmp_path/'project_reports'/f'PROJECT_UPDATE_{date:%m%d%y}.md';report.write_text('Historical prefix\n')
    study=types.SimpleNamespace(study_name='test',user_attrs={'protocol_hash':'abc'})
    for _ in range(2):module.finalize(directory,{'production':True},study,{'terminal_attempts':100})
    assert report.read_text().startswith('Historical prefix\n')
    assert report.read_text().count('<!-- Optuna completion test abc -->')==1
    assert (directory/'manifests/artifact_manifest.csv').exists()


def test_initialize_exports_frozen_input_manifest(tmp_path):
    import yaml,pandas as pd
    from topk_sae.sweeps.multiobjective import initialize
    if not Path('topk_sae/sweeps/optuna_20261209/data/data_manifest.json').exists():
        pytest.skip('Local frozen preflight data unavailable')
    config=yaml.safe_load(Path('topk_sae/sweeps/optuna_20261209/sweep_config.yaml').read_text())
    config.update(production=False,total_trials=2,study_name='isolated_init_test')
    (tmp_path/'sweep_config.yaml').write_text(yaml.safe_dump(config))
    initialize(tmp_path)
    inputs=pd.read_csv(tmp_path/'manifests/input_manifest.csv')
    assert len(inputs)==8 and not inputs.path.str.contains('final_activations').any()
    assert json.loads((tmp_path/'status.json').read_text())['terminal_attempts']==0
