import copy,json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from analysis.dictionary.pareto import nondominated_mask,population_front
from topk_sae.sweeps.continuation import RestorableTrainer,maximum_state_difference,validate_payload,preserve_rng


def test_pareto_duplicates_ties_nonfinite_and_population_filter():
    f=pd.DataFrame({'nll':[1.,2.,2.,3.,float('nan'),1.],'kl':[1.,2.,2.,.5,.1,1.], 'qualified':[False,True,True,True,True,False],'feasible':[True,True,True,True,True,True]})
    full=population_front(f,['nll','kl']);filtered_after=full[full.qualified]
    correct=population_front(f,['nll','kl'],f.qualified)
    assert set(filtered_after.index)=={3} and set(correct.index)=={1,2,3}
    assert set(full.index)=={0,3,5}  # equal-valued duplicates both retained
    assert not nondominated_mask(np.empty((0,2))).any()


@pytest.mark.parametrize('architecture',['topk','batchtopk','jumprelu'])
def test_restore_matches_uninterrupted_all_architectures(tmp_path,architecture):
    rng=np.random.default_rng(8);raw=rng.normal(size=(37,4)).astype(np.float32)
    c={'architecture':architecture,'d_in':4,'d_sae':16,'k':3,'batch_size':8,'lr':.0007,'weight_decay':.00001,'seed':42,'data_seed':42,'training_objective':'reconstruction'}
    def fresh():return RestorableTrainer.fresh(c,raw,torch.zeros(4),torch.ones(4))
    uninterrupted=fresh();expected=[uninterrupted.advance(raw,True) for _ in range(10)]
    final_expected=copy.deepcopy(uninterrupted.payload('p','b'))
    interrupted=fresh();observed=[interrupted.advance(raw,True) for _ in range(4)];checkpoint=tmp_path/'state.pt';interrupted.save(checkpoint,'p','b');del interrupted
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False);restored=RestorableTrainer.restore(payload,len(raw))
    observed.extend(restored.advance(raw,True) for _ in range(6));actual=restored.payload('p','b')
    assert all(np.array_equal(a['indices'],b['indices']) and a['loss']==b['loss'] for a,b in zip(expected,observed))
    for field in ['model_state_dict','optimizer_state_dict','coverage_sampler','training_firing_counts','rng_numpy','rng_python','rng_torch']:
        assert maximum_state_difference(final_expected[field],actual[field])==0,field
    assert actual['tokens_processed']==80 and actual['step']==10 and actual['coverage_sampler']['epochs']==2


def test_restore_validates_permutation_normalization_and_counts(tmp_path):
    raw=np.ones((20,4),dtype=np.float32);c={'architecture':'topk','d_in':4,'d_sae':8,'k':2,'batch_size':4,'lr':.001,'weight_decay':0.}
    t=RestorableTrainer.fresh(c,raw,torch.zeros(4),torch.ones(4));t.advance(raw);p=copy.deepcopy(t.payload('p','b'))
    broken=copy.deepcopy(p);broken['coverage_sampler']['order'][:]=0
    with pytest.raises(ValueError,match='permutation'):validate_payload(broken,len(raw))
    broken=copy.deepcopy(p);broken['tokens_processed']+=1
    with pytest.raises(ValueError,match='accounting'):validate_payload(broken,len(raw))
    with pytest.raises(ValueError,match='mean mismatch'):RestorableTrainer.restore(p,len(raw),expected_mean=torch.ones(4))
    broken=copy.deepcopy(p);del broken['coverage_sampler']
    with pytest.raises(ValueError,match='Incomplete'):RestorableTrainer.restore(broken,len(raw))


def test_evaluation_clone_and_rng_are_isolated():
    raw=np.random.default_rng(8).normal(size=(16,4)).astype(np.float32);c={'architecture':'topk','d_in':4,'d_sae':8,'k':2,'batch_size':4,'lr':.001,'weight_decay':0.}
    t=RestorableTrainer.fresh(c,raw,torch.zeros(4),torch.ones(4));t.advance(raw)
    before=copy.deepcopy(t.model.state_dict());rng=torch.get_rng_state().clone();clone=t.evaluation_clone();clone(torch.ones(2,4))
    assert maximum_state_difference(before,t.model.state_dict())==0 and torch.equal(rng,torch.get_rng_state())
    with preserve_rng():torch.rand(100)
    assert torch.equal(rng,torch.get_rng_state())


def test_audit_readonly_sqlite_and_objective_reconstruction(tmp_path):
    import sqlite3,hashlib
    from experiments.training_convergence.convergence_67m_audit import read_only_connection
    path=tmp_path/'study.db';writer=sqlite3.connect(path)
    writer.executescript("CREATE TABLE trials(number INTEGER,state TEXT);CREATE TABLE trial_values(number INTEGER,objective INTEGER,value REAL);INSERT INTO trials VALUES(0,'COMPLETE'),(1,'FAIL');INSERT INTO trial_values VALUES(0,0,7.5),(0,1,0.2);");writer.commit();writer.close()
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    with read_only_connection(path) as connection:
        assert dict(connection.execute('SELECT state,COUNT(*) FROM trials GROUP BY state'))=={'COMPLETE':1,'FAIL':1}
        assert list(connection.execute('SELECT value FROM trial_values WHERE number=0 ORDER BY objective'))==[(7.5,),(.2,)]
        with pytest.raises(sqlite3.OperationalError,match='readonly'):connection.execute("UPDATE trials SET state='COMPLETE'")
    assert before==hashlib.sha256(path.read_bytes()).hexdigest()


def test_dictionary_categories_are_disjoint_and_exhaustive():
    from experiments.training_convergence.convergence_67m_diagnostics import dictionary_categories
    c=dictionary_categories([0,1,9,10,100])
    assert {k:int(v.sum()) for k,v in c.items()}=={'inactive':1,'rare_1_to_9':2,'supported_ge10':2}
    assert np.all(sum(c.values())==1)
    with pytest.raises(ValueError):dictionary_categories([-1])


def test_atomic_status_append_only_and_experiment_isolation(tmp_path):
    from topk_sae.sweeps.study_state import atomic_json,exclusive_study_lock
    from topk_sae.sweeps.finalization import append_once
    old=tmp_path/'historical.md';original=b'Existing historical bytes.\n';old.write_bytes(original)
    append_once(old,'<!-- new -->','\n<!-- new -->\nActual new result\n',tmp_path/'report.lock')
    once=old.read_bytes();assert once.startswith(original)
    append_once(old,'<!-- new -->','WRONG DUPLICATE',tmp_path/'report.lock');assert old.read_bytes()==once
    status=tmp_path/'new'/'status.json';status.parent.mkdir();atomic_json(status,{'state':'RUNNING','tokens':4});atomic_json(status,{'state':'STOPPED','tokens':8})
    assert json.loads(status.read_text())=={'state':'STOPPED','tokens':8}
    a=tmp_path/'a';b=tmp_path/'b';a.mkdir();b.mkdir()
    with exclusive_study_lock(a):
        with pytest.raises(RuntimeError):
            with exclusive_study_lock(a):pass
        with exclusive_study_lock(b):pass
    assert old.read_bytes()==once


def test_launcher_smoke_cannot_use_production_directory():
    from topk_sae.sweeps.finalist_campaign import run,DEFAULT
    with pytest.raises(ValueError,match='separate directory'):run(DEFAULT,'7',smoke_steps=1)


def test_behavior_aware_kl_uses_next_residue_targets_and_gradients():
    from analysis.fidelity.behavior_aware_objective import aligned_kl
    base=torch.zeros(1,5,2);patched=torch.zeros_like(base,requires_grad=True)
    with torch.no_grad():patched[0,1,0]=2;patched[0,3,0]=100  # latter predicts excluded special token
    mask=torch.tensor([[False,False,True,True,False]])
    expected=(torch.tensor(.5)*(torch.tensor(.5).log()-torch.tensor([2.,0.]).log_softmax(0))).sum()/2
    value=aligned_kl(base,patched,mask);assert torch.allclose(value,expected)
    assert aligned_kl(base,base,mask)==0
    value.backward();assert patched.grad[0,1].abs().sum()>0 and patched.grad[0,3].abs().sum()==0
