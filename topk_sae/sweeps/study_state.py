"""Persistent study invariants: atomic exports, exclusive ownership and bounded attempts."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import tempfile
import optuna
from optuna.trial import TrialState

TERMINAL = {TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as stream:
        json.dump(value,stream,indent=2,allow_nan=False,default=str);stream.flush();os.fsync(stream.fileno());temporary=stream.name
    os.replace(temporary,path)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def process_start(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except (FileNotFoundError,PermissionError,IndexError):return None


@contextmanager
def exclusive_study_lock(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    owner_path=directory/'owner.json'
    stream=(directory/'study.lock').open('a+')
    try:
        try:fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise RuntimeError('A live writer owns this study lock') from error
        if owner_path.exists():
            owner=json.loads(owner_path.read_text())
            if owner.get('status')=='RUNNING':
                if owner.get('host')!=socket.gethostname():raise RuntimeError('Cannot verify previous owner on another host')
                if process_start(owner.get('pid'))==owner.get('process_start') and owner.get('pid')!=os.getpid():
                    raise RuntimeError('Prior owner is still live; stale recovery refused')
        owner={'pid':os.getpid(),'host':socket.gethostname(),'process_start':process_start(os.getpid()),
               'started_utc':utc_now(),'status':'RUNNING'}
        atomic_json(owner_path,owner)
        try:yield owner
        finally:
            owner.update(status='RELEASED',released_utc=utc_now());atomic_json(owner_path,owner)
    finally:
        fcntl.flock(stream.fileno(),fcntl.LOCK_UN);stream.close()


def remaining_budget(study,total_trials):
    if not isinstance(total_trials,int) or total_trials<1:raise ValueError('Total terminal budget must be positive')
    terminal=sum(t.state in TERMINAL for t in study.get_trials(deepcopy=False))
    if terminal>total_trials:raise RuntimeError('Persistent terminal attempts already exceed requested budget')
    return total_trials-terminal


def recover_stale_running(study,owns_lock):
    if not owns_lock:raise RuntimeError('Stale recovery requires exclusive verified ownership')
    recovered=[]
    for trial in study.get_trials(deepcopy=False):
        if trial.state==TrialState.RUNNING:
            study.tell(trial.number,state=TrialState.FAIL)
            recovered.append(trial.number)
    return recovered


def sqlite_locking_probe(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/'sqlite_locking_probe.db'
    first=sqlite3.connect(path,timeout=.1);second=sqlite3.connect(path,timeout=.1)
    try:
        first.execute('CREATE TABLE IF NOT EXISTS records (value INTEGER)');first.commit()
        first.execute('BEGIN IMMEDIATE');first.execute('INSERT INTO records VALUES (42)')
        blocked=False
        try:second.execute('BEGIN IMMEDIATE')
        except sqlite3.OperationalError as error:blocked='locked' in str(error).lower()
        if not blocked:raise RuntimeError('SQLite did not enforce a conflicting writer lock')
        first.commit()
        if second.execute('SELECT value FROM records ORDER BY rowid DESC LIMIT 1').fetchone()[0]!=42:
            raise RuntimeError('SQLite committed record was not persisted')
        return {'conflicting_writer_blocked':True,'committed_record_recovered':True,'path':str(path.resolve())}
    finally:first.close();second.close()


def create_study(directory,name,seed=42):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    storage=optuna.storages.RDBStorage(url=f'sqlite:///{directory / "study.db"}',
        engine_kwargs={'connect_args':{'timeout':60}},heartbeat_interval=30,grace_period=120)
    from topk_sae.sweeps.exports import load_sampler
    config={}
    if (directory/'sweep_config.yaml').exists():
        import yaml
        config=yaml.safe_load((directory/'sweep_config.yaml').read_text())
    sampler=load_sampler(directory)
    if sampler is None:
        if config.get('sampler_type')=='tpe_constrained':
            from topk_sae.sweeps.large_protocol import sampler as make_sampler
            sampler=make_sampler(seed,config.get('startup_trials',32))
        else:sampler=optuna.samplers.NSGAIISampler(seed=seed)
    study=optuna.create_study(study_name=name,storage=storage,sampler=sampler,
                              directions=['minimize','minimize'],load_if_exists=True)
    if [d.name for d in study.directions]!=['MINIMIZE','MINIMIZE']:raise RuntimeError('Incompatible persistent study directions')
    study.set_metric_names(['relative_delta_nll_pct','kl_base_to_patched'] if config.get('sampler_type')=='tpe_constrained' else ['relative_delta_nll_pct','mean_l0'])
    return study
