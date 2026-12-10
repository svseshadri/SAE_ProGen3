"""Idempotent local completion artifacts and append-only dated research receipt."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import fcntl
from topk_sae.sweeps.study_state import atomic_json
from topk_sae.sweeps.sweep_figures import generate_figures

def append_once(report,marker,text,lock_path):
    """Append under a separate lock; marker survives a crash before receipt writes."""
    with Path(lock_path).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        existing=Path(report).read_text() if Path(report).exists() else ''
        if marker in existing:return False
        with Path(report).open('a') as stream:
            stream.write(text);stream.flush();__import__('os').fsync(stream.fileno())
        return True


def finalize(directory,config,study,summary):
    directory=Path(directory)
    try:generate_figures(directory)
    except Exception:
        import traceback
        (directory/'logs'/'plot_failures.log').open('a').write(traceback.format_exc())
    result={**summary,'confirmation':'NOT RUN; seed replication and independent final evaluation required',
            'qualified_pareto':json.loads((directory/'best_configurations.json').read_text()),
            'causal_promotion':'BLOCKED'}
    atomic_json(directory/'final_summary.json',result)
    if not config['production']:
        atomic_json(directory/'smoke_completion.json',{'finalized':True,'report_appended':False});return
    root=Path(__file__).resolve().parents[2];date=datetime.now(ZoneInfo('America/New_York'))
    report_name=config.get('report_filename_override') if config.get('report_date_override')==date.strftime('%Y-%m-%d') else None
    report=root/'project_reports'/(report_name or f'PROJECT_UPDATE_{date:%m%d%y}.md')
    marker=f'<!-- Optuna completion {study.study_name} {study.user_attrs["protocol_hash"]} -->'
    text=f'\n\n{marker}\n## Optuna screening completion — {date:%Y-%m-%d}\n\n'
    text+=f'Study `{study.study_name}` completed its terminal-attempt budget. Screening results require independent confirmation. Causal promotion remains BLOCKED.\n\n'
    text+='```json\n'+json.dumps(result,indent=2)+'\n```\n\n'
    text+=f'Full numerical, sparsity, runtime, checkpoint and architecture tables: `{directory}/trials.csv`; figures: `{directory}/figure_manifest.csv`. Replicate qualified Pareto finalists across seeds before reserved-data evaluation.\n'
    append_once(report,marker,text,directory/'completion_report.lock')
    atomic_json(directory/'completion_report_receipt.json',{'report':str(report),'marker':marker,'appended_or_preexisting':True})
    artifacts=[]
    for path in directory.rglob('*'):
        if path.is_file() and path.suffix not in {'.db','.lock'} and '-wal' not in path.name and '-shm' not in path.name:
            artifacts.append({'path':str(path),'bytes':path.stat().st_size})
    atomic_json(directory/'manifests/artifact_manifest.json',artifacts)
    __import__('pandas').DataFrame(artifacts).to_csv(directory/'manifests/artifact_manifest.csv',index=False)
