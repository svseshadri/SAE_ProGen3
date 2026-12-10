"""Read-only Coltrane/GPU eligibility checks; never takes over another process."""
from __future__ import annotations
import argparse
import csv
import io
import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

APPROVED_UUID='GPU-b7d60129-3c7c-be12-1d8b-000380b07136'


def query(arguments):
    result=subprocess.check_output(['nvidia-smi',*arguments,'--format=csv,noheader,nounits'],text=True)
    return list(csv.reader(io.StringIO(result)))


def check_gpu(gpu,minimum_free_gb=20,require_host=True,authorized_uuid=None):
    host=socket.gethostname()
    if require_host and host.split('.')[0]!='coltrane':raise RuntimeError(f'Unauthorized host: {host}')
    devices=query(['--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu'])
    matches=[row for row in devices if gpu in [row[0].strip(),row[1].strip()]]
    if len(matches)!=1:raise RuntimeError('Requested physical GPU not found uniquely')
    index,uuid,name,total,used,util=[x.strip() for x in matches[0]]
    if uuid!=(authorized_uuid or APPROVED_UUID):raise RuntimeError('Requested device does not match the explicitly authorized GPU UUID')
    processes=query(['--query-compute-apps=gpu_uuid,pid,process_name,used_memory'])
    foreign=[row for row in processes if row and row[0].strip()==uuid and int(row[1].strip())!=os.getpid()]
    if foreign:raise RuntimeError(f'GPU {index} has another compute process: {foreign}')
    free=(float(total)-float(used))/1024
    if free<minimum_free_gb or float(used)>512 or float(util)>10:
        raise RuntimeError(f'GPU is not idle/eligible: free={free:.2f} GiB, used={used} MiB, util={util}%')
    if os.environ.get('SLURM_JOB_ID'):
        allocation=os.environ.get('SLURM_JOB_GPUS',os.environ.get('SLURM_STEP_GPUS','')).split(',')
        if index not in allocation and uuid not in allocation:raise RuntimeError('GPU not verified in active Slurm allocation')
    if os.environ.get('PBS_JOBID') or os.environ.get('LSB_JOBID'):
        raise RuntimeError('Scheduler allocation detected but GPU authorization cannot be verified by this direct launcher')
    return {'host':host,'physical_index':int(index),'uuid':uuid,'model':name,'free_gib':free,'total_mib':float(total),
            'used_mib':float(used),'utilization_pct':float(util),'foreign_compute_processes':foreign,'logical_device':'cuda:0',
            'authorization':'explicit user-approved UUID; direct Coltrane execution; checked scheduler environment'}


def disk_check(directory,minimum_gb=40):
    free=shutil.disk_usage(Path(directory)).free/1024**3
    if free<minimum_gb:raise RuntimeError(f'Insufficient disk: {free:.2f} GiB free, require {minimum_gb}')
    return free

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',default=APPROVED_UUID)
    print(json.dumps(check_gpu(p.parse_args().gpu),indent=2))
