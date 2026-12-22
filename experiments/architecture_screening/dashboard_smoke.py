"""Verify localhost dashboard against an isolated database copy, then stop it."""
from pathlib import Path
import json,os,subprocess,time,urllib.request,shutil,hashlib
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'results/20261210/sprint4/dashboard_smoke';out.mkdir(exist_ok=True)
source=ROOT/'results/20261210/sprint4/tpe_integration/study.db';copy=out/'viewer_copy.db';shutil.copy2(source,copy)
env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'results/20261210/sprint4/runtime_packages');env['CUDA_VISIBLE_DEVICES']=''
command=['/home/svs25/.conda/envs/sae/bin/optuna-dashboard',f'sqlite:///{copy}','--host','127.0.0.1','--port','18080']
with (out/'server.log').open('w') as log:
 process=subprocess.Popen(command,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 try:
  deadline=time.monotonic()+45
  while time.monotonic()<deadline:
   if process.poll() is not None:raise RuntimeError('Dashboard exited')
   try:
    with urllib.request.urlopen('http://127.0.0.1:18080/api/studies',timeout=2) as response:payload=json.loads(response.read());status=response.status
    break
   except OSError:time.sleep(.2)
  else:raise RuntimeError('Dashboard startup timeout')
  assert status==200 and 'sprint4_isolated_constrained_tpe' in json.dumps(payload)
  (out/'validation.json').write_text(json.dumps({'passed':True,'HTTP_status':status,'host':'127.0.0.1','database':'isolated copy of eight-attempt smoke, not historical or production','port':18080,'stopped_after_test':True},indent=2))
 finally:process.terminate();process.wait(timeout=15)
print('Localhost dashboard verified and stopped')
