"""Real SDK timeout acceptance: check worker, simulator and writer-lock cleanup."""
import fcntl
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import yaml

root=Path(__file__).resolve().parents[1]
settings=yaml.safe_load((root/'configs/experiments/pamm.yaml').read_text())
settings['planner']['episode_timeout_s']=3
settings['evaluation']['max_attempts']=1
settings['output']['dir']=str(root/'outputs/timeout_smoke')
target=root/'services/timeout_config.yaml'
target.write_text(yaml.safe_dump(settings,allow_unicode=True))
started=time.monotonic()
with (root/'services/timeout_smoke.log').open('w') as log:
    result=subprocess.run([sys.executable,'-u','-m','pamm_harness.pamm','eval','--config',str(target),
        '--condition','harness','--indices','0','--steps','30'],cwd=root,
        stdout=log,stderr=subprocess.STDOUT,timeout=240)
directory=root/'outputs/timeout_smoke/00_harness/attempt_01'
report=json.loads((directory/'report.json').read_text())
assert result.returncode!=0 and report['status']=='infrastructure_error'
assert report['error']['type']=='TimeoutError',report['error']
worker=json.loads((directory/'planner_service.json').read_text())
assert not (Path('/proc')/str(worker['pid'])).exists()
with socket.socket() as connection:
    assert connection.connect_ex(('127.0.0.1',5976))!=0
with (root/'evaluation.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
checks={'planner_budget_s':3,'worker_closed':True,'environment_port_closed':True,
        'writer_lock_released':True,'control_steps':report['steps'],'total_validation_seconds':time.monotonic()-started}
(root/'outputs/timeout_smoke/timeout_checks.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks),flush=True)
