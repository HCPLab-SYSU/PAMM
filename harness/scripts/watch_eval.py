"""Watch this one evaluation until all selected reports exist or its driver exits."""
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1]
args=sys.argv[1:]
if not args:
    record=json.loads((root/'services/evaluation.json').read_text())
    if record.get('out'): args=['--out',record['out']]
while True:
    status=json.loads(subprocess.check_output([sys.executable,str(root/'scripts/status.py'),*args],text=True))
    print(json.dumps(status,ensure_ascii=False),flush=True)
    if all(status['completed'][c]>=n for c,n in status['expected'].items()):break
    pid=json.loads((root/'services/evaluation.json').read_text())['pid']
    proc=Path('/proc')/str(pid)
    if not proc.exists() or (proc/'stat').read_text().split()[2]=='Z':
        print(json.dumps({'driver_exited':pid,'completed':status['completed']}),flush=True)
        sys.exit(1)
    time.sleep(45)
