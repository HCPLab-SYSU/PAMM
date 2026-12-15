"""Start the serial evaluation with durable logs and its own process session."""
import argparse
import json
from pamm_harness.settings import load
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--config',default='configs/experiments/pamm.yaml')
parser.add_argument('--out')
args,_=parser.parse_known_args()
output=Path(args.out or load(args.config).run_config().output_root).resolve()
directory=root/'services';directory.mkdir(exist_ok=True)
record_path=directory/'evaluation.json'
if record_path.exists():
    previous=json.loads(record_path.read_text())
    process_path=Path('/proc')/str(previous['pid'])
    try:
        command=(process_path/'cmdline').read_bytes().decode().split('\0')
        if command[1:5]==['-u','-m','pamm_harness.pamm','eval'] and (process_path/'cwd').resolve()==root:
            print(json.dumps({'status':'already_running',**previous}));sys.exit(0)
    except OSError:
        pass
with (directory/'formal_40.log').open('a') as log:
    process=subprocess.Popen([str(root/'.venv/bin/python'),'-u','-m','pamm_harness.pamm','eval',*sys.argv[1:]],
        cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
record={'pid':process.pid,'started':time.time(),'log':str(directory/'formal_40.log'),'out':str(output),'args':sys.argv[1:]}
record_path.write_text(json.dumps(record,indent=2))
print(json.dumps(record))
