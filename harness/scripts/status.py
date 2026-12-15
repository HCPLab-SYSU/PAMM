"""Read-only status for the serial paired evaluation."""
import argparse
import json
from pathlib import Path
from pamm_harness.planner.pamm_plan import read_plan
import time

parser=argparse.ArgumentParser()
parser.add_argument('--out',default='outputs/pamm')
args=parser.parse_args()
root=Path(args.out)
reports=[json.loads(p.read_text()) for p in root.glob('*_*/report.json')]
complete={c:sum(r.get('status')=='completed' and r.get('condition')==c for r in reports)
          for c in ('baseline','harness')}
def started(attempt):
    service=attempt/'evaluator/service.json'
    if service.exists():
        try: return json.loads(service.read_text())['started']
        except (ValueError,KeyError): pass
    request=attempt/'evaluator/request.json'
    return (request if request.exists() else attempt).stat().st_mtime

attempts=sorted(root.glob('*_*/attempt_*'),key=started)
result={'completed':complete,'expected':{c:len(v) for c,v in read_plan(root).items()}}
if attempts:
    attempt=attempts[-1]; path=attempt/'evaluator/live.json'
    info=json.loads(path.read_text()) if path.exists() else {}
    result['latest']={'episode':attempt.parent.name,'attempt':attempt.name,
                       'phase':'executing' if path.exists() else 'initializing', **info,
                       'updated_seconds_ago':round(time.time()-path.stat().st_mtime,1) if path.exists() else None}
    if (attempt/'report.json').exists(): result['latest']['phase']='reported'
    elif info.get('done'): result['latest']['phase']='finalizing'
    evidence=attempt/'evaluator/evaluator_trace.jsonl'
    if evidence.exists():
        with evidence.open('rb') as stream:
            stream.seek(0,2);size=stream.tell();stream.seek(max(0,size-65536))
            complete_lines=stream.read().split(b'\n')[:-1]
        for line in reversed(complete_lines):
            try: physical=json.loads(line)
            except (ValueError,UnicodeDecodeError): continue
            result['latest']['physical_progress'] = dict(step=physical['step'], takes=physical['takes'],
                homes=sum(s['home'] is True for s in physical['objects'].values()))
            break
print(json.dumps(result,ensure_ascii=False,indent=2))
