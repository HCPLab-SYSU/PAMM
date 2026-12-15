"""Summarize deployed evaluation metrics by preference and dataset cohort."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

parser=argparse.ArgumentParser()
parser.add_argument('--out',required=True,type=Path)
args=parser.parse_args();root=args.out
manifest=json.loads((root/'manifest.json').read_text())
sys.path.insert(0,str(Path(manifest['config']['pamm']['eval_root']).resolve()))
from pamm.evaluation_metrics import summarize_metrics
index=json.loads((root/'case_index.json').read_text())
cohorts={r['id']:r['cohort'] for r in index['cases']}
reports=[json.loads(p.read_text()) for p in sorted(root.glob('*_harness/report.json'))]
reports=[r for r in reports if r['status']=='completed']
groups=defaultdict(list)
for report in reports:
    for name in ('all','target_'+report['target'],'objects_'+str(report['n_objects']),cohorts[report['request']]):
        groups[name].append(report)
metrics=summarize_metrics(groups,root)
performance={name:dict(episodes=len(rows),successes=sum(r['success'] for r in rows),
    homes=sum(r['homes'] for r in rows),objects=sum(r['objects'] for r in rows),
    takes=sum(r['takes'] for r in rows),steps=sum(r['steps'] for r in rows),
    policy_calls=sum(r.get('policy_calls',0) for r in rows),
    planner_seconds=sum(r.get('planner_seconds',0) for r in rows)) for name,rows in groups.items()}
result=dict(performance=performance,metrics=metrics)
(root/'evaluation_metrics_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(dict(completed=len(reports),all=performance.get('all'),metrics=metrics['groups'].get('all')),ensure_ascii=False))
