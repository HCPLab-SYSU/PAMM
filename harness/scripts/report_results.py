"""Create readable and tabular reports from PAMM evaluation metrics."""
import argparse
import csv
import json
import math
from pathlib import Path
from pamm_harness.planner.pamm_plan import read_plan

parser=argparse.ArgumentParser()
parser.add_argument('--out',default='outputs/pamm')
args=parser.parse_args();root=Path(args.out)
reports=[json.loads(p.read_text()) for p in sorted(root.glob('*_*/report.json'))]
reports=[r for r in reports if r['status']=='completed']

def finite(value):return isinstance(value,(int,float)) and math.isfinite(value)
def mean(values):
    values=[v for v in values if finite(v)]
    return sum(values)/len(values) if values else None
def fmt(value,digits=3):return f'{value:.{digits}f}' if finite(value) else '—'
def paper(report):
    return report.get('metrics', {}).get('paper', {})


flat=[]
for r in reports:
    row={k:r.get(k) for k in ('index','request','condition','target','policy_seed','attempt','steps','success',
        'clean_success','homes','objects','takes','repeated_picks','base_travel_m','eef_travel_m',
        'severe_events','severe_events_total','policy_calls','inference_seconds','planner_seconds','rollout_seconds',
        'action_review_enabled','action_review_calls','action_review_adjustments','action_review_fallbacks','action_review_seconds')}
    row.update({f'paper_{k}': paper(r).get('normalized', {}).get(k) for k in 'FCGS'})
    row.update(drops=r.get('quality', {}).get('drops'), end_reason=r.get('end_reason'))
    row.update({k:r.get('metrics',{}).get(k) for k in ('ISR','CSR','SPL','NE')})
    row['spl_reference_kind']=r.get('metrics',{}).get('spl_reference',{}).get('kind')
    row['ne_valid_segments']=r.get('metrics',{}).get('navigation_coverage',{}).get('valid_segments')
    row.update({f'paper_{k}': paper(r).get(k) for k in ('PS', 'PC')})
    flat.append(row)
if flat:
    with (root/'results.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)

expected={c:len(v) for c,v in read_plan(root).items()}
conditions=[c for c in ('baseline','harness') if expected[c]]
counts={c:sum(r['condition']==c for r in reports) for c in ('baseline','harness')}
run_config=json.loads((root/'manifest.json').read_text())['config']['pamm']
policy_name=run_config['policy_config']
lines=['# PAMM evaluation results','',f'Completed {len(reports)}/{sum(expected.values())} episodes. Baseline {counts["baseline"]}/{expected["baseline"]}. Harness {counts["harness"]}/{expected["harness"]}.','',
       f'Policy `{policy_name}`, checkpoint `{run_config["checkpoint"]}`. Base seed {run_config.get("seed",42)}. Contact response: annotate_v2.','',
       '| Condition | Episodes | SR | Clean SR | Homed fraction | Mean base distance (m) | Mean repeated picks | Severe events |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
for condition in conditions:
    group=[r for r in reports if r['condition']==condition]
    home=sum(r['homes'] for r in group)/sum(r['objects'] for r in group) if group else None
    lines.append(f'| {condition} | {len(group)} | {fmt(mean([r["success"] for r in group]))} | '
       f'{fmt(mean([r["clean_success"] for r in group]))} | {fmt(home)} | '
       f'{fmt(mean([r["base_travel_m"] for r in group]))} | {fmt(mean([r["repeated_picks"] for r in group]))} | '
       f'{sum(r.get("severe_events_total",r["severe_events"]) for r in group)} |')
lines += ['', '| Condition | PS | PC | Final F | Final C | Final G | Final S |',
          '|---|---:|---:|---:|---:|---:|---:|']
for condition in conditions:
    group = [paper(r) for r in reports if r['condition'] == condition]
    values = [mean([m.get(key) for m in group]) for key in ('PS', 'PC')]
    values.extend(mean([m.get('normalized', {}).get(key) for m in group]) for key in 'FCGS')
    lines.append(f'| {condition} | ' + ' | '.join(fmt(v) for v in values) + ' |')
lines += ['',
          '| Condition | Preference | Episodes | SR | Homed fraction |', '|---|---|---:|---:|---:|']
for condition in conditions:
    for target in 'FCGS':
        group=[r for r in reports if r['condition']==condition and r['target']==target]
        home=sum(r['homes'] for r in group)/sum(r['objects'] for r in group) if group else None
        lines.append(f'| {condition} | {target} | {len(group)} | {fmt(mean([r["success"] for r in group]))} | {fmt(home)} |')
lines += ['', '| Condition | Action reviews | Adjustments | Fallbacks | Total review seconds |',
          '|---|---:|---:|---:|---:|']
for condition in conditions:
    group=[r for r in reports if r['condition']==condition]
    review_counts=[sum(r.get(k,0) for r in group) for k in
            ('action_review_calls','action_review_adjustments','action_review_fallbacks')]
    lines.append(f'| {condition} | '+' | '.join(str(v) for v in review_counts)+
                 f' | {fmt(sum(r.get("action_review_seconds",0) for r in group))} |')
lines += ['', '| Condition | ISR | CSR | SPL | Episodes with SPL | NE (m) | Episodes with NE |',
          '|---|---:|---:|---:|---:|---:|---:|']
for condition in conditions:
    group=[r for r in reports if r['condition']==condition]
    if not group: continue
    values={k:[r.get('metrics',{}).get(k) for r in group] for k in ('ISR','CSR','SPL','NE')}
    lines.append(f'| {condition} | {fmt(mean(values["ISR"]))} | {fmt(mean(values["CSR"]))} | '
        f'{fmt(mean(values["SPL"]))} | {sum(finite(v) for v in values["SPL"])}/{len(group)} | '
        f'{fmt(mean(values["NE"]))} | {sum(finite(v) for v in values["NE"])}/{len(group)} |')
lines += ['', 'NE uses navigation stages identified by actual grasp and placement events. SPL uses the recorded planar reference.']
index_path=root/'case_index.json'
if index_path.exists():
    cohorts={r['id']:r['cohort'] for r in json.loads(index_path.read_text())['cases']}
    lines += ['', '| Cohort | Episodes | Successes | Homed objects | Mean SPL | Mean NE (m) | Episodes with NE |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for cohort,label in [('original_test','Original test'),('mix_seen_selected','Selected training layouts')]:
        group=[r for r in reports if cohorts.get(r['request'])==cohort]
        ne=[r.get('metrics',{}).get('NE') for r in group]
        lines.append(f'| {label} | {len(group)} | {sum(r["success"] for r in group)} | '
            f'{sum(r["homes"] for r in group)}/{sum(r["objects"] for r in group)} | '
            f'{fmt(mean([r.get("metrics",{}).get("SPL") for r in group]),4)} | '
            f'{fmt(mean(ne))} | {sum(finite(v) for v in ne)}/{len(group)} |')
lines += ['', 'See [episode results](results.csv) and [paired scores](summary.json).',
          'Each attempt contains the inputs, object relations, policy prompts, actions, state, frames and available video.','']
if (root/'RUN_NOTES.md').exists():
    lines += ['See [run notes](RUN_NOTES.md) for execution and recovery records.', '']
(root/'RESULTS.md').write_text('\n'.join(lines))
print(json.dumps({'completed':len(reports),'counts':counts,'report':str(root/'RESULTS.md')}))
