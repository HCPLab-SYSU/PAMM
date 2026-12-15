"""PAMM metrics on control-boundary evidence."""
from collections import defaultdict
import json
import math
from pathlib import Path

from .preference_components import DELTA, PreferenceScores, average, homed, placed

SCHEMA = 'mm-evaluation-metrics/3'
KEYS = 'FCGS'


def parse_weights(text):
    values = list(map(float, text.split(',')))
    if len(values) != 4 or any(not math.isfinite(v) or v < 0 for v in values) or not sum(values):
        raise ValueError('metric weights must be four finite nonnegative F,C,G,S values with positive sum')
    return dict(zip(KEYS, values))


def efficiency(reference, distance):
    if reference is None:
        return None
    return 1. if reference == distance == 0 else reference / max(reference, distance)


def object_cycles(initial, rows):
    """Next physical take identifies the buffered approach; open cycles overlap."""
    names = [n for n, s in initial.items() if not homed(s)]
    cycles, homes, boundary, segments, carrying = {}, {}, 0, [], None
    distance = [0.]
    for t, row in enumerate(rows, 1):
        distance.append(distance[-1] + row['distance'])
        for event in row['events']:
            n, kind = event.get('obj'), event['kind']
            if n not in names:
                continue
            if kind == 'take':
                if n not in homes:
                    cycle = cycles.setdefault(n, dict(start=boundary, takes=0, end=None))
                    cycle['takes'] += 1
                segments.append(dict(obj=n, kind='approach', start=boundary, end=t))
                if carrying:
                    segments.append(dict(obj=carrying[0], kind='carry', start=carrying[1], end=t, placement='interrupted'))
                carrying = (n, t)
            if kind in ('home', 'stage', 'putdown'):
                if carrying and carrying[0] == n:
                    segments.append(dict(obj=n, kind='carry', start=carrying[1], end=t, placement=kind))
                    carrying = None
                boundary = t
        for n in names:
            if n not in homes and homed(row['states'][n]):
                homes[n] = t
                if n in cycles:
                    cycles[n]['end'] = t
    if carrying:
        segments.append(dict(obj=carrying[0], kind='carry', start=carrying[1], end=len(rows), placement='episode_end'))
    for n, cycle in cycles.items():
        end = cycle['end'] if cycle['end'] is not None else len(rows)
        cycle['distance'] = distance[end] - distance[cycle['start']]
    return names, cycles, homes, segments, distance


def score(metadata, rows, references=None, weights=None, spl=False, ne=False):
    """references contains read-only geometry results, keyed by cycle start."""
    from .preference_tables import affinity, clash
    references = references or {}
    initial = metadata['initial_component_states']
    names, cycles, homes, segments, distances = object_cycles(initial, rows)
    n, T = len(names), len(rows)
    budget = int(metadata['request']['max_steps'])
    if T > budget or budget <= 0:
        raise ValueError('control frames must fit the task budget')
    # Paper Eq. (7): success uses active execution steps; failure uses the full budget.
    horizon = T if metadata['success'] else budget
    model = PreferenceScores(metadata['semantic_objects'], affinity, clash)
    model.observe(initial)
    applicable = dict(F=bool(model.f_groups), C=bool(model.c_groups), G=bool(names), S=bool(model.risky or model.s_groups))
    supplied = weights or {k: float(k == metadata['request']['target']) for k in KEYS}
    denominator = sum(supplied[k] for k in KEYS if applicable[k])
    normalized = {k: supplied[k] / denominator if applicable[k] and denominator else 0. for k in KEYS}
    selected = [k for k in KEYS if normalized[k] > 0]
    utility_sum = 0.
    valid_steps = 0
    returns, trace, collisions, active_contacts = {}, [], [], {}
    previous, ever_risks = initial, set(model.active_risks(initial))
    severe_risk_objects = set(model.risky) | {n for p in model.clashes for n in p}
    for t, row in enumerate(rows, 1):
        for obj in names:
            if homes.get(obj) != t:
                continue
            conditions = {}
            for key, pairs in [('F', model.f_pairs), ('C', model.c_pairs)]:
                conditions[key] = obj in model.grouped[key] or not any(obj in p for p in pairs)
            conditions['S'] = obj in severe_risk_objects or (all(homed(previous[r]) for r in model.risky)
                and not any(p in model.active_risks(previous) for p in ever_risks))
            cycle = cycles.get(obj)
            ref = references.get('cycles', {}).get(str(cycle['start']), {}) if cycle else {}
            costs = ref.get('costs', {})
            viable = [v for v in costs.values() if v is not None]
            conditions['G'] = (costs[obj] <= min(viable) + 1e-6) if viable and costs.get(obj) is not None else None
            required = [conditions[k] for k in KEYS if supplied[k] > 0]
            d = None if not required or any(v is None for v in required) else int(all(required))
            returns[obj] = dict(step=t, conditions=conditions, prerequisite_success=d,
                                cycle_start=cycle['start'] if cycle else None)
        paper, raw_s = model.observe(row['states'])
        ever_risks.update(model.active_risks(row['states']))
        e_values = []
        for obj in names:
            if homes.get(obj, T+1) > t:
                e_values.append(0.)
                continue
            c = cycles.get(obj)
            ref = references.get('cycles', {}).get(str(c['start']), {}) if c else {}
            costs = [v for v in ref.get('costs', {}).values() if v is not None]
            nav = efficiency(min(costs) if costs else None, c['distance']) if c else None
            e_values.append((1 / c['takes'] + nav) / 2 if c and nav is not None else None)
        paper['G'] = average(e_values)
        utility = None
        if selected and all(paper[k] is not None for k in selected):
            utility = sum(normalized[k] * paper[k] for k in selected)
            utility_sum += utility
            valid_steps += 1
        contacts = {pair: depth for pair, depth in row['contacts'].items() if depth > .005}
        for pair, depth in contacts.items():
            if pair not in active_contacts:
                event = dict(pair=pair, start=t, end=t, steps=0, max_depth_m=depth)
                collisions.append(event)
                active_contacts[pair] = event
            event = active_contacts[pair]
            event.update(end=t, steps=event['steps']+1, max_depth_m=max(depth, event['max_depth_m']))
        active_contacts = {p: e for p, e in active_contacts.items() if p in contacts}
        trace.append(dict(step=t, ISR=sum(h <= t for h in homes.values()) / n if n else 1.,
            CSR=(sum(1+(n-1)*r['prerequisite_success'] for r in returns.values())/n**2
                 if n and all(r['prerequisite_success'] is not None for r in returns.values()) else (1. if not n else None)),
            PS=dict(paper=utility), PC=dict(paper=utility_sum / horizon if valid_steps == t else None),
            paper=paper, paper_raw_S=raw_s, utility=dict(paper=utility),
            pc_numerator=dict(paper=utility_sum), pc_denominator=horizon, pc_valid_steps=dict(paper=valid_steps),
            path_length_m=distances[t], collision_count=len(collisions)))
        previous = row['states']
    final = trace[-1] if trace else None
    scores = dict(PS=final['PS']['paper'] if final else None, PC=final['PC']['paper'] if final else None,
                  normalized=final['paper'] if final else {},
                  raw={**final['paper'], 'S': final['paper_raw_S']} if final else {},
                  valid_steps=valid_steps, total_steps=T,
                  reason=None if T and valid_steps == T else 'missing_weighted_score_or_no_applicable_weight')
    for event in collisions:
        event['seconds'] = event['steps'] / metadata.get('control_hz', 20)
    csr = sum(1+(n-1)*r['prerequisite_success'] for r in returns.values())/n**2 if n and all(r['prerequisite_success'] is not None for r in returns.values()) else (1. if not n else None)
    result = dict(schema=SCHEMA, steps=T, max_steps=budget, evaluation_horizon=horizon, success=bool(metadata['success']),
        initial_state_id=metadata.get('initial_state_id'), enabled=dict(spl=spl, ne=ne), weights=normalized, applicable=applicable,
        ISR=len(homes)/n if n else 1., CSR=csr, returned=len(homes), objects=n, paper=scores,
        collisions=dict(count=len(collisions), steps=sum(bool(r['contacts'] and any(d>.005 for d in r['contacts'].values())) for r in rows),
                        max_depth_m=max((e['max_depth_m'] for e in collisions), default=0.)))
    coverage = sum(row.get('contacts_available', True) for row in rows)
    result['collisions']['coverage'] = dict(frames=coverage, total=len(rows))
    result['collisions']['seconds'] = result['collisions']['steps'] / metadata.get('control_hz', 20)
    if coverage != len(rows):
        result['collisions'].update(count=None, steps=None, seconds=None, max_depth_m=None, reason='missing_full_contacts')
    result['greedy_reference_coverage'] = dict(cycles=len(cycles),
        valid_cycles=sum(any(v is not None for v in references.get('cycles', {}).get(str(c['start']), {}).get('costs', {}).values()) for c in cycles.values()),
        total_objects=n)
    if spl:
        reference = references.get('spl', {})
        result['spl_reference'] = dict(length=reference.get('length'), reason=reference.get('reason'),
            kind=reference.get('reference_kind'), fallback_reason=reference.get('fallback_reason'),
            robot_model=reference.get('robot_model'),
            objects_with_candidates=sum(bool(v) for v in reference.get('candidates', {}).values()), total_objects=n)
        length = reference.get('length')
        ratio = efficiency(length, distances[-1])
        result['SPL'] = ratio if metadata['success'] else 0.
    if ne:
        errors = [s['error_m'] for s in references.get('ne', []) if s.get('error_m') is not None]
        result['NE'] = average(errors)
        result['navigation_coverage'] = dict(valid_segments=len(errors), identified_segments=len(segments),
            covered_steps=len({t for s in segments for t in range(s['start'], s['end'])}), total_steps=T)
    evidence = dict(schema=SCHEMA, returns=returns, cycles=cycles, navigation_segments=segments if ne else [],
        references=references, collision_events=collisions, safety_bounds=dict(paper=model.s_bounds),
        conventions=dict(time_unit='control_step', grouping_distance_m=DELTA, collision_depth_m=.005,
            preference_aggregation='paper_eq7', ps='terminal_weighted_normalized_utility',
            pc_horizon='T_if_success_else_Tmax', pc_numerator='sum_utility_steps_1_through_T',
            safety_distance='nearest_active_clash_entity; label_only: home=1, otherwise=0',
            reference='fixed_candidate_configuration_graph'))
    return result, trace, evidence


def read_export(directory):
    import numpy as np
    directory = Path(directory)
    metadata = json.loads((directory/'manifest.json').read_text())
    with np.load(directory/'trajectory.npz', allow_pickle=False) as source:
        keys = ('preference_evidence_json', 'execution_evidence_json', 'physical_events_json',
                'evaluation_contacts_json', 'replay_states',
                'replay_controller', 'replay_state_spec', 'replay_model_json')
        arrays = {k: source[k] for k in keys if k in source.files}
    rows = []
    names = metadata.get('evaluation_geom_entities', {})
    for i in range(metadata['frames']):
        evidence = json.loads(str(arrays['preference_evidence_json'][i]))
        execution = json.loads(str(arrays['execution_evidence_json'][i]))
        travel = execution['object_travel']
        full = json.loads(str(arrays['evaluation_contacts_json'][i])) if 'evaluation_contacts_json' in arrays else None
        contacts = {}
        if full is not None:
            for pair, depth in full['contacts'].items():
                entities = [names.get(g, g) for g in pair.split('|')]
                # Supported, released objects have legitimate placement contact.
                if any(e in evidence['states'] and placed(evidence['states'][e]) for e in entities) and not any(e.startswith(('robot0_', 'gripper0_', 'mobilebase0_')) for e in entities):
                    continue
                key = '|'.join(sorted(entities))
                contacts[key] = max(depth, contacts.get(key, 0.))
        rows.append(dict(states=evidence['states'], events=json.loads(str(arrays['physical_events_json'][i])),
            distance=float(travel['distance']),
            base_xy=travel['after'], contacts=contacts, contacts_available=full is not None))
    return metadata, rows, arrays


def write_metrics(directory, result, trace, evidence):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, value in [('metrics.json', result), ('metrics_evidence.json', evidence)]:
        (directory/name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    with (directory/'metrics_trace.jsonl').open('w') as stream:
        for row in trace:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')


def evaluate_export(directory, output, *, env=None, weights=None, spl=False, ne=False, spl_cache=None):
    metadata, rows, arrays = read_export(directory)
    from .evaluation_reference import build_references, DEFAULT_SPL_CACHE
    references = build_references(metadata, rows, arrays, Path(directory), env=env, spl=spl, ne=ne,
                                  spl_cache=DEFAULT_SPL_CACHE if spl_cache is None else spl_cache)
    result, trace, evidence = score(metadata, rows, references, weights, spl, ne)
    write_metrics(output, result, trace, evidence)
    return result


def summarize_metrics(groups, output):
    import csv
    columns = ['ISR', 'CSR', 'paper.PS', 'paper.PC', 'collisions.count', 'SPL', 'NE']

    def value(report, key):
        result = report.get('metrics', {})
        for part in key.split('.'):
            result = result.get(part) if isinstance(result, dict) else None
        return result

    def group(reports):
        result = {}
        for key in columns:
            enabled = key not in ('SPL', 'NE') or any(r.get('metrics', {}).get('enabled', {}).get(key.lower()) for r in reports)
            if enabled:
                values = [value(r,key) for r in reports if value(r,key) is not None]
                result[key] = dict(mean=average(values), valid_episodes=len(values), episodes=len(reports))
        by_reference = defaultdict(list)
        for report in reports:
            if report.get('metrics', {}).get('enabled', {}).get('spl'):
                by_reference[value(report, 'spl_reference.kind') or 'unspecified'].append(report)
        if by_reference:
            result['SPL_by_reference'] = {kind: dict(
                mean=average([value(r, 'SPL') for r in rows if value(r, 'SPL') is not None]),
                valid_episodes=sum(value(r, 'SPL') is not None for r in rows), episodes=len(rows))
                for kind, rows in by_reference.items()}
        return result

    summary = {name:group(reports) for name,reports in groups.items()}
    macro = {}
    for key in ('paper.PS', 'paper.PC'):
        values = [summary.get('target_'+k, {}).get(key, {}).get('mean') for k in KEYS]
        macro[key] = dict(mean=average(values), valid_targets=sum(v is not None for v in values), targets=4)
    with (Path(output)/'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['request','target','n_objects','spl_reference_kind']+columns)
        writer.writeheader()
        for r in groups.get('all', []):
            writer.writerow({**{k:r[k] for k in ('request','target','n_objects')},
                             'spl_reference_kind':value(r,'spl_reference.kind'), **{k:value(r,k) for k in columns}})
    return dict(schema=SCHEMA, groups=summary, target_macro=macro)
