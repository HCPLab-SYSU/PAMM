"""Check executed operations, trim idle runs and mask problem frames."""
from __future__ import annotations

import json

import numpy as np

SCHEMA = 'mm-training-clean/1'
IDLE_KEEP = 10                     # frames (0.5 s at 20 Hz) of an idle stretch that stay


def functional_together(manifest, evidence):
    """Find the largest simultaneous stable cluster for each functional group."""
    from .preference_components import PreferenceScores
    from .preference_tables import affinity, clash
    history = PreferenceScores(manifest['semantic_objects'], affinity, clash)
    groups = [sorted(g) for g in history.f_groups]
    if manifest.get('initial_component_states'):
        history.update_groups(manifest['initial_component_states'])
    for row in evidence:
        states = (json.loads(str(row)) if not isinstance(row, dict) else row)['states']
        history.update_groups(states)
        if all(count == len(g) for count, g in zip(history.f_peak, groups)):
            break
    complete = [count == len(g) for count, g in zip(history.f_peak, groups)]
    return groups, complete, history.f_members


def preference_check(manifest, evidence=None):
    decisions = manifest.get('decisions') or []
    reasons = []
    for i, d in enumerate(decisions):
        outcome = d.get('outcome')
        last = i == len(decisions) - 1
        if outcome is None:
            if not last:
                reasons.append(dict(step=i, kind=d.get('kind'), obj=d.get('selected'), reason='skipped'))
            continue
        if outcome.get('obj') != d.get('selected') or outcome.get('kind') != d.get('kind'):
            reasons.append(dict(step=i, kind=d.get('kind'), obj=d.get('selected'), reason='different_step',
                                done=dict(kind=outcome.get('kind'), obj=outcome.get('obj'))))
        elif d.get('kind') in ('place', 'place_from_stage') and not outcome.get('inside'):
            reasons.append(dict(step=i, kind=d.get('kind'), obj=d.get('selected'), reason='not_inside'))
    chosen = {d['outcome']['obj'] for d in decisions
              if d.get('outcome') and d.get('kind') in ('place', 'place_from_stage') and d['outcome'].get('inside')}
    for event in manifest.get('physical_events') or []:
        if event.get('kind') == 'home' and event.get('home') and event.get('obj') not in chosen:
            reasons.append(dict(step=event.get('step'), obj=event.get('obj'), reason='home_without_decision'))
            chosen.add(event.get('obj'))
    target = (manifest.get('request') or {}).get('target')
    if target == 'F' and any(r['reason'] == 'skipped' for r in reasons):
        if evidence is None:
            raise ValueError('an F episode with a skipped stage needs its preference evidence')
        groups, together, beside = functional_together(manifest, evidence)
        reasons = [r for r in reasons if r['reason'] != 'skipped']
        reasons += [dict(reason='functional_group_incomplete', group=g, objects=sorted(set(g) - b))
                    for g, ok, b in zip(groups, together, beside) if not ok]
    return not reasons, reasons


def idle_keep(flag_idle, flag_falling=None):
    idle = np.asarray(flag_idle, bool).reshape(-1)
    falling = np.zeros_like(idle) if flag_falling is None else np.asarray(flag_falling, bool).reshape(-1)
    keep = np.ones(len(idle), bool)
    i = 0
    while i < len(idle):
        if not idle[i]:
            i += 1
            continue
        j = i
        while j < len(idle) and idle[j]:
            j += 1
        if not falling[i:j].any():
            keep[i + IDLE_KEEP:j] = False
        i = j
    return keep


def train_mask(arrays):
    n = len(arrays['action'])
    problem = np.asarray(arrays['problem'], bool).reshape(n, -1).any(1) if 'problem' in arrays else np.zeros(n, bool)
    return (~problem).astype(np.float32)


def clean(manifest, arrays):
    """Per episode: accepted?, why not, the frames kept (bool per action frame), the training mask of the kept frames."""
    ok, reasons = preference_check(manifest, arrays.get('preference_evidence_json'))
    n = len(arrays['action'])
    keep = idle_keep(arrays['flag_idle'] if 'flag_idle' in arrays else np.zeros(n, bool),
                     arrays['flag_falling'] if 'flag_falling' in arrays else None)
    mask = train_mask(arrays)
    return dict(schema=SCHEMA, accepted=ok, reasons=reasons, frames=n, kept=int(keep.sum()),
                masked=int((mask[keep] == 0).sum()), keep=keep, train_mask=mask[keep])
