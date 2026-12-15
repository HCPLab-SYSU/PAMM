"""Operation results describe physical evidence, not process completion."""

SCHEMA = 'mm-operation-outcome/1'


def annotate_segments(segments, actions):
    for segment in segments:
        if segment.get('kind') not in ('place', 'place_from_stage', 'stage', 'recovery'):
            continue
        action = next((row for row in actions if all(row.get(key) == segment.get(key)
                       for key in ('i', 'obj', 'kind'))), None)
        segment['operation_outcome'] = operation_outcome(action, segment)


def operation_outcome(action, segment=None):
    if segment is not None and segment.get('t1', segment['t0']) <= segment['t0']:
        return 'not_executed'
    if action is None:
        return 'uncertain'
    if action.get('inside') is False and action.get('kind') in ('place', 'place_from_stage'):
        return 'failed'
    if action.get('fail_mode'):
        return 'uncertain' if action['fail_mode'] == 'placement_uncertain' else 'failed'
    evidence = action.get('placement_evidence', {})
    if action.get('kind') in ('place', 'place_from_stage'):
        home = evidence.get('home', {})
        if home.get('state') == 'false':
            return 'failed'
        if home.get('state') == 'true' and evidence.get('released') is True:
            return 'success'
    elif action.get('kind') in ('stage', 'recovery'):
        if (evidence.get('released') is True and evidence.get('stable_support') is True and
                evidence.get('valid_landing') is True):
            return 'success'
        if evidence.get('released') is False or evidence.get('valid_landing') is False:
            return 'failed'
    return 'uncertain'


def placement_evidence(ctrl, name, kind, home=None, fixture=None, surface_at=None):
    from dataclasses import asdict
    from .home_status import evaluate_home
    from .release_verify import gripper_contacts, support_evidence
    from .placement_geometry import counter_placement_clear
    body = name+'_main'
    release = dict(getattr(ctrl, 'last_release', {}))
    held = getattr(ctrl, '_sticky_body', None) == body
    contacts = gripper_contacts(ctrl, body)
    released = (False if held else True if contacts == 0 else
                release.get('released') if release.get('body') == body else None)
    result = dict(schema=SCHEMA, released=released, contacts=contacts,
                  stable_support=support_evidence(ctrl, body),
                  position=ctrl.obj_pos(body).tolist(), release=release if release.get('body') == body else None)
    if kind in ('place', 'place_from_stage'):
        status = evaluate_home(ctrl.env, name, fixture, home, ctrl)
        result['home'] = asdict(status)
    elif surface_at is not None:
        result['valid_landing'] = counter_placement_clear(ctrl.env, body, ctrl.obj_pos(body)[:2], surface_at)
        result['surface'] = surface_at(ctrl.obj_pos(body)[:2])
    return result
