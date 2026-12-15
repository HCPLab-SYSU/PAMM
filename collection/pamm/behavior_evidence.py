"""Collect transport, contact and manipulation failures."""


def collect(ctrl, info):
    events = []
    for pending in getattr(ctrl, '_furniture_watch', {}).get('settling', {}).values():
        events.append(dict(source='furniture', reason='released_support_not_settled', **pending))
    for stop in getattr(ctrl, '_transport_stops', []):
        events.append(dict(source='transport_history', **stop))
    for source, stop in (
            ('furniture', getattr(ctrl, '_furniture_watch', {}).get('latch')),
            ('transport', (getattr(ctrl, '_transport_anchor', None) or {}).get('stop'))):
        if stop:
            events.append(dict(source=source, **stop))
    for failure in info.get('fails', []):
        if failure.get('mode') in ('dropped', 'dropped_in_place', 'recovery_failed'):
            events.append(dict(source='execution', **failure))
    for action in info.get('actions', []):
        if action.get('kind') == 'recovery' and action.get('fail_mode'):
            events.append(dict(source='recovery', reason=action['fail_mode'],
                               object=action.get('obj'), frame=action.get('t0')))
    return dict(schema='mm-behavior-evidence/1', rejected=bool(events), events=events,
                automatic_pass=False)
