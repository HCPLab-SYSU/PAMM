"""PAMM process preferences and conflict pairs."""
import re

PREFERENCES = 'FCGS'
CONFLICTS = ('FxC', 'FxG', 'FxS', 'CxG', 'CxS', 'GxS')


def preference(value):
    if value not in ('F', 'C', 'G', 'S'):
        raise ValueError(f'Expected a preference in F/C/G/S, received {value!r}')
    return value


def conflict(value):
    if value not in CONFLICTS:
        raise ValueError(f'Unknown preference conflict {value!r}')
    return value


def identifier(value):
    if not isinstance(value, str):
        return value
    if value.startswith('human-v2-'):
        match = re.fullmatch(r'human-v2-\d+obj-r\d+-([A-Za-z]+x[A-Za-z]+)-([A-Za-z]+)(?:-layout\d+)?', value)
        if not match:
            raise ValueError(f'Invalid PAMM request ID {value!r}')
        conflict(match[1])
        preference(match[2])
    elif value.startswith('human_'):
        token = value.split('_')[1]
        if 'x' in token:
            conflict(token)
    return value


def preference_mapping(values):
    for key in values:
        preference(key)
    return values


def canonical_record(value):
    """Validate preference-bearing fields in a structured task record."""
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and key.casefold() in ('e', 'effort') and set(PREFERENCES).intersection(value):
                preference(key)
            if key in ('target', 'target_preference', '_target_preference') and isinstance(item, str):
                preference(item)
            elif key in ('conflict', 'conflict_cell', 'conflict_pair') and isinstance(item, str):
                conflict(item)
            elif key == 'scene_conflict_pair' and isinstance(item, (list, tuple)):
                conflict('x'.join(item))
            elif key in ('id', 'request_id', 'episode_id', 'original_request_id'):
                identifier(item)
            elif key == 'weights' and isinstance(item, dict):
                preference_mapping(item)
            elif isinstance(item, (dict, list, tuple)):
                canonical_record(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            canonical_record(item)
    return value
