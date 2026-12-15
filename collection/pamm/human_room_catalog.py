"""Versioned admission results, independent of resident human control seats."""
from copy import deepcopy
import json
from pathlib import Path

from .human_scene_pool import layout_key
from .preference_labels import canonical_record

SCHEMA = 'mm-human-room-catalog/1'
LAYOUT_V2 = 'mm-human-layouts/2'


def catalog_goals(data):
    if data.get('layout_schema') != LAYOUT_V2:
        raise ValueError('Unknown layout schema')
    goals = data.get('goals') or {}
    if set(goals) != {'train', 'test'} or any(type(v) is not int or not 0 <= v <= 60 for v in goals.values()):
        raise ValueError('Invalid declared room goals')
    return goals


def validate_catalog(data, revision=None):
    data = canonical_record(data)
    if data.get('schema') != SCHEMA:
        raise ValueError('Unknown room catalog or room goals')
    goals = catalog_goals(data)
    max_generation = int(data.get('max_generation', 20))
    if revision is not None and data.get('revision') != revision:
        raise ValueError('Room admission belongs to another code version')
    rooms, ids, layouts = {}, set(), {}
    for row in data['requests']:
        rid, room, split = row['id'], row['room_identity'], row['split']
        if not room or split not in goals or rid in ids:
            raise ValueError('Invalid or duplicate room request')
        ids.add(rid)
        if room in rooms and rooms[room] != split:
            raise ValueError('A room belongs to both train and test')
        rooms[room] = split
        if not 0 <= row['generation'] < max_generation:
            raise ValueError('Object-layout budget exceeded')
        cfg = row['config']
        if cfg.get('target') not in 'FCGS' or len(cfg['target']) != 1:
            raise ValueError('Invalid target preference')
        if cfg.get('expected_room_identity') != room or not cfg.get('expected_initial_state_id'):
            raise ValueError('Request lacks physical identity evidence')
        if row.get('admission_revision') != data['revision']:
            raise ValueError('Request admission revision mismatch')
        key = room, row['generation']
        fingerprint = layout_key(cfg)
        if key in layouts and layouts[key] != fingerprint:
            raise ValueError('Targets do not share the complete initial config')
        layouts[key] = fingerprint
    for split, goal in goals.items():
        if sum(s == split for s in rooms.values()) > goal:
            raise ValueError('Room count exceeds the declared goal')
    return rooms


def read_catalog(path, revision):
    if not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text())
    validate_catalog(data, revision)
    return data


def admitted_requests(result, candidate, revision):
    config = deepcopy(result['config'])
    config.update(expected_room_identity=result['room_identity'],
                  expected_initial_state_id=result['initial_state_id'], split=candidate['split'])
    rows = []
    for target in result['supported_preferences']:
        cfg = deepcopy(config)
        cfg['target'] = target
        rows.append(dict(id=f"human-{candidate['id']}-layout{candidate['generation']:02d}-{target}",
            label=f"房间 {candidate['id']} · 四物 · 目标 {target} · 无吸附",
            config=cfg, generation=candidate['generation'], room_identity=result['room_identity'],
            split=candidate['split'], admission_revision=revision,
            evidence=candidate['evidence']))
    return rows


def room_counts(data):
    rooms = validate_catalog(data)
    return {split: sum(s == split for s in rooms.values()) for split in catalog_goals(data)}
