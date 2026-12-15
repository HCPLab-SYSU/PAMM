"""Persistent inventory of layout and preference assignments."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from .collection_schedule import atomic_manifest


def layout_key(config):
    shared = deepcopy(config)
    for key in ('target', 'target_preference', 'guidance'):
        shared.pop(key, None)
    return hashlib.sha256(json.dumps(shared, sort_keys=True).encode()).hexdigest()[:16]


class HumanScenePool:
    def __init__(self, path, templates, history=None, budget=20, catalog_managed=False):
        self.path = Path(path)
        self.catalog_managed = catalog_managed
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if self.data.get('schema') != 'mm-human-scene-pool/1':
                raise ValueError('Unknown human scene inventory schema')
            changed = False
            for family in self.data['families'].values():
                if family['managed'] == 'automatic' and family['budget'] < budget:
                    family['budget'] = budget
                    changed = True
            # Return scenes interrupted during preheating to the pool.
            for row in self.data['entries'].values():
                if row['state'] == 'rejected' and str(row.get('outcome', '')).startswith('Worker exited with code -'):
                    row.setdefault('attempts', []).append(dict(session_id=None, outcome=row.pop('outcome'),
                                                               ended_at=row.pop('ended_at', None)))
                    row.update(state='pending', session_id=None, assigned_at=None)
                    changed = True
            if changed:
                self.save()
        else:
            families = {}
            for row in (() if catalog_managed else templates.values()):
                families.setdefault(layout_key(row['config']), []).append(deepcopy(row))
            self.data = dict(schema='mm-human-scene-pool/1', families={
                key: dict(templates=rows, generation=-1, budget=budget,
                          managed='automatic')
                for key, rows in families.items()}, entries={})
            self.replenish()
            self.save()

        if history:
            # Reconcile completed assignments with worker history.
            for rid, row in list(self.data['entries'].items()):
                if row['state'] != 'reserved':
                    continue
                file = Path(history) / row['session_id'] / 'session.json'
                if file.exists() and json.loads(file.read_text()).get('status') == 'closed':
                    success = any(json.loads(p.read_text()).get('success') is True
                                  for p in (file.parent / 'exports').glob('*/manifest.json'))
                    self.finish(rid, session_id=row['session_id'], success=success, outcome='closed_before_restart')

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_manifest(self.path, self.data)

    def replenish(self):
        changed = False
        for family, f in self.data['families'].items():
            if self.catalog_managed:
                continue
            rows = [r for r in self.data['entries'].values() if r['family'] == family]
            if any(r['state'] in ('pending', 'reserved') for r in rows):
                continue
            generation = f['generation'] + 1
            if generation >= f['budget']:
                continue
            f['generation'] = generation
            for template in f['templates']:
                row = deepcopy(template)
                if generation:
                    row['id'] += f'-layout{generation + 1:03d}'
                    row['config']['seeds']['object_seed'] += generation
                    row['label'] += f' · 布局 {generation + 1}'
                    row['config']['episode']['episode_id'] += f'_layout{generation + 1}'
                row.update(family=family, generation=generation, state='pending')
                self.data['entries'][row['id']] = row
            changed = True
        if changed:
            self.save()

    def pending(self):
        return {k: deepcopy(r) for k, r in self.data['entries'].items() if r['state'] == 'pending'
                and (not self.catalog_managed or self.data['families'][r['family']].get('managed') == 'catalog')}

    def import_catalog(self, catalog):
        from .human_room_catalog import validate_catalog
        validate_catalog(catalog)
        changed = False
        for row in catalog['requests']:
            rid, room = row['id'], row['room_identity']
            if rid in self.data['entries']:
                original = self.data['entries'][rid]
                if original['config'] != row['config'] or original.get('room_identity') != room:
                    raise ValueError('Catalog changed an existing request')
                continue
            family = 'room-' + room
            existing = self.data['families'].get(family)
            if existing and existing.get('split') != row['split']:
                raise ValueError('Room split changed')
            if existing is None:
                self.data['families'][family] = dict(templates=[], generation=-1,
                    budget=20, managed='catalog', room_identity=room, split=row['split'])
            f = self.data['families'][family]
            f['generation'] = max(f['generation'], row['generation'])
            self.data['entries'][rid] = dict(deepcopy(row), family=family, state='pending')
            changed = True
        if changed:
            self.save()
        return changed

    def reserve(self, rid, session_id):
        row = self.data['entries'][rid]
        if row['state'] != 'pending':
            raise ValueError('Scene already assigned; refresh the available list')
        row.update(state='reserved', session_id=session_id, assigned_at=time.time())
        self.save()

    def finish(self, rid, *, session_id=None, outcome='closed', success=False, reason=None):
        """Consume successful exports and return interrupted sessions to the pool."""
        row = self.data['entries'].get(rid)
        if row is None or row['state'] == 'consumed':
            return
        if session_id is not None and row.get('session_id') != session_id:
            raise ValueError('Scene ownership mismatch')
        if session_id is not None and success is False:
            attempt = dict(session_id=session_id, outcome=outcome, ended_at=time.time())
            if reason:
                attempt['reason'] = str(reason)[:500]
            row.setdefault('attempts', []).append(attempt)
            row.update(state='pending', session_id=None, assigned_at=None)
            self.save()
            return
        row.update(state='rejected' if session_id is None else 'consumed',
                   outcome=outcome, ended_at=time.time())
        self.save()
        self.replenish()

    def reject_layout(self, rid, *, session_id=None, reason=''):
        """Operator rejected this object layout: retire it for every target
        that shares the same initial config. Consumed entries stay consumed."""
        row = self.data['entries'].get(rid)
        if row is None:
            return []
        if session_id is not None and row.get('session_id') not in (None, session_id):
            raise ValueError('Scene ownership mismatch')
        key = layout_key(row['config'])
        retired = []
        for other_id, other in self.data['entries'].items():
            if other['state'] in ('pending', 'reserved') and layout_key(other['config']) == key:
                if other['state'] == 'reserved' and other_id != rid:
                    continue
                other.update(state='rejected', outcome='operator_rejected_layout', rejection_reason=reason,
                             rejected_by_session=session_id, ended_at=time.time())
                retired.append(other_id)
        self.save()
        self.replenish()
        return retired

    def summary(self):
        return {state: sum(r['state'] == state for r in self.data['entries'].values())
                for state in ('pending', 'reserved', 'consumed', 'rejected')}
