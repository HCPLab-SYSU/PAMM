"""Parallel admission of human rooms with independent object layouts (v2).

Each room candidate (kitchen = env seed) gets one object layout per conflict
pair. A layout draws its own composition (``pamm.human_episode``), a random
robot spawn (``robot_aug_seed``) and must pass ``scripts.probe_human_room``
including ``conflict_pair_not_distinct``. Passed layouts are appended to a
catalog the teleop server imports (schema mm-human-room-catalog/1 with
layout_schema mm-human-layouts/2). One writer per root (writer.lock).

  python -m scripts.screen_rooms_v2 --root DIR --registry configs/interactive/room_registry_v2_4obj.json \
      --parallel 1
"""
from __future__ import annotations
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from pamm.collection_schedule import atomic_manifest
from pamm.human_room_catalog import LAYOUT_V2, SCHEMA, validate_catalog
from pamm.human_episode import CONFLICTS, sample_episode
from pamm.scene_preheat import code_digest
from pamm.preference_labels import canonical_record, conflict as canonical_conflict

ROOT = Path(__file__).resolve().parents[1]
NAMES = {4: '四物', 5: '五物', 6: '六物'}


def candidates(registry):
    """Yield rooms from candidate_rooms in the configured order, or from the configured contiguous
    range.
    """
    if registry.get('candidate_rooms'):
        return [dict(id=row['id'], env_seed=int(row['env_seed']), split=row['split'], layouts={}, attempts=0)
                for row in registry['candidate_rooms']]
    source = registry['candidate_range']
    rows = []
    for i in range(source['count']):
        rows.append(dict(id=f"r{source['start'] + i}", env_seed=source['start'] + i,
                         split='test' if i < source.get('test_candidates', 0) else 'train',
                         layouts={}, attempts=0))
    return rows


def layout_config(registry, row, conflict, attempt):
    conflict = canonical_conflict(conflict)
    template = canonical_record(json.loads((ROOT / registry['base_template']).read_text()))
    n = registry['n_tidy']
    from pamm.collection_contract import object_seed_for
    object_seed = object_seed_for(n, row['env_seed'] % 100000 * 1000 + CONFLICTS.index(conflict) * 50 + attempt)
    episode = sample_episode(n, conflict, object_seed)
    config = dict(schema=template['schema'], max_steps=template.get('max_steps', 14000) + 3000 * (n - 4),
                  n_tidy=n, target='G', guidance=True, require_distinct_conflict=True,
                  seeds=dict(env_seed=row['env_seed'], object_seed=object_seed, object_aug_seed=None,
                             robot_aug_seed=object_seed % 100_000_000 * 31 + 7 if registry.get('spawn') == 'random' else None),
                  episode=episode)
    return config


def next_layout(registry, row):
    """(conflict, attempt) to try next for this room, or None if finished."""
    budget = registry.get('tries_per_layout', 4)
    for conflict in registry.get('conflicts', CONFLICTS):
        cell = row['layouts'].get(conflict, dict(tries=0, passed=False))
        if cell['passed']:
            continue
        if cell['tries'] >= budget:
            continue
        return conflict, cell['tries']
    return None


def room_open(row, registry):
    """A room stays open until it has a layout per conflict or runs out of tries."""
    if row.get('terminal'):
        return False
    if not row.get('room_identity') and row['attempts'] >= registry.get('room_probe_budget', 4):
        return False
    return next_layout(registry, row) is not None


def admitted_counts(state):
    counts = dict(train=0, test=0)
    for row in state['candidates']:
        if row.get('room_identity'):
            counts[row['split']] += 1
    return counts


def choose(state, registry, inflight):
    busy = {a['id'] for a in inflight}
    goals = registry['goals']
    counts = admitted_counts(state)
    pending_new = {split: sum(1 for a in inflight if a.get('new_room') and a['split'] == split) for split in goals}
    # Finish admitted rooms first (their remaining conflict layouts).
    for row in state['candidates']:
        if row['id'] not in busy and row.get('room_identity') and room_open(row, registry):
            return row
    for row in state['candidates']:
        if row['id'] in busy or row.get('room_identity') or not room_open(row, registry):
            continue
        if counts[row['split']] + pending_new[row['split']] >= goals[row['split']]:
            continue
        return row
    return None


def run_worker(active, gpu, timeout):
    evidence = Path(active['evidence'])
    command = [sys.executable, '-u', '-m', 'scripts.probe_human_room', '--config', str(evidence / 'config.json'),
               '--output', str(evidence)]
    environment = {**os.environ, 'MUJOCO_GL': 'egl',
                   'PYOPENGL_PLATFORM': 'egl', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                   'MKL_NUM_THREADS': '1'}
    if gpu is not None:
        environment.update(CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu)
    started = time.monotonic()
    with (evidence / 'worker.log').open('ab') as log:
        process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, cwd=ROOT)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    path = evidence / 'result.json'
    if path.exists():
        return json.loads(path.read_text())
    result = dict(passed=False, reasons=['attempt_timeout_or_worker_failure'], exit_code=process.returncode,
                  elapsed_seconds=time.monotonic() - started)
    atomic_manifest(path, result)
    return result


def commit(state, catalog, registry, active, result):
    row = next(r for r in state['candidates'] if r['id'] == active['id'])
    cell = row['layouts'].setdefault(active['conflict'], dict(tries=0, passed=False))
    cell['tries'] += 1
    record = dict(id=row['id'], conflict=active['conflict'], attempt=active['attempt'], generation=active['generation'],
                  passed=bool(result.get('passed')), reasons=result.get('reasons', []),
                  first_decisions=result.get('first_decisions'), elapsed_seconds=result.get('elapsed_seconds'),
                  room_identity=result.get('room_identity'), evidence=active['evidence'])
    if result.get('passed'):
        room = result['room_identity']
        rooms = validate_catalog(catalog)
        counts = admitted_counts(state)
        if row.get('room_identity') is None:
            if room in rooms:
                record.update(passed=False, reasons=['duplicate_actual_room'])
                row['terminal'] = 'duplicate_room'
            elif row['split'] == 'test' and room in set(registry.get('test_exclusions', [])):
                record.update(passed=False, reasons=['test_room_previously_used'])
                row['terminal'] = 'split_excluded'
            elif counts[row['split']] >= registry['goals'][row['split']]:
                record.update(passed=False, reasons=['room_quota_filled'])
                row['terminal'] = 'quota_filled'
            else:
                row['room_identity'] = room
        elif row['room_identity'] != room:
            record.update(passed=False, reasons=['room_identity_changed'])
            row['terminal'] = 'room_identity_changed'
        if record['passed']:
            cell['passed'] = True
            cell['generation'] = active['generation']
            n = registry['n_tidy']
            config = deepcopy(active['config'])
            config.update(expected_room_identity=room, expected_initial_state_id=result['initial_state_id'],
                          split=row['split'])
            config.pop('require_distinct_conflict', None)
            for target in result['supported_preferences']:
                cfg = dict(deepcopy(config), target=target)
                catalog['requests'].append(dict(
                    id=f"human-v2-{n}obj-{row['id']}-{active['conflict']}-{target}",
                    label=f"房间 {row['id']} · {NAMES.get(n, n)} · {active['conflict']} · 目标 {target} · 无吸附",
                    config=cfg, generation=active['generation'], room_identity=room, split=row['split'],
                    admission_revision=catalog['revision'], conflict=active['conflict'],
                    evidence=active['evidence'], first_decisions=result.get('first_decisions')))
            validate_catalog(catalog)
    state['attempts'].append(record)
    state['inflight'] = [a for a in state['inflight'] if a['evidence'] != active['evidence']]
    state['room_counts'] = admitted_counts(state)
    state['layouts_passed'] = sum(c.get('passed', False) for r in state['candidates'] for c in r['layouts'].values())
    state['updated_at'] = time.time()
    return record


def run(args):
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / 'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registry = canonical_record(json.loads(args.registry.read_text()))
        if registry.get('schema') != 'mm-human-room-registry/v2':
            raise ValueError('Expected a v2 room registry')
        revision = code_digest(ROOT)
        state_path, catalog_path = args.root / 'screening.json', args.root / 'catalog.json'
        if state_path.exists():
            state = canonical_record(json.loads(state_path.read_text()))
            if state['revision'] != revision and not args.allow_revision_change:
                raise ValueError('Physical screening code changed; start a new root')
            if state['registry'] != registry:
                raise ValueError('Registry changed; start a new root')
        else:
            state = dict(schema='mm-human-room-screening/2', revision=revision, registry=registry,
                         candidates=candidates(registry), attempts=[], inflight=[], started_at=time.time())
        catalog = (canonical_record(json.loads(catalog_path.read_text())) if catalog_path.exists() else
                   dict(schema=SCHEMA, layout_schema=LAYOUT_V2, revision=revision, goals=registry['goals'],
                        max_generation=200, n_tidy=registry['n_tidy'], requests=[], created_at=time.time()))
        validate_catalog(catalog, catalog['revision'])
        for active in list(state['inflight']):
            path = Path(active['evidence']) / 'result.json'
            result = json.loads(path.read_text()) if path.exists() else dict(
                passed=False, reasons=['worker_ownership_uncertain_after_restart'])
            commit(state, catalog, registry, active, result)
        atomic_manifest(catalog_path, catalog)
        atomic_manifest(state_path, state)
        from pamm.interactive_scoring import available_memory_gib
        futures, slots = {}, args.parallel
        with ThreadPoolExecutor(max_workers=slots) as executor:
            while True:
                stopping = (args.root / 'STOP').exists()
                while not stopping and len(futures) < slots:
                    if available_memory_gib() < args.min_free_ram_gib:
                        state['status'] = 'resource_wait'
                        break
                    row = choose(state, registry, state['inflight'])
                    if row is None:
                        break
                    conflict, attempt = next_layout(registry, row)
                    generation = row['attempts']
                    evidence = args.root / 'attempts' / row['id'] / f'{generation:03d}_{conflict}_{attempt}'
                    evidence.mkdir(parents=True, exist_ok=False)
                    try:
                        config = layout_config(registry, row, conflict, attempt)
                    except ValueError as exc:
                        cell = row['layouts'].setdefault(conflict, dict(tries=0, passed=False))
                        cell['tries'] += 1
                        row['attempts'] += 1
                        state['attempts'].append(dict(id=row['id'], conflict=conflict, attempt=attempt,
                                                      passed=False, reasons=['composition: ' + str(exc)]))
                        continue
                    atomic_manifest(evidence / 'config.json', config)
                    gpu = args.gpus[len(futures) % len(args.gpus)]
                    active = dict(id=row['id'], split=row['split'], conflict=conflict, attempt=attempt,
                                  generation=generation, evidence=str(evidence), config=config, gpu=gpu,
                                  new_room=not row.get('room_identity'))
                    row['attempts'] += 1
                    state['inflight'].append(active)
                    state['status'] = 'screening'
                    atomic_manifest(state_path, state)
                    futures[executor.submit(run_worker, active, gpu, args.attempt_timeout)] = active
                if not futures:
                    counts = admitted_counts(state)
                    state['status'] = 'stopped' if stopping else (
                        'complete' if counts == registry['goals'] and choose(state, registry, []) is None
                        else 'candidate_budget_exhausted' if choose(state, registry, []) is None else 'resource_wait')
                    atomic_manifest(state_path, state)
                    if stopping or state['status'] in ('complete', 'candidate_budget_exhausted'):
                        break
                    time.sleep(5)
                    continue
                done, _ = wait(futures, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    active = futures.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = dict(passed=False, reasons=['coordinator_error: ' + str(exc)])
                    record = commit(state, catalog, registry, active, result)
                    atomic_manifest(catalog_path, catalog)
                    atomic_manifest(state_path, state)
                    print(json.dumps(dict(room=record['id'], conflict=record['conflict'], attempt=record['attempt'],
                                          passed=record['passed'], reasons=record['reasons'],
                                          rooms=state['room_counts'], layouts=state['layouts_passed']),
                                     ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--parallel', type=int, default=8)
    parser.add_argument('--gpus', nargs='+', default=[None],
                        help='Assign GPU indices to workers. By default, workers inherit the CUDA and EGL settings.')
    parser.add_argument('--min-free-ram-gib', type=float, default=40.)
    parser.add_argument('--attempt-timeout', type=float, default=900.)
    parser.add_argument('--allow-revision-change', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
