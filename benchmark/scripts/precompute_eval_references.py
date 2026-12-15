"""Precompute one SPL reference per fixed physical initial state."""
import argparse
from copy import copy
import json
from pathlib import Path
import time

from pamm.evaluation_metrics import object_cycles
from pamm.evaluation_reference import (DEFAULT_SPL_CACHE, cache_identity, cached_task_reference,
    complete_task_reference, geometry_identity, reference_revision)
from pamm.policy_contract import load_requests, open_env, scene_prompt


def precompute(row, cache_dir):
    from pamm.runtime import provenance
    from pamm.sim_state import preview_motion
    started = time.monotonic()
    env, _, _ = open_env(row['config'], 'annotate_v2')
    reset_seconds = time.monotonic() - started
    try:
        names, *_ = object_cycles(env._initial_component_states, [])
        planner = env.ctrl._live_planner
        neutral = copy(planner)
        neutral.target = 'G'
        env.ctrl._live_planner = neutral
        with env._settings(), preview_motion(env.ctrl):
            metadata = dict(initial_state_id=env.initial_state_id, room_identity=env.room_identity,
                semantic_objects=env.specs, robot=env.robot, provenance=provenance(),
                evaluation_geometry_id=geometry_identity(env.env.sim.model))
            reference = cached_task_reference(cache_identity(metadata, names),
                lambda: complete_task_reference(env, names), cache_dir)
        return dict(initial_state_id=env.initial_state_id, room_identity=env.room_identity,
            prompt=scene_prompt(env), reference=reference['cache'], length=reference['length'],
            reason=reference.get('reason'), reference_kind=reference['reference_kind'],
            fallback_reason=reference.get('fallback_reason'), objects=len(names),
            feasible_objects=sum(bool(v) for v in reference['candidates'].values()),
            reset_seconds=reset_seconds, total_seconds=time.monotonic()-started)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', action='append', required=True)
    parser.add_argument('--spl-cache', type=Path, default=DEFAULT_SPL_CACHE)
    parser.add_argument('--out', type=Path, required=True, help='resumable case-to-cache index')
    parser.add_argument('--shard', default='0/1', help='i/n: partition unique physical states')
    args = parser.parse_args()
    rows = load_requests(args.catalog)
    states = {}
    for row in rows:
        states.setdefault(row['config']['expected_initial_state_id'], []).append(row)
    index, count = map(int, args.shard.split('/'))
    selected = list(states.items())[index::count]
    result = dict(schema='mm-spl-cache-index/2', revision=reference_revision(), states={})
    if args.out.exists():
        previous = json.loads(args.out.read_text())
        if previous['revision'] == result['revision']:
            result['states'] = previous['states']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for state, cases in selected:
        if state in result['states'] and Path(result['states'][state]['reference']['path']).exists():
            print(json.dumps(dict(state=state, status='cached')), flush=True)
            continue
        print(json.dumps(dict(request=cases[0]['id'], status='computing')), flush=True)
        entry = precompute(cases[0], args.spl_cache)
        entry['cases'] = [row['id'] for row in cases]
        result['states'][state] = entry
        temporary = args.out.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        temporary.replace(args.out)
        print(json.dumps(entry), flush=True)


if __name__ == '__main__':
    main()
