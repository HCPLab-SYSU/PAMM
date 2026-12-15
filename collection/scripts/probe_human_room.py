"""Check room geometry and initial preference actions."""
import argparse
from copy import deepcopy
from itertools import combinations
import json
import os
from pathlib import Path
import time

from pamm.collection_schedule import atomic_manifest


def first_decisions_by_target(env):
    """The planner's first (kind, object) for each target from this state.

    Decisions are planned on copies of the preference history; the physical
    state is not touched (checked by the caller's identity comparison)."""
    from pamm.live_planner import LivePlanner
    from pamm.scene_setup import _which_counter
    result = {}
    for target in 'FCGS':
        try:
            planner = LivePlanner(env.ctrl, env.specs, env.fixtures, target, deepcopy(env.reader.component_history),
                                  surface_at=lambda xy: _which_counter(env.env, xy))
            planner.route = env._guidance_route
            action = planner.next_action()
            result[target] = list(action) if action else None
        except Exception as exc:
            result[target] = None
            result.setdefault('errors', {})[target] = f'{type(exc).__name__}: {exc}'[:300]
    return result


def run(config, output):
    from pamm.interactive_env import PreferenceTidyEnv, jsonable
    from pamm.preference_components import DELTA, safety_home_gains
    from pamm.preference_tables import affinity, clash
    from pamm.stage_preflight import stage_targets
    from pamm.stage_semantics import are_mates
    from pamm.scene_setup import _which_counter
    from pamm.initial_state import identity
    from pamm.scene_preheat import code_digest
    import numpy as np
    from pamm.preference_labels import canonical_record
    config = canonical_record(config)
    cfg = deepcopy(config)
    # Target-neutral construction; all four targets receive the same physical state.
    cfg.update(target='G', guidance=False, grasp_assist=False,
               preference_scoring='deferred', human_contact_response='annotate_v2')
    started = time.monotonic()
    env = PreferenceTidyEnv(cfg)
    result = dict(schema='mm-human-room-admission/1', config=config, passed=False,
                  revision=code_digest(Path(__file__).resolve().parents[1]), started_at=time.time(),
                  physical_grasp_verified=None, physical_transport_verified=None)
    try:
        env.reset()
        result['reset_seconds'] = time.monotonic() - started
        result.update(room_identity=env.room_identity, initial_state_id=env.initial_state_id,
            assets=env.ctx['assets_used'], admission=getattr(env.ctrl, 'scene_admission', None))
        specs, states, ctrl = env.specs, env.states, env.ctrl
        positions = {n: np.asarray(s['pos']) for n, s in states.items()}
        homes = {n: s['home'] is True for n, s in states.items()}
        routes = {n: env._guidance_route(n) for n in specs}
        stage, diagnostics = {}, {}
        for target in 'FC':
            rows, diagnostics[target] = [], {}
            for name in specs:
                mates = [peer for peer in specs if not homes[peer] and are_mates(specs, target, name, peer)]
                if homes[name] or not mates:
                    continue
                diagnostics[target][name] = []
                for row in stage_targets(ctrl, specs, target, name, mates, positions, homes,
                        lambda xy: _which_counter(env.env, xy), history=env.reader.component_history,
                        limit=1, diagnostics=diagnostics[target][name]):
                    rows.append(dict(object=name, mates=mates, **row))
            stage[target] = rows
        relations = [dict(objects=[a,b], category=specs[a]['group']==specs[b]['group'],
            affinity=affinity(specs[a]['asset'], specs[b]['asset']),
            clash=clash(specs[a]['asset'], specs[b]['asset']),
            distance=float(np.linalg.norm(positions[a]-positions[b])))
            for a,b in combinations(sorted(specs),2)]
        risk_modes = []
        if any((s.get('hazard') or s.get('fragile')) and not homes[n] for n,s in specs.items()):
            risk_modes.append('intrinsic')
        if any(r['clash'] and r['distance'] < DELTA for r in relations):
            risk_modes.append('clash')
        gains = safety_home_gains(specs, states, [tuple(r['objects']) for r in relations if r['clash']])
        supported = ['G'] + [p for p in 'FC' if stage[p]] + (['S'] if risk_modes else [])
        missing_routes = [n for n,r in routes.items() if r.get('cost') is None]
        reasons = [f'no_legal_{p}_stage' for p in 'FC' if not stage[p]]
        if not risk_modes:
            reasons.append('no_initial_safety_opportunity')
        if missing_routes:
            reasons.append('no_geometric_home_route')
        from pamm.assist import HEADROOM_MIN, headroom
        low = {}
        for name in specs:
            if homes[name]:
                continue
            _, high = ctrl._obj_z_range(name + '_main')
            room = headroom(env, name, np.r_[positions[name][:2], positions[name][2] + high])
            if room is not None and room < HEADROOM_MIN:
                low[name] = round(float(room), 3)
        result['low_headroom'] = low
        if low:
            reasons.append('object_under_low_headroom')
        first_decisions = first_decisions_by_target(env)
        result['first_decisions'] = first_decisions
        pair = (config.get('episode') or {}).get('scene_conflict_pair')
        if config.get('require_distinct_conflict') and pair and len(pair) == 2:
            a, b = pair
            if first_decisions.get(a) is None or first_decisions.get(a) == first_decisions.get(b):
                reasons.append('conflict_pair_not_distinct')
        result['distinct_first_decisions'] = len({json.dumps(first_decisions.get(t)) for t in 'FCGS'})
        if identity(env.ctx, env.room_identity)[0] != env.initial_state_id:
            raise RuntimeError('Admission inspection changed the physical initial state')
        result.update(passed=not reasons, reasons=reasons, supported_preferences=supported,
            opportunity=dict(stage=stage, stage_diagnostics=diagnostics, relations=relations,
                risk_modes=risk_modes, safety_gains=gains, routes=routes, missing_routes=missing_routes,
                semantic_objects=specs, actual_states=states,
                physical_stage_preview_required=False, physical_execution_feasibility='unknown'))
        if result['passed']:
            from PIL import Image
            top = env.render_views(size=448)['top']
            if float(np.std(top)) < 2:
                raise RuntimeError('Admission thumbnail is blank')
            Image.fromarray(top).save(output/'top.jpg')
            result['thumbnail'] = 'top.jpg'
    except Exception as exc:
        result.update(passed=False, error_type=type(exc).__name__,
                      error=str(exc)[:1500], reasons=['preparation_or_inspection_failed'])
    finally:
        env.close()
        result['elapsed_seconds'] = time.monotonic()-started
        atomic_manifest(output/'result.json', jsonable(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ.setdefault('MUJOCO_GL','egl')
    os.environ.setdefault('PYOPENGL_PLATFORM','egl')
    os.environ['PAMM_GRASP_ASSIST'] = '0'
    run(json.loads(args.config.read_text()), args.output)


if __name__ == '__main__':
    main()
