"""Optional geometry queries on recorded states; fixed-graph task reference."""
from copy import copy
from functools import lru_cache
import json
import hashlib
import math
import os
from pathlib import Path
import time
import numpy as np

from .evaluation_metrics import object_cycles
from .planar_reference import complete_task_reference

DEFAULT_SPL_CACHE = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'pamm' / 'spl'


@lru_cache(maxsize=1)
def reference_revision():
    """Fingerprint the implementation and configuration used by geometry queries."""
    from .runtime import ROOT as root
    files = [*sorted((root/'pamm').rglob('*.py')), *sorted((root/'scripts').glob('*.py')),
             *sorted((root/'configs').glob('*.json'))]
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def geometry_identity(model):
    """Hash compiled collision geometry; random debug colours have no effect."""
    import mujoco
    digest = hashlib.sha256(mujoco.__version__.encode())
    for name in ('body_parentid', 'body_pos', 'body_quat', 'body_mass', 'body_inertia',
                 'jnt_type', 'jnt_bodyid', 'jnt_pos', 'jnt_axis', 'jnt_range', 'qpos0',
                 'geom_type', 'geom_bodyid', 'geom_pos', 'geom_quat', 'geom_size',
                 'geom_contype', 'geom_conaffinity', 'geom_dataid', 'geom_margin',
                 'mesh_vertadr', 'mesh_vertnum', 'mesh_vert', 'mesh_faceadr', 'mesh_facenum',
                 'mesh_face', 'hfield_size', 'hfield_nrow', 'hfield_ncol', 'hfield_data'):
        digest.update(name.encode())
        digest.update(np.asarray(getattr(model, name)).tobytes())
    return digest.hexdigest()


def cache_identity(metadata, names):
    settings = metadata['provenance']['environment']
    return dict(schema='mm-spl-cache/2', reference_model='planar_with_euclidean_fallback/1', revision=reference_revision(),
                initial_state_id=metadata['initial_state_id'], room_identity=metadata['room_identity'],
                geometry=metadata['evaluation_geometry_id'], robot=metadata.get('robot', 'PandaOmron'),
                homes={n: metadata['semantic_objects'][n]['home'] for n in sorted(names)},
                settings={k:v for k,v in settings.items() if k.startswith(('PAMM_', 'DEMO_'))
                          and k not in ('PAMM_ROOT', 'PAMM_RUN_SIM_TESTS')})


def cached_task_reference(identity, compute, cache_dir=DEFAULT_SPL_CACHE):
    """Persist complete results, including explicit unavailable-reference evidence."""
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = Path(cache_dir) / (key+'.json')
    if path.exists():
        value = json.loads(path.read_text())
        return dict(value['reference'], cache=dict(key=key, hit=True, path=str(path)))
    started = time.monotonic()
    reference = compute()
    value = dict(identity=identity, reference=reference, seconds=time.monotonic()-started)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f'.{time.monotonic_ns()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)
    return dict(reference, cache=dict(key=key, hit=False, path=str(path)))


def task_path(options, initial_cost, transfer):
    """Exact subset DP on the explicitly supplied candidate configuration graph."""
    names = sorted(options)
    if not names:
        return dict(length=0., order=[])
    if any(not options[n] for n in names):
        return dict(length=None, order=[], reason='no_feasible_pick_place_configuration')
    nodes = [(n, i) for n in names for i in range(len(options[n]))]
    bit = {n: 1 << i for i, n in enumerate(names)}
    full = (1 << len(names))-1

    @lru_cache(None)
    def visit(mask, previous):
        if mask == full:
            return 0., ()
        best = (math.inf, ())
        for node in nodes:
            name, index = node
            if mask & bit[name]:
                continue
            approach = initial_cost[node] if previous is None else transfer[previous, node]
            tail, order = visit(mask | bit[name], node)
            cost = approach + options[name][index]['carry_cost'] + tail
            if cost < best[0]:
                best = cost, (node,) + order
        return best
    value, order = visit(0, None)
    return dict(length=value if math.isfinite(value) else None, order=list(order),
                reason=None if math.isfinite(value) else 'disconnected_reference_graph')


def stands(env, name):
    from .scene_placement import LayoutSampler
    from .pick_approach import geometric_grasp_stands, usable_grasp_stand
    from .admitted_pose import valid_entry
    from .motion_primitives import container_place_target
    from .navigation_cost import destination_stands
    ctrl, spec = env.ctrl, env.specs[name]
    position = ctrl.obj_pos(name+'_main')
    sampler = LayoutSampler(ctrl.env, ctrl, list(env.specs.values()))
    entry = getattr(ctrl, 'spawn_stands', {}).get(name+'_main')
    reusable = valid_entry(ctrl, name+'_main', entry) and usable_grasp_stand(position, entry['stand'])
    picks = [np.asarray(entry['stand'])] if reusable else geometric_grasp_stands(sampler, position)
    fixture = env.fixtures[spec['home']]
    destination = ctrl.obj_pos('c_tray_main') if spec['home'] == 'tray' else container_place_target(ctrl.env, fixture)
    homes = destination_stands(ctrl, destination, fixture)
    return picks, homes, destination, entry if reusable else None


def navigation_errors(env, segments, restore):
    from .navigation_cost import translation_options, path_length
    results = []
    for segment in segments:
        restore(segment['start'])
        picks, homes, _, _ = stands(env, segment['obj'])
        goals = picks if segment['kind'] == 'approach' else homes
        restore(segment['end'])
        start = env.ctrl.obj_pos('mobilebase0_base')[:2].copy()
        held = getattr(env.ctrl, '_observed_held_body', None)
        paths = []
        for goal in goals:
            _, path = translation_options(env.ctrl, goal, body=held)
            length = path_length(start, path)
            if math.isfinite(length):
                paths.append(dict(distance=length, goal=np.asarray(goal).tolist(), path=[np.asarray(p).tolist() for p in path]))
        best = min(paths, key=lambda r:r['distance']) if paths else None
        results.append(dict(segment, error_m=best['distance'] if best else None, reference=best,
                            reason=None if best else 'no_reachable_goal_stand'))
    return results


def restore_boundary(env, ctrl, arrays, index):
    from .replay_state import restore_physics, restore_controller
    checkpoint = dict(state=arrays['replay_states'][index], controller=str(arrays['replay_controller'][index]),
                      state_spec=int(arrays['replay_state_spec']))
    restore_physics(env, checkpoint)
    restore_controller(ctrl, checkpoint)
    ctrl._nav_grid_cache = {}
    ctrl._nav_soft_cache = {}


def cycle_references(starts, restore, planner):
    """Measure candidate routes at the start of each physical object cycle."""
    from .live_planner import LivePlanner
    from .interactive_env import jsonable
    from .sim_state import preview_motion
    cycles = {}
    for index in starts:
        restore(index)
        with preview_motion(planner.ctrl):
            candidates = {n: LivePlanner.route(planner, n) for n in planner.specs if not planner.home(n)}
        routes = jsonable(candidates)
        cycles[str(index)] = dict(costs={n: row.get('cost') for n, row in routes.items()}, routes=routes)
    return cycles


def build_references(metadata, rows, arrays, directory, *, env=None, spl=False, ne=False,
                     spl_cache=DEFAULT_SPL_CACHE):
    from .sim_state import preview_motion
    names, cycles, _, segments, _ = object_cycles(metadata['initial_component_states'], rows)
    starts = sorted({c['start'] for c in cycles.values()})
    result = dict(cycles={})
    if not starts and not spl and not (ne and segments):
        if ne:
            result['ne'] = []
        return result
    owned = env is None
    if owned:
        from .policy_contract import open_env
        from .replay_state import model_binary
        import base64, zlib
        env, _, _ = open_env(metadata['request'], metadata.get('contact_responses', ['annotate_v2'])[0])
        manifest = json.loads(str(arrays['replay_model_json']))
        binary = model_binary(manifest, directory)
        manifest.pop('binary_artifact', None)
        manifest['binary_zlib_base64'] = base64.b64encode(zlib.compress(binary, 1)).decode()
        env._replace_native_model(manifest)

    def restore(index):
        restore_boundary(env.env, env.ctrl, arrays, index)

    started = time.monotonic()
    planner = env.ctrl._live_planner
    neutral = copy(planner)
    neutral.target = 'G'
    env.ctrl._live_planner = neutral
    try:
        with env._settings(), preview_motion(env.ctrl):
            result['cycles'] = cycle_references(starts, restore, neutral)
            if spl:
                restore(0)
                metadata = dict(metadata, evaluation_geometry_id=geometry_identity(env.env.sim.model))
                result['spl'] = cached_task_reference(cache_identity(metadata, names),
                    lambda: complete_task_reference(env, names), spl_cache)
            if ne:
                result['ne'] = navigation_errors(env, segments, restore)
    finally:
        env.ctrl._live_planner = planner
        if owned:
            env.close()
    result['seconds'] = time.monotonic()-started
    return result
