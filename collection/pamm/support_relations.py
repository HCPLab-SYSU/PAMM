"""Physical support identity and barriers shared by scoring and stage prediction."""
from itertools import combinations
import numpy as np


def common_support(a, b):
    return bool(a.get('support') and a['support'] == b.get('support') and
                a.get('support_z') is not None and b.get('support_z') is not None and
                abs(a['support_z']-b['support_z']) <= .03)


def segment_box(start, end, bounds):
    """Closed segment/AABB intersection, including parallel coordinate axes."""
    start, end, bounds = map(lambda x: np.asarray(x, float), (start, end, bounds))
    lo, hi = 0., 1.
    for axis, delta in enumerate(end-start):
        if abs(delta) < 1e-12:
            if not bounds[0, axis] <= start[axis] <= bounds[1, axis]:
                return False
        else:
            t0, t1 = sorted((float(bounds[0, axis]-start[axis])/delta,
                             float(bounds[1, axis]-start[axis])/delta))
            lo, hi = max(lo, t0), min(hi, t1)
            if lo > hi:
                return False
    return True


def support_owner(env, geom_name):
    for name in sorted(env.fixtures, key=len, reverse=True):
        if geom_name.startswith(name+'_'):
            return 'fixture:'+name
    for name in env.objects:
        if geom_name.startswith(name+'_'):
            return 'object:'+name
    return None


def predicted_support(env, surface_at, position):
    name = surface_at(np.asarray(position)[:2]) if surface_at is not None else None
    if name is None:
        return dict(support=None, support_z=None)
    points = np.asarray(env.fixtures[name].get_ext_sites(all_points=True, relative=False))
    return dict(support='fixture:'+name, support_z=float(points[:, 2].max()))


def annotate_barriers(env, states):
    """Conservatively exclude walls/dividers between same-surface neighbours.

    Only fixture collision geometry participates; robot and tidy objects cannot
    change a semantic score merely by passing between two supported objects.
    Native-model-bound topology is cached, but articulated poses are read live.
    """
    from .scene_placement import geom_bounds
    model, data = env.sim.model, env.sim.data
    cached = getattr(env, '_mm_support_topology', None)
    if cached is None or cached[0] is not model:
        prefixes = tuple(n+'_' for n in env.fixtures)
        ids = [g for g in range(model.ngeom)
               if (model.geom_contype[g] or model.geom_conaffinity[g]) and
               (model.geom_id2name(g) or '').startswith(prefixes)]
        env._mm_support_topology = (model, ids)
    else:
        ids = cached[1]
    for state in states.values():
        state['blocked_peers'] = []
    boxes = {}
    ids = np.asarray(ids, dtype=int)
    centres = data.geom_xpos[ids]
    radii = np.array(model.geom_rbound[ids], copy=True)
    # geom_bounds deliberately uses radius + projected half-height for both
    # capsules and cylinders. Enclose that conservative box as well as the
    # actual shape, so pruning cannot change the original barrier result.
    elongated = np.isin(model.geom_type[ids], (3, 5))
    radii[elongated] = np.maximum(radii[elongated],
        model.geom_size[ids[elongated],0]+model.geom_size[ids[elongated],1])
    radii = radii[:, None]
    for a, b in combinations(states, 2):
        sa, sb = states[a], states[b]
        if not common_support(sa, sb):
            continue
        start, end = np.asarray(sa['pos'], float).copy(), np.asarray(sb['pos'], float).copy()
        start[2] = end[2] = max(sa['support_z'], sb['support_z'])+.03
        low, high = np.minimum(start, end), np.maximum(start, end)
        possible = ~(np.any(centres+radii < low, axis=1) | np.any(centres-radii > high, axis=1))
        for gid in ids[possible]:
            if gid not in boxes:
                boxes[gid] = geom_bounds(model, data, gid)
            if segment_box(start, end, boxes[gid]):
                sa['blocked_peers'].append(b)
                sb['blocked_peers'].append(a)
                break


def prediction_context(env, surface_at):
    return dict(support_at=lambda position: predicted_support(env, surface_at, position),
                annotate=lambda states: annotate_barriers(env, states))
