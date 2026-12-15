"""Contact queries and sensor sampling for interactive collection."""
from __future__ import annotations
import numpy as np


def install_fast_contact(env):
    """Check contacts using cached geometry masks."""
    from robosuite.models.base import MujocoModel
    masks = {}

    def mask_of(geoms):
        if geoms is None:
            return None
        if isinstance(geoms, str):
            names = (geoms,)
        elif isinstance(geoms, MujocoModel):
            names = tuple(geoms.contact_geoms)
        else:
            names = tuple(geoms)
        model = env.sim.model
        key = (id(model), names)
        cached = masks.get(key)
        if cached is None:
            cached = np.zeros(model.ngeom, dtype=bool)
            known = {model.geom_id2name(g): g for g in range(model.ngeom)}
            for name in names:
                if name in known:
                    cached[known[name]] = True
            if len(masks) > 4096:
                masks.clear()
            masks[key] = cached
        return cached

    def check_contact(geoms_1, geoms_2=None):
        data = env.sim.data
        native = getattr(data, '_data', None)
        count = int(data.ncon)
        if native is None:
            import robosuite.utils.sim_utils as SU
            return SU.check_contact(sim=env.sim, geoms_1=geoms_1, geoms_2=geoms_2)
        if count == 0:
            return False
        first = mask_of(geoms_1)
        contacts = native.contact[:count]
        g1, g2 = contacts.geom1, contacts.geom2
        if geoms_2 is None:
            return bool(np.any(first[g1] | first[g2]))
        second = mask_of(geoms_2)
        return bool(np.any((first[g1] & second[g2]) | (second[g1] & first[g2])))

    env.check_contact = check_contact


def disable_native_observables(env):
    """Disable native observables during interactive recording."""
    disabled = []
    for name, observable in getattr(env, '_observables', {}).items():
        if observable.is_enabled():
            observable.set_enabled(False)
            disabled.append(name)
    return disabled


def install(env, ctrl):
    """Enable every fast path; returns a small report kept with the session."""
    install_fast_contact(env)
    disabled = disable_native_observables(env)
    ctrl._guard_per_control_step = True
    # Signature-indexed navigation caches are rebuilt on demand and are not
    # controller state; keep them out of the per-step replay checkpoint.
    # scene_admission / spawn_stands / _semantic_specs are frozen at scene
    # preparation on this path and already stored once in the episode manifest.
    ctrl._checkpoint_exclude = ('_nav_grid_cache', '_nav_soft_cache', '_nav_soft_last',
                                'scene_admission', 'spawn_stands', '_semantic_specs')
    return dict(schema='mm-interactive-fastpath/1', fast_contact=True,
                disabled_observables=len(disabled), guard_sampling='control_step',
                checkpoint_exclude=list(ctrl._checkpoint_exclude))


def pose_signature(env, body, decimals=4):
    data = env.sim.data
    return (tuple(np.round(np.asarray(data.get_body_xpos(body), float), decimals)),
            tuple(np.round(np.asarray(data.get_body_xquat(body), float), decimals)))


def region_cached(env, key, signature, calculate):
    """Cache containment by model and pose signature."""
    cache = getattr(env, '_mm_region_cache', None)
    model = env.sim.model
    if cache is None or cache[0] is not model:
        cache = (model, {})
        env._mm_region_cache = cache
    hit = cache[1].get(key)
    if hit is not None and hit[0] == signature:
        return hit[1]
    value = calculate()
    cache[1][key] = (signature, value)
    return value
