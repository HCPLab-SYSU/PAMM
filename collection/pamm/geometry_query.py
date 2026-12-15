"""Cache model indices and batch geometry queries at a fixed pose."""
from contextlib import contextmanager


def named_geometries(env, prefix):
    model = env.sim.model
    cache = getattr(env, '_mm_named_geometries', None)
    if cache is None or cache[0] is not model:
        cache = (model, {})
        env._mm_named_geometries = cache
    if prefix not in cache[1]:
        cache[1][prefix] = frozenset(g for g in range(model.ngeom)
            if (model.geom_id2name(g) or '').startswith(prefix))
    return cache[1][prefix]


@contextmanager
def geometry_queries(env):
    previous = getattr(env, '_mm_geometry_queries', None)
    env._mm_geometry_queries = {}
    try:
        yield
    finally:
        env._mm_geometry_queries = previous


def cached_query(env, key, calculate):
    cache = getattr(env, '_mm_geometry_queries', None)
    if cache is None:
        return calculate()
    if key not in cache:
        cache[key] = calculate()
    return cache[key]


def object_contacts(env, prefix):
    """Select relevant contacts in simulator order."""
    import numpy as np
    model, data = env.sim.model, env.sim.data
    gids = named_geometries(env, prefix)
    native = getattr(data, '_data', None)
    if native is None:
        return [c for c in data.contact[:int(data.ncon)] if c.geom1 in gids or c.geom2 in gids]
    topology = getattr(env, '_mm_contact_masks', None)
    if topology is None or topology[0] is not model:
        topology = (model, {})
        env._mm_contact_masks = topology
    if prefix not in topology[1]:
        mask = np.zeros(model.ngeom, dtype=bool)
        mask[list(gids)] = True
        topology[1][prefix] = mask
    def read():
        contacts = native.contact[:int(data.ncon)]
        mask = topology[1][prefix]
        ids = np.flatnonzero(mask[contacts.geom1] | mask[contacts.geom2])
        return [contacts[int(i)] for i in ids]
    return cached_query(env, ('object_contacts', prefix), read)
