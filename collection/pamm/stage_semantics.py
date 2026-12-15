"""Semantic stage mates and keys, independent of shared storage destinations."""
from .preference_components import connected
from .preference_tables import affinity


def component_gain(specs, target, positions, name, destination, homes=None, history=None,
                   *, support_at=None, annotate=None):
    """Estimate the component score change for a stable release at the destination using a copy of
    the observed history.
    """
    from copy import deepcopy
    from .preference_components import ComponentHistory
    from .preference_tables import clash
    if target not in ('F', 'C'):
        return 0.0
    baseline = deepcopy(history) if history is not None else ComponentHistory(
        list(specs.values()), affinity, clash)
    states = {n: dict(pos=list(pos), home=bool((homes or {}).get(n, False)),
                      stable=True, released=True, support='surface') for n, pos in positions.items()}
    for state in states.values():
        state.update(support_at(state['pos']) if support_at else {})
    if annotate:
        annotate(states)
    before = baseline.observe(states)[target]
    states[name] = {**states[name], 'pos': list(destination), 'home': False}
    states[name].update(support_at(destination) if support_at else {})
    if annotate:
        annotate(states)
    after = baseline.observe(states)[target]
    return float(after - before) if before is not None and after is not None else 0.0


def mate_target(position, mate_position):
    """Nominal candidate only; executor still checks footprint and support."""
    import numpy as np
    position, mate_position = np.asarray(position), np.asarray(mate_position)
    direction = position[:2] - mate_position[:2]
    distance = float(np.linalg.norm(direction))
    xy = mate_position[:2] + .18 * (direction / distance if distance > .01 else np.array([1., 0.]))
    return np.array([xy[0], xy[1], position[2]])


def stage_groups(specs, target):
    from .preference_labels import preference
    target = preference(target)
    if target not in ("F", "C", "S", "G"):
        raise ValueError("A single target preference is required")
    if target in ("G", "S"):
        return {name: (target, name) for name in specs}
    if target == "C":
        return {name: ("C", obj["group"]) for name, obj in specs.items()}
    edges = [(a, b) for a in specs for b in specs if a < b and
             affinity(specs[a].get("asset", ""), specs[b].get("asset", ""))]
    return {name: ("F", tuple(sorted(group))) for group in connected(specs, edges) for name in group}


def are_mates(specs, target, a, b):
    if a == b or a not in specs or b not in specs:
        return False
    if target == "F":
        return affinity(specs[a].get("asset", ""), specs[b].get("asset", ""))
    return target == "C" and specs[a]["group"] == specs[b]["group"]
