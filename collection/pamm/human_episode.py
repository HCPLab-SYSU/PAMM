"""Sample object groups, homes and zones from the layout's conflict pair. The object seed selects
admissible variants and a composition with the requested affinity, category and hazard
relations.
"""
from __future__ import annotations
from itertools import combinations
import json
import random
from functools import lru_cache

from .preference_labels import CONFLICTS, conflict as canonical_conflict
SCHEMA = 'mm-human-episode/1'
from .runtime import ROOT


@lru_cache(maxsize=1)
def carry_exclusions():
    """Load excluded variants and categories for one-handed transport."""
    path = ROOT / 'configs' / 'carry_exclusions.json'
    if not path.exists():
        return frozenset(), frozenset()
    data = json.loads(path.read_text())
    return frozenset(data.get('variants', [])), frozenset(data.get('categories', []))


def variant_pool(category):
    from .asset_variants import admissible_variant, allowed_variants
    variants, categories = carry_exclusions()
    if category in categories:
        return []
    return sorted(v for v in allowed_variants() if v.split('/')[1] == category
                  and admissible_variant(v) and v not in variants)


def category_pool(group):
    from .asset_semantics import GROUPS
    return [c for c in GROUPS[group] if variant_pool(c)]


def _risk_pair(objects, clash):
    """A clashing pair that can start on one counter (same source zone)."""
    for a, b in combinations(objects, 2):
        if not clash(a['asset'], b['asset']):
            continue
        if a['zone'] == b['zone']:
            return a, b
        for first, second in ((a, b), (b, a)):
            if first['zone'] != second['home_zone']:
                second['zone'] = first['zone']
                return first, second
    return None


def sample_episode(n_tidy, conflict, object_seed, max_draws=400):
    """Deterministic episode dict for PreferenceTidyEnv (explicit assets)."""
    from .generator import sample_slots
    from .asset_semantics import HAZARD
    from .preference_tables import affinity, clash
    conflict = canonical_conflict(conflict)
    if conflict not in CONFLICTS:
        raise ValueError('Unknown conflict pair')
    base = sample_slots(n_tidy, conflict, random.Random(object_seed))
    rng = random.Random(object_seed * 7919 + 17)
    for draw in range(max_draws):
        objects = [dict(row) for row in base]
        used = {}
        for row in objects:
            pool = category_pool(row['group'])
            if not pool:
                raise ValueError(f"No carryable category left in group {row['group']}")
            fresh = [c for c in pool if c not in used.values()] or pool
            row['asset'] = rng.choice(fresh)
            used[row['name']] = row['asset']
        affinity_pairs = [(a['name'], b['name']) for a, b in combinations(objects, 2) if affinity(a['asset'], b['asset'])]
        if not affinity_pairs:
            continue
        relations = []
        hazard = [o['name'] for o in objects if o['asset'] in HAZARD]
        risk = None
        if not hazard or 'S' in conflict:
            risk = _risk_pair(objects, clash)
            if risk is None and not hazard:
                continue
        if risk is not None:
            relations.append(dict(objects=[risk[0]['name'], risk[1]['name']], max_distance=.30, reason='clash_starts_close'))
        for row in objects:
            row['asset_variant'] = rng.choice(variant_pool(row['asset']))
        return dict(schema=SCHEMA, episode_id=f'human_{conflict}_{n_tidy}_{object_seed}', conflict_cell=conflict,
                    scene_conflict_pair=conflict.split('x'), n_objs=n_tidy,
                    fingerprint=dict(structural_extent=dict(n_zones=3)), objects=objects,
                    initial_relations=relations, composition_draw=draw,
                    opportunities=dict(affinity_pairs=affinity_pairs, hazard=hazard,
                                       clash_pair=[risk[0]['name'], risk[1]['name']] if risk else None))
    raise ValueError('No composition with F/C/S opportunities within the draw budget')
