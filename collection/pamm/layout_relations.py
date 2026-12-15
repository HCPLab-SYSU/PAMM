"""Shared initial-state distance requirements, independent of execution target."""
import math


def validate_relations(relations, names):
    for row in relations:
        pair = row.get('objects', [])
        if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= set(names):
            raise ValueError('Layout relation requires two distinct known objects')
        low, high = row.get('min_distance', 0.), row.get('max_distance', math.inf)
        if not (0 <= low < high and math.isfinite(low)):
            raise ValueError('Invalid initial relation distance interval')


def satisfied(relations, positions):
    """Partial candidates ignore pairs not yet placed; full layout checks all."""
    for row in relations:
        a, b = row['objects']
        if a in positions and b in positions:
            distance = math.dist(positions[a], positions[b])
            if not row.get('min_distance', 0.) <= distance <= row.get('max_distance', math.inf):
                return False
    return True
