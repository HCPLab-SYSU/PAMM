"""Seeded object slots for three-zone scenes."""
from .asset_semantics import HOME
from .preference_labels import conflict as canonical_conflict

GROUPS = ('utensil', 'spice', 'cleaner', 'food', 'drink')
HOME_ZONE = {'sink': 0, 'drawer': 1, 'tray': 2}


def sample_slots(n_tidy, conflict, rng):
    """Sample a repeated category, utensils and cleaners, then fill the remaining slots."""
    if type(n_tidy) is not int or n_tidy not in (4, 5, 6):
        raise ValueError("n_tidy must be exactly 4, 5 or 6")
    primary = rng.choice(('utensil',) if 'S' in canonical_conflict(conflict) else GROUPS)
    required = [g for g in ('utensil', 'cleaner') if g != primary]
    prefix = [primary, primary, *rng.sample(required, len(required))]
    slots, homes = [], {}
    for i in range(n_tidy):
        group = prefix[i] if i < len(prefix) else rng.choice(GROUPS)
        if group not in homes:
            homes[group] = rng.choice([HOME[group]])
        home = homes[group]
        destination = HOME_ZONE[home]
        zone = rng.choice([z for z in range(3) if z != destination])
        slots.append(dict(name=f'o{i}', group=group, home=home, zone=zone,
                          home_zone=destination, is_distractor=False))
        # Preserve the per-slot random stream for a given object seed.
        for _ in range(3):
            rng.random()
    return slots
