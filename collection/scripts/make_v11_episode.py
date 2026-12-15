"""Construct exactly N semantic slots from object seed and scene conflict pair."""
import argparse
import json
from pathlib import Path
import random
from pamm.generator import sample_slots
from pamm.preference_labels import CONFLICTS, conflict as canonical_conflict


def episode(n_tidy, object_seed, conflict):
    conflict = canonical_conflict(conflict)
    return dict(episode_id=f"v11_{conflict}_{n_tidy}_{object_seed}", conflict_cell=conflict,
                scene_conflict_pair=conflict.split("x"), n_objs=n_tidy,
                fingerprint=dict(structural_extent=dict(n_zones=3)),
                objects=sample_slots(n_tidy, conflict, random.Random(object_seed)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-tidy", type=int, choices=(4, 5, 6), default=4)
    ap.add_argument("--object-seed", type=int, required=True)
    ap.add_argument("--conflict", type=canonical_conflict, choices=CONFLICTS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with args.out.open("x") as stream:
        json.dump(episode(args.n_tidy, args.object_seed, args.conflict), stream, indent=2)


if __name__ == "__main__":
    main()
