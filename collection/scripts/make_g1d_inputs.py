"""Prepare an inventory from a Franka-screened catalog or retain G1-D-suitable layouts in a new catalog."""
import argparse
import json
from pathlib import Path

from pamm.human_room_catalog import validate_catalog
from pamm.preference_labels import canonical_record


def layout(row):
    seeds = row['config']['seeds']
    return f"L{seeds['env_seed']}_{seeds['object_seed']}"


def inventory(cat):
    cat = canonical_record(cat)
    configs = {}
    for r in cat['requests']:
        configs.setdefault(layout(r), r['config'])
    return {'entries': [{'id': k, 'config': v} for k, v in sorted(configs.items())]}


def screened(cat, lines):
    cat = canonical_record(cat)
    decisions = {}
    for line in lines:
        row = json.loads(line)
        if 'suitable' not in row:  # intermediate per-object evidence
            continue
        k, decision = row['layout'], row['suitable']
        if type(decision) is not bool or k in decisions:
            raise ValueError(f'invalid or duplicate outcome: {k}')
        decisions[k] = decision
    expected = {layout(r) for r in cat['requests']}
    if expected != decisions.keys():
        raise ValueError(f'outcomes do not match catalog ({len(expected-decisions.keys())} missing, {len(decisions.keys()-expected)} extra)')
    result = dict(cat, requests=[r for r in cat['requests'] if decisions[layout(r)]])
    validate_catalog(result, cat['revision'])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('catalog', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--results', type=Path, help='completed screen JSONL; without this, emit screen inputs')
    a = p.parse_args(); cat = json.loads(a.catalog.read_text()); validate_catalog(cat)
    result = screened(cat, a.results.read_text().splitlines()) if a.results else inventory(cat)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f: json.dump(result, f, indent=2)


if __name__ == '__main__': main()
