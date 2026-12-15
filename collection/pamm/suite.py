"""Load immutable benchmark suites in their published order."""
import argparse
import hashlib
import json
from pathlib import Path

def suite_path(name):
    if name not in ('agent40', 'seen161'):
        raise ValueError(f'Unknown suite {name!r}')
    from benchmark import suites
    return Path(suites.__file__).parent / f'{name}.json'

def load_suite(name):
    return json.loads(suite_path(name).read_bytes())

def suite_digest(catalog):
    payload = json.dumps(catalog, ensure_ascii=False, indent=2) + '\n'
    return hashlib.sha256(payload.encode()).hexdigest()

def select_rows(name, target='all', requests=None, limit=None, *, catalog=None):
    rows = (load_suite(name) if catalog is None else catalog)['requests']
    from .preference_labels import canonical_record, preference
    canonical_record(rows)
    if target != 'all':
        preference(target)
    selected = set(requests.split(',')) if requests else None
    if selected and selected - {r['id'] for r in rows}:
        raise ValueError('Unknown request in suite')
    rows = [r for r in rows if (selected is None or r['id'] in selected)
            and (target == 'all' or r['config']['target'] == target)]
    if limit is not None and limit < 0:
        raise ValueError('Limit must be nonnegative')
    return rows[:limit]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=('agent40','seen161'), required=True)
    args = parser.parse_args()
    for r in select_rows(args.suite):
        print(r['id'], r['layout_id'], r['config']['target'], r.get('group','seen161'), sep='\t')

