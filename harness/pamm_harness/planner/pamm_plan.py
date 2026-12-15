"""Persist evaluation selection separately from the immutable experiment fingerprint."""
import json
from pathlib import Path

CONDITIONS = ('baseline', 'harness')


def read_plan(directory):
    directory = Path(directory)
    path = directory / 'evaluation_plan.json'
    if path.exists():
        return json.loads(path.read_text())
    manifest = json.loads((directory / 'manifest.json').read_text())
    return {c: list(range(len(manifest['requests']))) for c in CONDITIONS}


def expected_episodes(plan):
    return {f'{i:02d}_{c}' for c in CONDITIONS for i in plan[c]}


def select(conditions, indices, count):
    conditions = tuple(conditions)
    chosen = list(range(count)) if indices is None else list(indices)
    if not conditions or len(set(conditions)) != len(conditions) or set(conditions) - set(CONDITIONS):
        raise ValueError('Choose baseline, harness, or both')
    if not chosen or any(type(i) is not int or not 0 <= i < count for i in chosen):
        raise ValueError(f'Scene indices must be in 0..{count-1}')
    return conditions, sorted(set(chosen))
