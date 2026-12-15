"""Episode-local behavior cloning windows."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

RUN_ROOT = Path(os.environ.get('PI05_RUN_ROOT', Path(__file__).resolve().parents[1]))
DATA_ROOT = Path(os.environ.get('PI05_DATA_ROOT', RUN_ROOT / 'data'))
HORIZON = 10


def valid_starts(mask, horizon=HORIZON):
    mask = np.asarray(mask).reshape(-1)
    if not np.isin(mask, [0, 1]).all():
        raise ValueError('Non-binary train_mask')
    if len(mask) < horizon:
        return np.empty(0, dtype=np.int64)
    sums = np.convolve(mask.astype(np.int64), np.ones(horizon, np.int64), 'valid')
    return np.flatnonzero(sums == horizon).astype(np.int64)


def fingerprint(root):
    digest = hashlib.sha256()
    digest.update((root / 'public.json').read_bytes())
    for name in ('info.json', 'episodes.jsonl', 'tasks.jsonl'):
        digest.update((root / 'meta' / name).read_bytes())
    for path in sorted(root.glob('data/**/*.parquet')):
        stat = path.stat()
        digest.update(f'{path.relative_to(root)}:{stat.st_size}:{stat.st_mtime_ns}\n'.encode())
    return digest.hexdigest()


def create_dataset(data_config, horizon):
    from public_data import PublicWindows
    if horizon != HORIZON:
        raise ValueError('Rebuild indices for changed horizon')
    root = DATA_ROOT / data_config.repo_id
    pref = data_config.repo_id.rsplit('_', 1)[-1]
    manifest = json.loads((RUN_ROOT / 'indices' / f'{pref}.json').read_text())
    if manifest['fingerprint'] != fingerprint(root):
        raise ValueError('Dataset changed after preparation; rebuild indices and norm stats')
    indices = np.load(RUN_ROOT / 'indices' / f'{pref}.npy', mmap_mode='r')
    if len(indices) != manifest['valid_windows']:
        raise ValueError('Index manifest mismatch')
    return PublicWindows(root, horizon, indices)
