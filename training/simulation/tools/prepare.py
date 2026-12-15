"""CPU-only numeric preparation. Each preference gets its own indices and stats."""
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from pamm_bc import DATA_ROOT, RUN_ROOT, HORIZON, valid_starts, fingerprint


def matrix(table, key, width):
    col = table[key].combine_chunks()
    if hasattr(col, 'values'):
        return col.values.to_numpy(zero_copy_only=False).reshape(-1, width)
    return np.asarray(col.to_pylist(), dtype=np.float32).reshape(-1, width)


def compute_norm_stats(values):
    values = np.asarray(values, dtype=np.float64)
    q01, q99 = np.quantile(values, [0.01, 0.99], axis=0)
    minimum, maximum = values.min(0), values.max(0)
    fallback = ((q99 - q01) <= 1e-6) & ((maximum - minimum) > 1e-6)
    q01 = np.where(fallback, minimum, q01)
    q99 = np.where(fallback, maximum, q99)
    stats = dict(mean=values.mean(0).tolist(), std=values.std(0).tolist(),
                 q01=q01.tolist(), q99=q99.tolist())
    normalized = (values - q01) / (q99 - q01 + 1e-6) * 2 - 1
    audit = dict(minmax_fallback_dimensions=np.flatnonzero(fallback).tolist(),
                 minimum=minimum.tolist(), maximum=maximum.tolist(),
                 normalized_max_abs=np.max(np.abs(normalized), axis=0).tolist())
    return stats, audit


def prepare(pref):
    if pref not in ('F', 'C', 'G', 'S'):
        raise ValueError(f'Expected F/C/G/S, received {pref!r}')
    root = DATA_ROOT / f'pamm/franka_tidy_{pref}'
    info = json.loads((root / 'meta/info.json').read_text())
    episodes = [json.loads(x) for x in (root / 'meta/episodes.jsonl').read_text().splitlines()]
    indices, states, actions = [], [], []
    offset = bad = 0
    for ep in episodes:
        i = ep['episode_index']
        file = root / info['data_path'].format(episode_chunk=i // info['chunks_size'], episode_index=i)
        table = pq.read_table(file, columns=['state', 'actions', 'train_mask'])
        mask = matrix(table, 'train_mask', 1).reshape(-1)
        state, action = matrix(table, 'state', 20), matrix(table, 'actions', 12)
        if len(mask) != ep['length'] or not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError(f'Invalid episode {file}')
        starts = valid_starts(mask)
        indices.append(offset + starts)
        # State statistics use only observations that can actually start training windows.
        if len(starts):
            states.append(state[starts])
            # Count each eligible target once, irrespective of overlapping windows.
            coverage = np.zeros(len(mask) + 1, np.int64)
            np.add.at(coverage, starts, 1)
            np.add.at(coverage, starts + HORIZON, -1)
            covered = np.cumsum(coverage[:-1]) > 0
            assert np.all(mask[covered] == 1)
            actions.append(action[covered])
        bad += int((mask == 0).sum())
        offset += len(mask)
        if i % 100 == 0:
            print(f'{pref}: {i}/{len(episodes)} episodes', flush=True)
    if offset != info['total_frames'] or not states:
        raise ValueError('Empty or inconsistent dataset')
    out = RUN_ROOT / 'indices'
    out.mkdir(parents=True, exist_ok=True)
    selected = np.concatenate(indices)
    np.save(out / f'{pref}.npy', selected)
    norm = {}
    counts = {}
    audits = {}
    for key, arrays in [('state', states), ('actions', actions)]:
        x = np.concatenate(arrays).astype(np.float64)
        norm[key], audits[key] = compute_norm_stats(x)
        counts[key] = len(x)
        del x
    assets = RUN_ROOT / 'assets' / f'pi05_pamm_{pref}' / f'pamm/franka_tidy_{pref}'
    assets.mkdir(parents=True, exist_ok=True)
    (assets / 'norm_stats.json').write_text(json.dumps({'norm_stats': norm}, indent=2))
    result = dict(preference=pref, episodes=len(episodes), frames=offset, masked_frames=bad,
                  valid_windows=len(selected), horizon=HORIZON, norm_counts=counts,
                  fingerprint=fingerprint(root), policy='full_valid_windows_no_padding',
                  normalization='valid window states and unique target actions',
                  normalization_audit=audits, validation_split=False)
    (out / f'{pref}.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    import sys
    for pref in (sys.argv[1:] or ['F', 'C', 'S', 'G']):
        prepare(pref)
