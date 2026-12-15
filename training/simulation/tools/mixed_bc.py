import dataclasses
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('PI05_RUN_ROOT', Path(__file__).resolve().parents[1]))
STORAGE = Path(os.environ.get('PI05_STORAGE_ROOT', ROOT / 'storage'))
OUTPUT = STORAGE / 'mixed_scene_fixed_20261108'
PREFERENCES = ('F', 'C', 'S', 'G')


def prepare():
    import pyarrow.parquet as pq
    from pamm_bc import DATA_ROOT, fingerprint
    from prepare import matrix, compute_norm_stats

    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / 'manifest.json').exists():
        raise RuntimeError('Prepared manifest already exists')
    groups = {}
    sources = {}
    for preference in PREFERENCES:
        root = DATA_ROOT / f'pamm/franka_tidy_{preference}'
        manifest = json.loads((ROOT / 'indices' / f'{preference}.json').read_text())
        assert fingerprint(root) == manifest['fingerprint']
        episodes = [json.loads(line) for line in (root / 'meta/episodes.jsonl').read_text().splitlines()]
        metadata = [json.loads(line) for line in (root / 'meta/pamm_episodes.jsonl').read_text().splitlines()]
        metadata = {entry['episode_index']: entry for entry in metadata}
        indices = np.load(ROOT / 'indices' / f'{preference}.npy')
        offset = 0
        entries = []
        for episode in episodes:
            record = metadata[episode['episode_index']]
            augmentation = record.get('scene_augmentation') or {}
            request = augmentation.get('original_request_id') or record['request_id']
            family, suffix = request.rsplit('-', 1)
            assert suffix == preference and record['target_preference'] == preference
            assert record['split'] == 'train'
            lower, upper = np.searchsorted(indices, [offset, offset + episode['length']])
            entry = dict(episode=episode['episode_index'], offset=offset, length=episode['length'],
                         lower=int(lower), upper=int(upper), family=family,
                         identity=(record['room_identity'], record['initial_state_id']))
            entries.append(entry)
            groups.setdefault(family, {}).setdefault(preference, []).append(entry)
            offset += episode['length']
        sources[preference] = dict(root=root, manifest=manifest, indices=indices, entries=entries)
    totals = dict.fromkeys(PREFERENCES, 0)
    assignment = {}
    ordered = sorted(groups, key=lambda family: (len(groups[family]), hashlib.sha256(('42:' + family).encode()).hexdigest()))
    for family in ordered:
        available = groups[family]
        preference = min(available, key=lambda candidate: (totals[candidate], hashlib.sha256((family + candidate).encode()).hexdigest()))
        assignment[family] = preference
        totals[preference] += sum(entry['upper'] - entry['lower'] for entry in available[preference])
    quota = min(totals.values())
    assert quota > 0
    states, actions, audit = [], [], {}
    identities = {}
    for preference in PREFERENCES:
        source = sources[preference]
        selected_entries = [entry for entry in source['entries'] if assignment[entry['family']] == preference]
        positions = np.concatenate([np.arange(entry['lower'], entry['upper']) for entry in selected_entries])
        positions = np.sort(np.random.default_rng(42 + PREFERENCES.index(preference)).choice(positions, quota, replace=False))
        np.save(OUTPUT / f'{preference}_positions.npy', positions)
        selected_indices = source['indices'][positions]
        info = json.loads((source['root'] / 'meta/info.json').read_text())
        for entry in selected_entries:
            identity = tuple(entry['identity'])
            assert identities.setdefault(identity, preference) == preference, 'Physical scene assigned two preferences'
            lower, upper = np.searchsorted(selected_indices, [entry['offset'], entry['offset'] + entry['length']])
            starts = selected_indices[lower:upper] - entry['offset']
            if not len(starts):
                continue
            episode = entry['episode']
            path = source['root'] / info['data_path'].format(episode_chunk=episode // info['chunks_size'], episode_index=episode)
            table = pq.read_table(path, columns=['state', 'actions', 'train_mask'])
            mask = matrix(table, 'train_mask', 1).reshape(-1)
            coverage = np.zeros(len(mask) + 1, dtype=np.int64)
            np.add.at(coverage, starts, 1)
            np.add.at(coverage, starts + 10, -1)
            covered = np.cumsum(coverage[:-1]) > 0
            assert np.all(mask[covered] == 1) and starts.max() + 10 <= len(mask)
            states.append(matrix(table, 'state', 20)[starts])
            actions.append(matrix(table, 'actions', 12)[covered])
        audit[preference] = dict(available_windows=totals[preference], selected_windows=quota,
                                 episodes=[entry['episode'] for entry in selected_entries],
                                 families=sum(value == preference for value in assignment.values()),
                                 fingerprint=source['manifest']['fingerprint'])
        print(preference, audit[preference]['families'], len(selected_entries), quota, flush=True)
    stats, normalization_audit = {}, {}
    for name, arrays in [('state', states), ('actions', actions)]:
        values = np.concatenate(arrays)
        assert np.isfinite(values).all()
        stats[name], normalization_audit[name] = compute_norm_stats(values)
    assets = OUTPUT / 'assets/pi05_pamm_MIX/pamm/franka_tidy_MIX'
    assets.mkdir(parents=True, exist_ok=True)
    (assets / 'norm_stats.json').write_text(json.dumps(dict(norm_stats=stats), indent=2))
    manifest = dict(seed=42, assignment=assignment, sources=audit, total_windows=quota * 4,
                    protocol='one source preference per original request family, including all augmentations; equal selected window quota per preference',
                    prompt='original task text only', normalization_audit=normalization_audit)
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))


def create_dataset(data_config, horizon):
    from torch.utils.data import ConcatDataset, Subset
    from pamm_bc import create_dataset as original_create
    manifest = json.loads((OUTPUT / 'manifest.json').read_text())
    datasets = []
    for preference in PREFERENCES:
        cache = STORAGE / f'cache/datasets_{preference}' if preference in ('S', 'G') else ROOT / 'cache/datasets'
        os.environ['HF_DATASETS_CACHE'] = str(cache)
        import datasets as huggingface_datasets
        huggingface_datasets.config.HF_DATASETS_CACHE = cache
        source = original_create(dataclasses.replace(data_config, repo_id=f'pamm/franka_tidy_{preference}'), horizon)
        positions = np.load(OUTPUT / f'{preference}_positions.npy')
        assert len(positions) == manifest['sources'][preference]['selected_windows']
        datasets.append(Subset(source, positions))
    return ConcatDataset(datasets)


def config():
    from openpi.training.config import get_config
    from openpi.training.optimizer import CosineDecaySchedule
    base = get_config('pi05_pamm_F')
    return dataclasses.replace(base, name='pi05_pamm_MIX',
        data=dataclasses.replace(base.data, repo_id='pamm/franka_tidy_MIX'),
        assets_base_dir=str(OUTPUT / 'assets'), checkpoint_base_dir=str(STORAGE / 'checkpoints'),
        exp_name='bc_MIX_scene_fixed_native_pi05_4gpu_b80_lr25_v1', batch_size=80, fsdp_devices=4,
        num_train_steps=30000, log_interval=10,
        lr_schedule=CosineDecaySchedule(warmup_steps=1000, peak_lr=2.5e-5, decay_steps=30000, decay_lr=2.5e-6),
        policy_metadata={'preference': 'none', 'sampling': 'scene_fixed_equal_preference_windows', 'proprioception': 'pi05_discrete_state'})


if __name__ == '__main__':
    import sys
    if sys.argv[1] == 'prepare':
        prepare()
    elif sys.argv[1] == 'train':
        import openpi.training.data_loader as loader
        original = loader.create_torch_dataset
        loader.create_torch_dataset = lambda data, horizon, model: create_dataset(data, horizon) if data.repo_id == 'pamm/franka_tidy_MIX' else original(data, horizon, model)
        runtime = Path(os.environ.get('PI05_OPENPI_ROOT', Path(__file__).resolve().parents[2] / 'vendor/openpi'))
        sys.path.insert(0, str(runtime / 'scripts'))
        from train import main
        configuration = config()
        protocol = dict(config=dataclasses.asdict(configuration),
                        manifest_sha256=hashlib.sha256((OUTPUT / 'manifest.json').read_bytes()).hexdigest(),
                        indices_sha256={preference: hashlib.sha256((OUTPUT / f'{preference}_positions.npy').read_bytes()).hexdigest() for preference in PREFERENCES},
                        norm_sha256=hashlib.sha256((configuration.assets_dirs / 'pamm/franka_tidy_MIX/norm_stats.json').read_bytes()).hexdigest(),
                        gpu_uuids=os.environ.get('CUDA_VISIBLE_DEVICES'), sample_exposure=2400000)
        (OUTPUT / 'training_protocol.json').write_text(json.dumps(protocol, indent=2, default=str))
        main(configuration)
    elif sys.argv[1] == 'check':
        from openpi.training.data_loader import transform_dataset
        configuration = config()
        data_config = configuration.data.create(configuration.assets_dirs, configuration.model)
        assert data_config.norm_stats is not None
        dataset = create_dataset(data_config, 10)
        transformed = transform_dataset(dataset, data_config)
        for boundary in np.cumsum([0] + [len(part) for part in dataset.datasets])[:-1]:
            sample = dataset[int(boundary)]
            assert np.asarray(sample['state']).shape == (20,)
            assert np.asarray(sample['actions']).shape == (10, 12)
            prepared = transformed[int(boundary)]
            assert np.asarray(prepared['actions']).shape == (10, 32)
            assert np.isfinite(prepared['actions']).all()
            assert np.asarray(prepared['tokenized_prompt']).shape == (200,)
            print('sample', int(boundary), sample['prompt'], flush=True)
        print('CHECK_OK', len(dataset), flush=True)
