"""Export successful interactive sessions as a LeRobot v3.0 dataset for one robot and preference.

Use --roots to select session stores and --catalogs to assign splits. Augmentations
inherit the source request and split. --aug-per-original sets their cap (four by
default). Cleaning checks preference conformance, trims idle stretches and sets
train_mask on each frame. Rejection reasons are saved with the local export plan.

Simulator workers render camera streams from saved states. --textures adds texture
variants of the same trajectory. Both cameras use AV1 video. Frame data
includes robot state, actions, control source and quality flags. Episode provenance
is stored in meta/papamm_episodes.jsonl. See docs/export.md for setup and commands.
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent)]
from pamm import training_clean  # noqa: E402  (numpy only)
from pamm.preference_labels import canonical_record, identifier

SIZE = 224
# Per robot: frame rate, LeRobot robot_type, state / action width, extra per-frame arrays of the export.
ROBOTS = {'PandaOmron': dict(fps=20, robot_type='panda_omron', state=20, actions=12, extra=()),
          'G1DDex1': dict(fps=30, robot_type='g1d_dex1', state=38, actions=13, extra=(('command_prev', 38),))}
PREFERENCES = dict(F='functional', C='categorical', G='greedy', S='safety')
ANNOTATIONS = 'meta/papamm_episodes.jsonl'
SOURCE_CODES = dict(human=1, agent=2)
FLAGS = ('problem', 'flag_penetration', 'flag_furniture', 'flag_falling', 'flag_idle', 'collide', 'collide_mm')
LEVELS = {4: ('easy', '简单'), 5: ('normal', '普通'), 6: ('hard', '困难')}


def features(robot='PandaOmron'):
    spec = ROBOTS[robot]
    image = {"dtype": "video", "shape": (SIZE, SIZE, 3), "names": ["height", "width", "channel"]}
    one = lambda name: {"dtype": "float32", "shape": (1,), "names": [name]}
    vector = lambda name, n: {"dtype": "float32", "shape": (n,), "names": [name]}
    return dict(image=image, wrist_image=dict(image), state=vector('state', spec['state']),
                actions=vector('actions', spec['actions']), **{k: vector(k, n) for k, n in spec['extra']},
                train_mask=one('train_mask'), control_source=one('control_source'), **{k: one(k) for k in FLAGS})


def room_splits(catalogs):
    """request id / room id -> split, from the admission catalogs."""
    split = {}
    for path in catalogs:
        data = canonical_record(json.loads(Path(path).read_text()))
        for row in data['requests']:
            split[row['id']] = row['split']
            room = next((part for part in row['id'].split('-') if re.fullmatch(r'r\d+', part)), None)
            if room:
                split[room] = row['split']
    return split


def test_data(path):
    """Check the session directory and its parents for NOT_FOR_TRAINING.json."""
    path = Path(path).resolve()
    return any((p / 'NOT_FOR_TRAINING.json').exists() for p in [path, *path.parents][:5])


def successful_exports(roots, include_test=False):
    """Select the most recent successful job in each session."""
    for root in roots:
        root = Path(root)
        if test_data(root) and not include_test:
            print(f'skip {root}: marked NOT_FOR_TRAINING', flush=True)
            continue
        for session in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith('_')):
            if (session / 'NOT_FOR_TRAINING.json').exists() and not include_test:
                continue
            paths = sorted((session / 'exports').glob('*/manifest.json'),
                           key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
            for path in paths:
                manifest = json.loads(path.read_text())
                if manifest.get('success') is True and manifest.get('status') != 'abandoned':
                    yield session, path.parent, manifest
                    break


def episode_record(session, job, manifest, split_of):
    manifest = canonical_record(manifest)
    source = manifest.get('human_source') or {}
    request = manifest.get('request') or {}
    session_meta = json.loads((session / 'session.json').read_text()) if (session / 'session.json').exists() else {}
    augmentation = manifest.get('augmentation') or None
    original = (augmentation or {}).get('source') or {}
    request_id = identifier(session_meta.get('request_id') or original.get('request_id'))
    n = request.get('n_tidy') or len(manifest.get('semantic_objects') or {})
    level = LEVELS.get(n, (None, None))
    humans = source.get('human_operators') or []
    agents = source.get('agent_operators') or []
    room = next((part for part in (request_id or '').split('-') if re.fullmatch(r'r\d+', part)), None)
    return dict(job_id=manifest.get('job_id'), session_id=source.get('session_id') or session.name,
                request_id=request_id, room=room, split=split_of.get(request_id) or split_of.get(room),
                target_preference=request.get('target'), conflict=(request.get('episode') or {}).get('conflict_cell'),
                n_objects=n, difficulty=level[0], difficulty_label=level[1],
                lang_goal=(manifest.get('info') or {}).get('lang_goal'), frames=manifest.get('frames'),
                success=manifest.get('success'), seeds=request.get('seeds'),
                initial_state_id=manifest.get('initial_state_id'), room_identity=manifest.get('room_identity'),
                human_operators=humans, agent_operators=agents,
                autonomous=bool(source.get('autonomous')) and not humans and not agents,
                control_sources=manifest.get('control_sources'), source_dir=str(job.resolve()), robot=manifest.get('robot') or 'PandaOmron',
                scene_augmentation=None if augmentation is None else dict(
                    kind=augmentation.get('kind'), original_session=original.get('session'),
                    original_request_id=original.get('request_id'), seeds=augmentation.get('seeds'),
                    magnitude=augmentation.get('magnitude'), pool_entry=augmentation.get('pool_entry')))


EXCLUSIONS = ROOT / 'configs' / 'training_exclusions.json'


def load_exclusions(path=EXCLUSIONS):
    """Index training exclusions by export job ID."""
    return {row['job_id']: row for row in json.loads(Path(path).read_text())['exclusions']}


def exclusion_reason(manifest, exclusions):
    """Return the training exclusion reason for the export, or None when it is eligible."""
    row = exclusions.get(manifest.get('job_id')) or manifest.get('excluded_from_training')
    return row.get('reason', 'excluded') if row else None


def select(roots, split_of, args):
    """Episode records after the filters, the cleaning and the augmentation rule; and the rejected ones."""
    episodes, rejected = [], []
    exclusions = load_exclusions()
    for session, job, manifest in successful_exports(roots, args.include_test_data):
        record = episode_record(session, job, manifest, split_of)
        if record['robot'] != args.robot:
            continue
        if 'control_hz' in manifest and manifest['control_hz'] != ROBOTS[args.robot]['fps']:
            raise ValueError(f'{job}: unexpected control frequency')
        why = exclusion_reason(manifest, exclusions)
        if why:
            rejected.append(dict(record, rejected='excluded_' + why))
            continue
        if args.split != 'all' and record['split'] != args.split:
            continue
        if args.difficulty and record['n_objects'] != args.difficulty:
            continue
        if record['target_preference'] != args.target:
            continue
        if not args.no_clean:
            evidence = None
            if record['target_preference'] == 'F':
                with np.load(job / 'trajectory.npz', allow_pickle=False) as archive:
                    evidence = archive['preference_evidence_json']
            ok, reasons = training_clean.preference_check(manifest, evidence)
            if not ok:
                rejected.append(dict(record, rejected='preference_check', reasons=reasons))
                continue
        episodes.append(record)
    originals = {e['session_id'] for e in episodes if e['scene_augmentation'] is None}
    per_original, kept = collections.Counter(), []
    for e in sorted(episodes, key=lambda e: e['job_id'] or ''):
        aug = e['scene_augmentation']
        if aug is not None:
            if aug['original_session'] not in originals:
                rejected.append(dict(e, rejected='original_not_exported'))
                continue
            if per_original[aug['original_session']] >= args.aug_per_original:
                rejected.append(dict(e, rejected='over_augmentation_cap'))
                continue
            per_original[aug['original_session']] += 1
        kept.append(e)
    return kept, rejected


def texture_indices(initial_state_id, count):
    """Deterministic texture catalog entries per initial state (the first two match texture_augmentation)."""
    seed = int.from_bytes(hashlib.sha256(('mm-texture-augmentation/1:' + str(initial_state_id)).encode()).digest()[:8],
                          'big')
    return [int(i) for i in np.random.default_rng(seed).choice(100, count, replace=False)]


def render_to_file(args, job, texture, path):
    command = [args.render_python, '-m', 'scripts.render_episode_frames', str(job), '--size', str(SIZE)]
    if texture is not None:
        command += ['--texture', str(texture)]
    env = dict(os.environ, OMP_NUM_THREADS='2')
    if sys.platform.startswith('linux'):
        env.update(MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
    with open(path, 'wb') as stream:
        code = subprocess.call(command, cwd=args.render_cwd, stdout=stream, env=env)
    if code:
        raise RuntimeError(f'renderer exited {code} for {job}')
    return path


def read_frames(stream, count):
    shape = (SIZE, SIZE, 3)
    size = SIZE * SIZE * 3
    for _ in range(count):
        base, wrist = stream.read(size), stream.read(size)
        if len(base) != size or len(wrist) != size:
            raise RuntimeError(f'Renderer stopped early for {stream.name}')
        yield (np.frombuffer(base, np.uint8).reshape(shape),
               np.frombuffer(wrist, np.uint8).reshape(shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--roots', nargs='+', required=True)
    parser.add_argument('--catalogs', nargs='*', default=[])
    parser.add_argument('--out', required=True)
    parser.add_argument('--split', choices=('train', 'test', 'all'), default='all')
    parser.add_argument('--difficulty', type=int, choices=(4, 5, 6))
    parser.add_argument('--target', required=True, choices=tuple(PREFERENCES))
    parser.add_argument('--robot', choices=tuple(ROBOTS), default='PandaOmron', help='sessions of this robot only')
    parser.add_argument('--textures', type=int, default=0, help='texture variants per episode (augmentation)')
    parser.add_argument('--aug-per-original', type=int, default=4, help='scene augmentations kept per original')
    parser.add_argument('--no-clean', action='store_true', help='no preference check, no idle cut, train_mask all 1')
    parser.add_argument('--workers', type=int, default=4, help='episodes rendered at the same time')
    parser.add_argument('--tmp', help='directory for the rendered frames (default: next to --out)')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--dry-run', action='store_true', help='only list what would be exported')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--overwrite', action='store_true')
    mode.add_argument('--resume', action='store_true', help='continue the same export plan')
    parser.add_argument('--include-test-data', action='store_true', help='only for testing this exporter')
    parser.add_argument('--render-python', default=os.environ.get('PAMM_RENDER_PYTHON'),
                        help='python of the robocasa environment (default: $PAMM_RENDER_PYTHON)')
    parser.add_argument('--render-cwd', default=str(ROOT))
    args = parser.parse_args()

    if args.workers < 1 or args.limit is not None and args.limit < 1:
        parser.error('workers and limit must be positive')
    if not 0 <= args.textures <= 100 or args.aug_per_original < 0:
        parser.error('expected 0 to 100 textures and a nonnegative augmentation cap')
    if not args.dry_run and not args.render_python:
        parser.error('--render-python or PAMM_RENDER_PYTHON is required')
    out = Path(args.out).resolve() / PREFERENCES[args.target]
    if out.is_symlink():
        parser.error('Choose a dataset directory under --out')
    episodes, rejected = select(args.roots, room_splits(args.catalogs), args)
    summary = dict(episodes=len(episodes), frames=sum(e['frames'] for e in episodes),
                   originals=sum(e['scene_augmentation'] is None for e in episodes),
                   target=args.target, texture_variants=args.textures,
                   rejected=dict(collections.Counter(r['rejected'] for r in rejected)))
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.dry_run or not episodes:
        return

    work = out.parent / f'.{out.name}.export'
    work.mkdir(parents=True, exist_ok=True)
    with (work / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        export(args, out, work, episodes, rejected)


def export(args, out, work, episodes, rejected):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    plan = dict(robot=args.robot, target=args.target, textures=args.textures, clean=not args.no_clean,
                episodes=episodes)
    plan_path = work / 'plan.json'
    stage = work / 'dataset'
    backup = work / 'previous'
    if backup.exists() and not out.exists():
        backup.rename(out)
    if args.resume:
        if not plan_path.exists() or json.loads(plan_path.read_text()) != plan:
            raise ValueError('Resume requires the same selection, robot and cleaning options')
    else:
        if (out.exists() or stage.exists()) and not args.overwrite:
            raise FileExistsError(f'{out}: choose --resume or --overwrite')
        if out.exists() and not (out / ANNOTATIONS).is_file():
            raise ValueError(f'Expected a PAMM dataset at {out}')
        if stage.exists():
            shutil.rmtree(stage)
        plan_path.write_text(json.dumps(plan, ensure_ascii=False))
        (work / 'rejected.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rejected))

    tasks = [(record, texture) for record in episodes
             for texture in [None, *texture_indices(record['initial_state_id'], args.textures)]]
    # An interrupted Parquet write can leave shards without a footer.
    writing = work / 'writing'
    if writing.exists() and stage.exists():
        shutil.rmtree(stage)
    restarting = writing.exists() and writing.read_text() == 'create'
    current = stage if stage.exists() or not args.resume or restarting else out
    done = 0
    if current.exists():
        info = json.loads((current / 'meta/info.json').read_text())
        rows = [json.loads(line) for line in (current / ANNOTATIONS).read_text().splitlines()]
        done = len(rows)
        if (info['codebase_version'] != 'v3.0' or info['total_episodes'] != done
                or info['robot_type'] != ROBOTS[args.robot]['robot_type'] or done > len(tasks)):
            raise ValueError('Incomplete PAMM dataset. Restart with --overwrite')
        for index, row in enumerate(rows):
            record, texture = tasks[index]
            if (row['episode_index'] != index or row['job_id'] != record['job_id']
                    or (row.get('augmentation') or {}).get('catalog_index') != texture):
                raise ValueError('Episode order differs from the export plan')
    pending = tasks[done:][:args.limit]
    if not pending and current == out:
        return
    if pending:
        if args.tmp:
            Path(args.tmp).mkdir(parents=True, exist_ok=True)
        writing.write_text('append' if done else 'create')
        if current == out and done:
            shutil.copytree(out, stage)
        spec = ROBOTS[args.robot]
        options = dict(repo_id=out.name, root=stage, streaming_encoding=True, video_backend='pyav')
        if done:
            dataset = LeRobotDataset.resume(**options)
        else:
            dataset = LeRobotDataset.create(**options, fps=spec['fps'], robot_type=spec['robot_type'],
                                            features=features(args.robot))
        try:
            with tempfile.TemporaryDirectory(dir=args.tmp or work) as tmp:
                write_episodes(dataset, pending, done, args, Path(tmp))
        finally:
            dataset.finalize()
        info_path = stage / 'meta/info.json'
        info = json.loads(info_path.read_text())
        if info['total_episodes'] != done + len(pending):
            raise RuntimeError('LeRobot episode count differs from the export plan')
        for feature in info['features'].values():
            if feature['dtype'] == 'video':
                video = feature['info']
                if video['video.codec'] != 'av1' or video['video.fps'] != spec['fps']:
                    raise RuntimeError('Unexpected camera encoding')
                video['video.is_depth_map'] = video.pop('is_depth_map', False)
            else:
                feature['fps'] = spec['fps']
        info_path.write_text(json.dumps(info, indent=4) + '\n')
        writing.unlink()
    if backup.exists():
        shutil.rmtree(backup)
    if out.exists():
        out.rename(backup)
    try:
        stage.rename(out)
    except BaseException:
        if backup.exists():
            backup.rename(out)
        raise
    if backup.exists():
        shutil.rmtree(backup)
    print(f'{out}: {done + len(pending)} episodes', flush=True)


def write_episodes(dataset, tasks, start, args, tmp):
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        window = {}

        def submit(i):
            if i < len(tasks):
                record, texture = tasks[i]
                window[i] = pool.submit(render_to_file, args, Path(record['source_dir']), texture, tmp / f'{i:06d}.bin')

        for i in range(args.workers):
            submit(i)
        for i, (record, texture) in enumerate(tasks):
            path = window.pop(i).result()
            submit(i + args.workers)
            row = write_episode(dataset, record, texture, path, start + i, args)
            with (dataset.root / ANNOTATIONS).open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            path.unlink()
            print(f'[{i+1}/{len(tasks)}] {record["job_id"]}', flush=True)


def write_episode(dataset, record, texture, path, index, args):
    job = Path(record['source_dir'])
    spec = ROBOTS[args.robot]
    with np.load(job / 'trajectory.npz', allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in ('state', 'action', 'control_source', *FLAGS,
                                         *(k for k, _ in spec['extra']))}
    state = arrays['state'].astype(np.float32)
    action = arrays['action'].astype(np.float32)
    n = len(state)
    if not n or state.shape != (n, spec['state']) or action.shape != (n, spec['actions']):
        raise ValueError(f'{job}: invalid state or action shape')
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError(f'{job}: nonfinite state or action')
    flags = {k: arrays[k].astype(np.float32).reshape(n) for k in FLAGS}
    codes = np.array([0. if str(s).startswith('assist') else float(SOURCE_CODES.get(str(s), 3))
                      for s in arrays['control_source']], np.float32)
    if args.no_clean:
        keep, mask = np.ones(n, bool), np.ones(n, np.float32)
    else:
        keep = training_clean.idle_keep(flags['flag_idle'], flags['flag_falling'])
        mask = training_clean.train_mask(arrays)
    task = record['lang_goal'] or 'tidy up the kitchen'
    with path.open('rb') as stream:
        header = json.loads(stream.readline())
        if (header['frames'] != n or header['rows'] != n + 1 or header['size'] != SIZE
                or len(codes) != n or record['frames'] != n):
            raise ValueError(f'{job}: unaligned state, video and action frames')
        for t, (base, wrist) in enumerate(read_frames(stream, n + 1)):
            if t >= n or not keep[t]:
                continue
            frame = dict(image=base, wrist_image=wrist, state=state[t], actions=action[t],
                         train_mask=mask[t:t + 1], control_source=codes[t:t + 1], task=task)
            frame.update({k: flags[k][t:t + 1] for k in FLAGS})
            frame.update({k: np.asarray(arrays[k][t], np.float32) for k, _ in spec['extra']})
            dataset.add_frame(frame)
    dataset.save_episode()
    row = {k: v for k, v in record.items() if k not in ('source_dir', 'difficulty_label', 'robot')}
    for key in ('human_operators', 'agent_operators'):
        row[key] = [hashlib.sha256(str(name).encode()).hexdigest()[:16] for name in row[key]]
    if row['scene_augmentation']:
        row['scene_augmentation'] = {k: v for k, v in row['scene_augmentation'].items() if k != 'pool_entry'}
    row.update(lang_goal=task, episode_index=index, cleaning=None if args.no_clean else dict(
        schema=training_clean.SCHEMA, frames=n, kept=int(keep.sum()),
        masked=int((mask[keep] == 0).sum()), idle_keep=training_clean.IDLE_KEEP),
        augmentation=None if texture is None else dict(kind='texture', catalog_index=texture,
            texture=header['texture'], parent_job_id=record['job_id'], physics_resimulated=False))
    return row


if __name__ == '__main__':
    main()
