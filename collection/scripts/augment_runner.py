"""Re-execute successful collection sessions under pose perturbations.

Use build to create a pool and run to claim entries. Each source names a session.
The slots and round fields allocate seeded entries. cap limits successful
augmentations per source, including prior_success from earlier pools. The objects,
robot and both modes select which poses to perturb. Each successful export records
its source and seeds. Touch OUT_DIR/STOP to stop workers after their current entries.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import socket
import time
import traceback
from pathlib import Path

MAGNITUDE = dict(obj_delta=.05, yaw_delta=.2618)   # Object translation and yaw amplitudes in metres and radians.
KINDS = ('objects', 'robot', 'both')
CHECKPOINT_INTERVAL = 200


def derived_seed(*parts):
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, default=str))
    os.replace(tmp, path)


@contextlib.contextmanager
def locked(pool_path):
    """Several runners share one pool: claims and results are read-modify-write under an exclusive lock."""
    with open(str(pool_path) + '.lock', 'a') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def build(args):
    pool_path = Path(args.pool)
    with locked(pool_path):
        _build(args, pool_path)


def _build(args, pool_path):
    pool = json.loads(pool_path.read_text()) if pool_path.exists() else dict(schema='mm-augmentation-pool/1', entries={})
    kinds = [k for k in args.kinds.split(',') if k]
    added = 0
    for source in json.loads(Path(args.sources).read_text()):
        directory = Path(source['session'])
        saved = json.loads((directory / 'session.json').read_text())
        config = saved['config']
        if source.get('slots') is not None:
            r = int(source.get('round', 1))
            plan = [(kinds[(i + r) % len(kinds)], '%s-%s-r%d-%d' % (saved['id'][:12], kinds[(i + r) % len(kinds)], r, i),
                     (r, i)) for i in range(int(source['slots']))]
        else:
            plan = [(kind, '%s-%s' % (saved['id'][:12], kind), ()) for kind in kinds]
        for kind, entry_id, salt in plan:
            if entry_id in pool['entries']:
                continue
            variant = json.loads(json.dumps(config))
            seeds = variant.setdefault('seeds', {})
            if kind in ('objects', 'both'):
                seeds['object_aug_seed'] = derived_seed(saved['id'], kind, 'objects', *salt)
                variant['augmentation_magnitude'] = dict(MAGNITUDE)
            if kind in ('robot', 'both'):
                seeds['robot_aug_seed'] = derived_seed(saved['id'], kind, 'robot', *salt)
            # The room stays the screened one; the initial state is a new one by construction.
            variant.pop('expected_initial_state_id', None)
            pool['entries'][entry_id] = dict(
                id=entry_id, kind=kind, state='pending', config=variant,
                source=dict(session=saved['id'], directory=str(directory), server=source.get('server'),
                            request_id=saved.get('request_id'), seeds=config.get('seeds'),
                            **{k: source[k] for k in ('cap', 'prior_success', 'target', 'split') if k in source}),
                magnitude=dict(MAGNITUDE) if kind in ('objects', 'both') else None, created_at=time.time())
            added += 1
    atomic_json(pool_path, pool)
    print('added', added, 'entries;', len(pool['entries']), 'in', pool_path)


def prune_session(directory):
    """Remove recovery snapshots from a closed session after a successful export."""
    import shutil
    directory = Path(directory)
    if not any(directory.glob('exports/*/manifest.json')):
        return False
    shutil.rmtree(directory / 'objects', ignore_errors=True)
    (directory / 'checkpoint.pkl').unlink(missing_ok=True)
    return True


def prune(args):
    """Prune recovery snapshots for completed augmentations."""
    pool = json.loads(Path(args.pool).read_text())
    count = 0
    for entry in pool['entries'].values():
        if entry.get('state') == 'success' and entry.get('session') and not entry.get('pruned'):
            for root in args.roots:
                directory = Path(root) / 'sessions' / entry['session']
                if directory.exists() and prune_session(directory):
                    count += 1
                    print('pruned', directory, flush=True)
    print(count, 'sessions pruned')


def available_gib():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 1024 ** 2
    return 0.


def run_entry(entry, out, video=False, max_steps=40000, keep_failed=False):
    from collection.scripts.park_bench import build_env, Video
    from pamm.interactive_session import InteractiveSession
    work = Path(out) / 'sessions'
    work.mkdir(parents=True, exist_ok=True)
    result = dict(started_at=time.time())
    try:
        env = build_env(dict(config=entry['config'], mode='guided'))
    except Exception as exc:                       # an admission check rejected the perturbed layout
        return dict(result, state='rejected', reason=repr(exc)[:400])
    session = InteractiveSession(env, work, nickname='后台增广', mode='guided', heartbeat_timeout=1e9,
                                 checkpoint_interval=CHECKPOINT_INTERVAL)
    result['session'] = session.id
    clip = Video(env, work / session.id / 'video.mp4', every=4) if video else None
    session.start_background(by='后台增广')
    steps, outcome = 0, None
    while steps < max_steps:
        outcome = session.background_step(resources_ok=True)
        if outcome:
            break
        if session.tick():
            steps += 1
            if clip:
                clip.add(session.step_number)
        elif session.finished:
            outcome = session.background_step(resources_ok=True) or 'finished'
            break
    if clip:
        clip.close()
    homed, total = session._homed()
    result.update(outcome=outcome or 'step_limit', homed=homed, objects=total, steps=session.step_number)
    if outcome == 'success':
        manifest = session.export()
        job = manifest.get('job_id') if isinstance(manifest, dict) else None
        path = session.directory / 'exports' / job / 'manifest.json' if job else None
        if path and path.exists():
            data = json.loads(path.read_text())
            data['augmentation'] = dict(schema='mm-augmentation/1', kind=entry['kind'], source=entry['source'],
                                        seeds=entry['config'].get('seeds'), magnitude=entry.get('magnitude'),
                                        pool_entry=entry['id'], textures='added at training export (LeRobot)')
            atomic_json(path, data)
        result.update(state='success', job=job)
        try:
            session.close()                      # the exported branch is not exported again
        except Exception as exc:
            result['close_error'] = repr(exc)[:200]
        else:
            result['pruned'] = prune_session(session.directory)
        return result
    result.update(state='failed', reason=(session.background or {}).get('reason') or outcome)
    try:
        session.journal.close()
    finally:
        env.close()
    if not keep_failed:
        import shutil
        shutil.rmtree(session.directory, ignore_errors=True)
    return result


def run(args):
    pool_path = Path(args.pool)
    worker = '%s:%d' % (socket.gethostname(), os.getpid())
    done = 0
    while not (Path(args.out) / 'STOP').exists() and (args.max is None or done < args.max):
        if available_gib() < args.min_free_gib:
            time.sleep(60)
            continue
        with locked(pool_path):
            pool = json.loads(pool_path.read_text())
            successes = {}
            for e in pool['entries'].values():
                if e['state'] == 'success':
                    successes[e['source']['session']] = successes.get(e['source']['session'], 0) + 1
            entry = None
            for e in pool['entries'].values():
                if e['state'] != 'pending':
                    continue
                cap = e['source'].get('cap')
                if cap is not None and successes.get(e['source']['session'], 0) + int(e['source'].get('prior_success', 0)) >= cap:
                    e.update(state='capped', finished_at=time.time())
                    continue
                entry = e
                break
            if entry is None:
                atomic_json(pool_path, pool)
                break
            entry.update(state='running', worker=worker, claimed_at=time.time())
            atomic_json(pool_path, pool)
        try:
            outcome = run_entry(entry, args.out, args.video, keep_failed=args.keep_failed)
        except Exception:
            outcome = dict(state='error', reason=traceback.format_exc()[-1500:])
        with locked(pool_path):
            pool = json.loads(pool_path.read_text())
            pool['entries'][entry['id']].update(outcome, finished_at=time.time())
            atomic_json(pool_path, pool)
        print(json.dumps(dict(entry=entry['id'], **{k: outcome.get(k) for k in ('state', 'homed', 'objects', 'job', 'reason')}),
                         ensure_ascii=False), flush=True)
        done += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('build')
    p.add_argument('--sources', required=True)
    p.add_argument('--pool', required=True)
    p.add_argument('--kinds', default=','.join(KINDS))
    p = sub.add_parser('run')
    p.add_argument('--pool', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--min-free-gib', type=float, default=60.)
    p.add_argument('--max', type=int)
    p.add_argument('--video', action='store_true')
    p.add_argument('--keep-failed', action='store_true', help='keep the session directory of a failed run')
    p = sub.add_parser('prune')
    p.add_argument('--pool', required=True)
    p.add_argument('roots', nargs='+', help='run --out directories')
    args = parser.parse_args()
    dict(build=build, run=run, prune=prune)[args.cmd](args)


if __name__ == '__main__':
    main()
