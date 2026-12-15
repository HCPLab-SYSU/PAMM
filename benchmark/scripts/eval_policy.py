"""Evaluate a policy on a versioned PAMM suite and resume completed requests."""
import argparse
import fcntl
import os
import io
import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmark.scripts.score_eval_metrics import add_metric_arguments
from pamm.evaluation_metrics import evaluate_export

from pamm.suite import load_suite, select_rows, suite_digest
from pamm.policy_contract import native_action, open_env, policy_input, scene_prompt, severe_events


def query(url, observation):
    packet = io.BytesIO()
    np.savez(packet, **observation)
    request = urllib.request.Request(url, data=packet.getvalue(), method='POST')
    with urllib.request.urlopen(request, timeout=600) as response:
        with np.load(io.BytesIO(response.read()), allow_pickle=False) as result:
            return result['actions'].copy(), float(result['inference_seconds'])


def run_scene(row, args, directory):
    from pamm.interactive_env import jsonable
    start = time.monotonic()
    env, observation, info = open_env(row['config'], args.contact_response, args.steps)
    video = None
    report = dict(schema='mm-policy-eval/1', request=row['id'], split=row['split'], target=row['config']['target'],
                  n_objects=row['config']['n_tidy'], prompt=scene_prompt(env), policy=args.policy_info, max_steps=env.max_steps,
                  chunk=args.chunk, contact_response=args.contact_response, reset_seconds=time.monotonic() - start)
    try:
        metadata = env.action_metadata()
        if args.video:
            import imageio.v2 as imageio
            video = imageio.get_writer(str(directory / 'rollout.mp4'), fps=20, macro_block_size=1)
        clipped, inference, decisions, ended = 0, 0., 0, False
        started = time.monotonic()
        while not ended:
            actions, seconds = query(args.policy_url, policy_input(observation, report['prompt']))
            if actions.ndim != 2 or not len(actions) or actions.shape[1] != metadata['dimension']:
                raise ValueError('Policy must return a nonempty sequence of native actions')
            inference += seconds
            decisions += 1
            for raw in actions[:args.chunk]:
                action, count = native_action(raw, metadata)
                clipped += count
                observation, _, terminated, truncated, info = env.step(action)
                if video is not None:
                    video.append_data(np.concatenate([observation['image'], observation['wrist_image']], axis=1))
                ended = terminated or truncated
                if ended:
                    break
        objects = info['objects']
        report.update(success=bool(info['success']), end_reason=info['end_reason'], steps=int(info['step']), decisions=decisions,
                      homes=sum(1 for state in objects.values() if state['home'] is True), objects=len(objects),
                      takes=env.observer.takes,
                      severe_events=len(severe_events(info)), quality=info['quality'],
                      clipped_components=clipped, inference_seconds=inference, rollout_seconds=time.monotonic() - started)
        report['clean_success'] = report['success'] and not report['severe_events']
        trajectory = directory / ('trajectory' if args.export else 'trajectory.tmp')
        exported = env.export(trajectory)
        try:
            report['metrics'] = evaluate_export(trajectory, directory, env=env, weights=args.metric_weights, spl=args.spl, ne=args.ne,
                                                spl_cache=args.spl_cache)
        finally:
            if args.export:
                report['export'] = exported
            else:
                import shutil
                shutil.rmtree(trajectory, ignore_errors=True)
                shutil.rmtree(directory / 'replay_models', ignore_errors=True)   # written beside the export
    finally:
        if video is not None:
            video.close()
        env.close()
    return jsonable(report)


def summarize(out):
    groups = defaultdict(list)
    errors = []
    for path in sorted(out.glob('*/report.json')):
        report = json.loads(path.read_text())
        if report.get('scene_error'):
            errors.append(dict(request=report['request'], error=report['scene_error']))
            continue
        groups['all'].append(report)
        if report.get('group'):
            groups[report['group']].append(report)
        groups[f'target_{report["target"]}'].append(report)
        groups[f'objects_{report["n_objects"]}'].append(report)

    def group(reports):
        n = len(reports)
        return dict(scenes=n, success_rate=sum(r['success'] for r in reports) / n,
                    clean_success_rate=sum(r['clean_success'] for r in reports) / n,
                    homed_fraction=sum(r['homes'] for r in reports) / max(1, sum(r['objects'] for r in reports)),
                    severe_scene_rate=sum(r['severe_events'] > 0 for r in reports) / n,
                    mean_steps=sum(r['steps'] for r in reports) / n,
                    end_reasons={
                        reason: sum(r['end_reason'] == reason for r in reports) for reason in {r['end_reason'] for r in reports}})
    summary = dict(schema='mm-policy-eval-summary/1', groups={name: group(rows) for name, rows in sorted(groups.items())},
                   scene_errors=errors)
    from pamm.evaluation_metrics import summarize_metrics
    summary['metrics'] = summarize_metrics(groups, out)
    temporary = out / f'summary.tmp.{time.monotonic_ns()}'
    temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    temporary.replace(out / 'summary.json')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', required=True, choices=('seen161', 'agent40'))
    parser.add_argument('--target', choices=(*'FCSG', 'all'), default='all', help='scenes of this target preference')
    parser.add_argument('--requests', help='comma-separated request ids (default: all of the split and target)')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--shard', default='0/1', help='i/n: this process takes every n-th scene')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--policy-url', default='http://127.0.0.1:5595')
    parser.add_argument('--steps', type=int, help='step budget (default: the catalog configuration, 14000 = 700 s)')
    parser.add_argument('--chunk', type=int, default=10, help='controls executed per policy query')
    parser.add_argument('--contact-response', default='annotate_v2', choices=('annotate_v2', 'strict'))
    parser.add_argument('--video', action='store_true', help='rollout.mp4: head and wrist views')
    parser.add_argument('--export', action='store_true', help='keep the trajectory after scoring')
    add_metric_arguments(parser)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.policy_info = json.load(urllib.request.urlopen(args.policy_url, timeout=30))
    if args.chunk < 1 or args.chunk > args.policy_info['horizon']:
        parser.error(f'--chunk must be within the policy horizon {args.policy_info["horizon"]}')
    catalog = load_suite(args.suite)
    rows = select_rows(args.suite, args.target, args.requests, args.limit, catalog=catalog)
    index, count = map(int, args.shard.split('/'))
    if not 0 <= index < count or (args.steps is not None and args.steps < 1):
        parser.error('Expected a valid shard and a positive control budget')
    from pamm.readonly_assets import install
    install(args.out / '.assets')
    signature = dict(suite=args.suite, catalog_sha256=suite_digest(catalog),
                     steps=args.steps, chunk=args.chunk, contact=args.contact_response,
                     spl=args.spl, ne=args.ne, weights=args.metric_weights,
                     export=args.export, video=args.video,
                     policy={k:v for k,v in args.policy_info.items() if k not in ('load_seconds','time','pid')})
    with (args.out / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = args.out/'run.json'
        if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(signature)):
            parser.error('Output belongs to a different suite, policy or scoring protocol')
        atomic_json(path, signature)
    for row in rows[index::count]:
        directory = args.out / row['id']
        directory.mkdir(exist_ok=True)
        with (directory/'.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (directory / 'report.json').exists():
                continue
            try:
                report = run_scene(row, args, directory)
            except (ValueError, RuntimeError) as exc:
                if not any(word in str(exc) for word in ('rejected','could not be reproduced')):
                    raise
                report = dict(request=row['id'], scene_error=str(exc))
            report.update(suite=args.suite, group=row.get('group'), case_index=row.get('case_index'),
                          layout_id=row['layout_id'], training_demonstration=row['training_demonstration'])
            atomic_json(directory/'report.json', report)
            print(row['id'], report.get('end_reason', report.get('scene_error')), flush=True)
    with (args.out / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(json.dumps(summarize(args.out)['groups'].get('all')), flush=True)


def atomic_json(path, value):
    temporary = path.with_suffix(f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    os.replace(temporary, path)


if __name__ == '__main__':
    main()
