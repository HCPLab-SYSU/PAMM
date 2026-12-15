"""Replay a parked background session offline, on a copy, to study or evaluate the autopilot.

  python -m scripts.park_bench --session SRC_DIR --work WORK_DIR [--mode failed|background] [--video]
                               [--max-steps N] [--frames-every N]

Recover the session in WORK_DIR/session/<id>/ and rewind to the last parked assist.

  --mode failed      re-run that one assist with the current code (no chaining) and record its outcome
  --mode background  hand the rewound session to the built-in background driver of the current code and run
                     until success, a park, or --max-steps

Writes WORK_DIR/result.json, WORK_DIR/video.mp4 (head camera | side view | top view, real time) and
WORK_DIR/frames/*.jpg at phase changes of the running assist.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

COPY = ('session.json', 'checkpoint.pkl', 'events.jsonl', 'branch_actions.npz', 'branches.json',
        'disposition.json')


def copy_session(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for name in COPY:
        if (src / name).is_file() and not (dst / name).exists():
            shutil.copy2(src / name, dst / name)
    if (src / 'objects').is_dir() and not (dst / 'objects').exists():
        shutil.copytree(src / 'objects', dst / 'objects')


def park_context(events_path):
    """The last background park and the assist that ran right before it (same branch)."""
    events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
    parks = [i for i, e in enumerate(events) if e.get('event') == 'background_park']
    if not parks:
        return None
    p = parks[-1]
    park = events[p]
    start = end = None
    for e in reversed(events[:p]):
        if e.get('branch_id') != park['branch_id']:
            continue
        if e.get('event') == 'background_start':
            break
        if e.get('event') == 'assist_end' and end is None:
            end = e
        if e.get('event') == 'assist_start':
            start = e
            break
    starts = [e for e in events[:p] if e.get('event') == 'background_start' and e.get('branch_id') == park['branch_id']]
    return dict(park=park, start=start, end=end, background_start=starts[-1] if starts else None)


def build_env(saved):
    os.environ['PAMM_GRASP_ATTACHMENT'] = 'position'
    os.environ['PAMM_GRASP_ASSIST'] = '0'
    from pamm.interactive_env import PreferenceTidyEnv
    config = {**saved['config'], 'grasp_assist': False, 'preference_scoring': 'deferred',
              'human_contact_response': 'annotate_v2', 'guidance': saved.get('mode', 'guided') == 'guided',
              'defer_images': True}
    config['options'] = {**config.get('options', {}), 'preference_scoring': 'deferred',
                         'human_contact_response': 'annotate_v2'}
    env = PreferenceTidyEnv(config)
    env.reset(seed=config.get('seed'), options=config.get('options'))
    if (config.get('expected_room_identity') and config['expected_room_identity'] != env.room_identity
            or config.get('expected_initial_state_id') and config['expected_initial_state_id'] != env.initial_state_id):
        raise ValueError('Screened physical initial state could not be reproduced')
    env.guidance()
    return env


class Video:
    """Head camera | side view | top view, one frame per ``every`` control steps."""

    def __init__(self, env, path, size=320, every=2, hz=20.):
        self.env, self.path, self.size, self.every = env, Path(path), size, every
        self.fps = hz / every
        self.proc = None

    def frame(self):
        views = self.env.render_views(size=self.size)
        return np.concatenate([views['base'], views['side'], views['top']], axis=1)

    def add(self, step, force=False):
        if not force and step % self.every:
            return None
        image = self.frame()
        if self.proc is None:
            h, w = image.shape[:2]
            self.proc = subprocess.Popen(
                ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                 '-r', f'{self.fps:g}', '-i', '-', '-an', '-c:v', 'libx264', '-crf', '28', '-preset', 'veryfast',
                 '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(self.path)], stdin=subprocess.PIPE)
        self.proc.stdin.write(np.ascontiguousarray(image).tobytes())
        return image

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()


def save_jpeg(image, path):
    from PIL import Image
    Image.fromarray(image).save(path, quality=85)


def run(args):
    from pamm.interactive_session import InteractiveSession
    src, work = Path(args.session), Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    saved = json.loads((src / 'session.json').read_text())
    sid = saved['id']
    copy_session(src, work / 'session' / sid)
    context = park_context(work / 'session' / sid / 'events.jsonl')
    result = dict(schema='mm-park-bench/1', session=sid, source=str(src), mode=args.mode, context=context,
                  request_id=saved.get('request_id'), started_at=time.time())
    if context is None:
        result['error'] = 'no background park in this session'
        return result
    t0 = time.monotonic()
    env = build_env(saved)
    result['build_s'] = round(time.monotonic() - t0, 1)
    t0 = time.monotonic()
    session = InteractiveSession(env, work / 'session', session_id=sid, nickname=saved.get('nickname', 'bench'),
                                 mode=saved.get('mode', 'guided'), heartbeat_timeout=1e9, recover=True)
    result['recover_s'] = round(time.monotonic() - t0, 1)
    start = context['start']
    target = int(start['step']) if start else int(context['park']['step'])
    session.seek(target, context['park']['branch_id'])
    result['rewound_to'] = target
    result['homed_at_rewind'] = session._homed()[0]
    frames = work / 'frames'
    frames.mkdir(exist_ok=True)
    video = Video(env, work / 'video.mp4', every=args.frames_every) if args.video else None
    first = video.add(session.step_number, force=True) if video else None
    if first is not None:
        save_jpeg(first, frames / f'{session.step_number:06d}_start.jpg')
    steps, phase, timeline = 0, None, []
    t0 = time.monotonic()
    try:
        if args.mode == 'failed':
            if start is None:
                result['error'] = 'park without a preceding assist (%s)' % context['park'].get('code')
                return result
            session.auto_chain = False
            session.owner = 'park_bench'
            params = {k: v for k, v in (start.get('params') or {}).items()}
            session.start_assist(start['kind'], params)
            while session.assist is not None and steps < args.max_steps:
                current = session.assist.phase
                if current != phase:
                    timeline.append(dict(step=session.step_number, phase=current))
                    if video:
                        save_jpeg(video.frame(), frames / f'{session.step_number:06d}_{current}.jpg')
                    phase = current
                if session.tick():
                    steps += 1
                    if video:
                        video.add(session.step_number)
                elif session.assist is not None and session.paused:
                    break
            result['rerun'] = session.last_assist
        else:
            session.start_background(by='park_bench')
            outcome = None
            while steps < args.max_steps:
                outcome = session.background_step(resources_ok=True)
                if outcome:
                    break
                assist = session.assist
                key = (assist.kind, assist.phase) if assist is not None else None
                if key != phase:
                    timeline.append(dict(step=session.step_number, kind=key and key[0], phase=key and key[1]))
                    phase = key
                if session.tick():
                    steps += 1
                    if video:
                        video.add(session.step_number)
                elif session.finished:
                    outcome = session.background_step(resources_ok=True) or 'finished'
                    break
            result['outcome'] = outcome or 'step_limit'
            result['background'] = session.background
            result['last_assist'] = session.last_assist
        result['homed'] = session._homed()[0]
        result['objects'] = session._homed()[1]
        result['success'] = bool(getattr(env, '_terminated', False))
        result['end_reason'] = getattr(env, 'end_reason', None)
    finally:
        result['steps'] = steps
        result['run_s'] = round(time.monotonic() - t0, 1)
        result['timeline'] = timeline
        if video:
            last = video.frame()
            save_jpeg(last, frames / f'{session.step_number:06d}_end.jpg')
            video.close()
        result['assists'] = [e for e in session.audit if e.get('event') in ('assist_start', 'assist_end', 'assist_rejected',
                                                                            'background_park', 'background_done')
                             and e.get('wall_time', 0) >= result['started_at']]
        with __import__('contextlib').suppress(Exception):
            session.journal.flush()
        env.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--work', required=True)
    parser.add_argument('--mode', choices=('failed', 'background'), default='failed')
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--max-steps', type=int, default=20000)
    parser.add_argument('--frames-every', type=int, default=2)
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(key, '2')
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    try:
        result = run(args)
    except Exception as exc:
        result = dict(error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
    (work / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: result.get(k) for k in ('session', 'mode', 'rewound_to', 'outcome', 'success', 'homed', 'steps',
                                                 'run_s', 'error')}, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
