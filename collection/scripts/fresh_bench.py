"""Run one fresh scene with the service's background driver, offline (any robot: PAMM_ROBOT selects it).

  python -m scripts.fresh_bench --config CFG.json --work WORK_DIR [--video] [--max-steps N] [--frames-every N]

CFG is a scene configuration as stored in a scene-pool entry (``config``). The environment is built as the server
worker builds a new session from that entry, a new interactive session is created in WORK_DIR/session/, and it is
handed to the built-in background driver (InteractiveSession.background_step: assists, retries after rewinding,
replanning) until success, a park, or --max-steps. This is the "fully automatic full success per fresh scene"
measure used to compare robots. Writes WORK_DIR/result.json (+ video.mp4 with --video).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--work', required=True)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--max-steps', type=int, default=30000)
    parser.add_argument('--frames-every', type=int, default=4)
    args = parser.parse_args()
    from collection.scripts.park_bench import build_env, Video
    from pamm.interactive_session import InteractiveSession
    from pamm.robots import profile as robot_profile
    if robot_profile.get(os.environ.get('PAMM_ROBOT', 'PandaOmron')).adopts_franka_scenes:
        # Room and initial-state IDs identify the original Franka configuration.
        build = build_env

        def build_env(saved):
            saved = dict(saved, config={k: v for k, v in saved['config'].items()
                                        if k not in ('expected_room_identity', 'expected_initial_state_id')})
            return build(saved)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.config).read_text())
    result = dict(schema='mm-fresh-bench/1', config=str(args.config), robot=os.environ.get('PAMM_ROBOT', 'PandaOmron'),
                  request=config.get('episode', {}).get('episode_id'), started_at=time.time())
    try:
        t0 = time.monotonic()
        env = build_env(dict(config=config, mode='guided'))
        result['build_s'] = round(time.monotonic() - t0, 1)
        session = InteractiveSession(env, work / 'session', nickname='fresh_bench', mode='guided',
                                     heartbeat_timeout=1e9)
        video = Video(env, work / 'video.mp4', every=args.frames_every,
                      hz=float(getattr(env.env, 'control_freq', 20))) if args.video else None
        if video:
            video.add(session.step_number, force=True)
        session.start_background(by='fresh_bench')
        steps, outcome, timeline, phase = 0, None, [], None
        t0 = time.monotonic()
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
        if video:
            video.close()
        homed, total = session._homed()
        result.update(outcome=outcome or 'step_limit', success=outcome == 'success', homed=homed, objects=total,
                      steps=session.step_number, run_s=round(time.monotonic() - t0, 1),
                      background=session.background, last_assist=session.last_assist,
                      retries=[e for e in session.audit if e['event'] in ('background_retry', 'background_retry_skipped',
                                                                         'replan', 'background_floor_rescue')][-40:],
                      timeline=timeline[-400:])
    except Exception:
        result['error'] = traceback.format_exc()
    result['finished_at'] = time.time()
    (work / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: result.get(k) for k in ('request', 'robot', 'outcome', 'homed', 'objects', 'steps', 'error')},
                     ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
