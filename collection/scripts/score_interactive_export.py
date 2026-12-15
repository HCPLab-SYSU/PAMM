"""Score one recorded interactive trajectory using the benchmark metrics."""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import time

from pamm.evaluation_metrics import SCHEMA as VERSION, object_cycles, read_export, score

SCHEMA = 'mm-interactive-offline-preferences/3'


class ScoringDeadline(BaseException):
    pass


def _deadline(signum, frame):
    raise ScoringDeadline('Offline Greedy scoring wall deadline reached')


def source_identity(source):
    from pamm.replay_state import file_sha256
    source=Path(source)
    meta=json.loads((source/'manifest.json').read_text())
    artifact=meta.get('artifacts',{}).get('trajectory',{})
    raw=source/artifact.get('relative_path','trajectory.npz')
    if raw.parent.resolve()!=source.resolve():
        raise ValueError('Source trajectory must be inside the export directory')
    digest=file_sha256(raw)
    if artifact.get('sha256') and artifact['sha256']!=digest:
        raise ValueError('Export trajectory checksum changed')
    return meta,raw,dict(job_id=meta['job_id'],manifest_sha256=file_sha256(source/'manifest.json'),
        trajectory_sha256=digest,scoring_version=VERSION,
        branch_id=meta.get('human_source',{}).get('branch_id'))


def cpu_environment(metadata):
    """Open a recorded scene for headless geometry queries."""
    from unittest.mock import patch
    import robosuite
    from pamm.replay_state import recorded_environment
    original_make=robosuite.make
    def headless_make(*args,**kwargs):
        kwargs.update(has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False)
        return original_make(*args,**kwargs)
    with patch.object(robosuite,'make',headless_make):
        return recorded_environment(metadata)


def geometry_references(meta, rows, arrays, source):
    from pamm.evaluation_reference import restore_boundary, cycle_references
    from pamm.replay_state import restore_model

    _, cycles, _, _, _ = object_cycles(meta['initial_component_states'], rows)
    starts = sorted({c['start'] for c in cycles.values()})
    if not starts:
        return dict(cycles={})
    for key, value in meta.get('provenance', {}).get('environment', {}).items():
        if key.startswith(('PAMM_', 'DEMO_')) and key != 'PAMM_ROOT':
            os.environ[key] = str(value)
    os.environ.update(PAMM_GRASP_ASSIST='0', PAMM_GRASP_ATTACHMENT='position')
    env = cpu_environment(meta)
    if env is None:
        raise RuntimeError('Recorded environment construction failed')
    try:
        restore_model(env, json.loads(str(arrays['replay_model_json'])), source)
        from pamm.motion_primitives import ArmController
        from pamm.live_planner import LivePlanner
        from pamm.scene_setup import home_fx
        ctrl = ArmController(env)
        ctrl.grasp_assist = False
        specs = deepcopy(meta['semantic_objects'])
        fixtures = {spec['home']: home_fx(env, spec['home']) for spec in specs.values()}
        ctrl._semantic_specs = specs
        planner = LivePlanner(ctrl, specs, fixtures, 'G')
        ctrl._live_planner = planner

        def restore(index):
            restore_boundary(env, ctrl, arrays, index)
            ctrl._live_planner = planner
            ctrl.grasp_assist = False

        def forbid_step(*args, **kwargs):
            raise RuntimeError('Geometry evaluation must preserve the recorded control boundary')

        env.step = env.sim.step = env.sim.step1 = env.sim.step2 = forbid_step
        return dict(cycles=cycle_references(starts, restore, planner))
    finally:
        env.close()


def score_export(source, output, timeout=300.):
    from pamm.collection_schedule import atomic_manifest
    source,output=Path(source),Path(output)
    if output.exists():
        raise FileExistsError('Offline report already exists')
    if not 1<=float(timeout)<=3600:
        raise ValueError('timeout must be between 1 and 3600 seconds')
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError('Offline scores must be outside the immutable source export')
    meta,_,binding=source_identity(source)
    if meta.get('source')!='interactive_no_assist' or meta.get('grasp_assist') is not False:
        raise ValueError('This evaluator requires a no-assist interactive export')
    result = dict(schema=SCHEMA, source=binding, initial_state_id=meta['initial_state_id'],
                  frames=meta['frames'], errors=[], started_at=time.time())
    started = time.monotonic()
    previous_alarm = signal.signal(signal.SIGALRM, _deadline)
    signal.setitimer(signal.ITIMER_REAL, float(timeout))
    try:
        metadata, rows, arrays = read_export(source)
        references = geometry_references(metadata, rows, arrays, source)
        metrics, _, _ = score(metadata, rows, references)
        result['metrics'] = metrics
        result['status'] = 'completed' if metrics['paper']['PS'] is not None else 'partial'
    except ScoringDeadline:
        result['status'] = 'timeout'
        result['errors'].append(dict(kind='wall_deadline', seconds=timeout))
    except Exception as exc:
        result['status'] = 'failed'
        result['errors'].append(dict(kind=type(exc).__name__, message=str(exc)))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.)
        signal.signal(signal.SIGALRM, previous_alarm)
    result['wall_seconds'] = time.monotonic() - started
    result['finished_at'] = time.time()
    _, _, after = source_identity(source)
    if after != binding:
        raise ValueError('Source changed during offline evaluation')
    atomic_manifest(output, result)
    return result


def main():
    os.nice(10)  # One low-priority CPU worker; live control retains priority.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--timeout',type=float,default=300.)
    args=parser.parse_args()
    result=score_export(args.source,args.output,args.timeout)
    print(json.dumps({k:result[k] for k in ('schema','status','wall_seconds')}),flush=True)
    if result['status']=='failed':
        raise SystemExit(1)


if __name__=='__main__':
    main()
