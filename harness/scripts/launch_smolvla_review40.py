"""Launch the credential-inheriting smoke gate and 40-case VLM-review evaluation."""
from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, PROJECT_ROOT)
os.environ['PYTHONPATH'] = PROJECT_ROOT + (os.pathsep + os.environ['PYTHONPATH']
                                         if os.environ.get('PYTHONPATH') else '')

from pamm_harness.settings import REPO_ROOT, load
from pamm_harness.planner.pamm_runner import dump, run, scene_rows
from pamm_harness.planner.tools.pamm_action_review import validate_config

CONFIG = 'configs/experiments/pamm_smolvla_review40.yaml'


class ReviewResponseError(RuntimeError):
    pass


def smoke_gate(directory):
    audit = json.loads((directory/'artifact_audit.json').read_text())
    report = json.loads((directory/'20_harness/report.json').read_text())
    if audit['status'] != 'passed' or audit['completed'] != 1:
        raise RuntimeError('Smoke artifact audit failed')
    calls = report.get('action_review_calls', 0)
    if not report.get('action_review_enabled') or not calls or calls != report['policy_calls']:
        raise RuntimeError('Smoke must review every actual policy call')
    fallbacks = report.get('action_review_fallbacks', 0)
    valid_rate = (calls-fallbacks)/calls
    if valid_rate < .9 or (fallbacks and not smoke_transient_only(directory)):
        raise ReviewResponseError('Action review failed the 90% valid-response threshold or returned a persistent API error')
    return {'policy_calls': report['policy_calls'], 'review_calls': calls,
            'adjustments': report['action_review_adjustments'],
            'fallbacks': report['action_review_fallbacks'],
            'valid_response_rate': valid_rate,
            'minimum_valid_response_rate': .9,
            'review_seconds': report['action_review_seconds']}


def smoke_transient_only(directory):
    report = json.loads((directory/'20_harness/report.json').read_text())
    log = directory/'20_harness'/f"attempt_{report['attempt']:02d}"/'planner/harness.jsonl'
    errors = [row.get('error') for line in log.read_text().splitlines()
              if (row := json.loads(line)).get('kind') == 'action_review' and row.get('fallback')]
    return bool(errors) and set(errors) <= {'ReadTimeout', 'JSONDecodeError', 'ValueError'}


def worker(cfg, out):
    def status(stage, **extra):
        dump(out/'workflow_status.json', {'stage': stage, 'updated_at': time.time(), **extra})

    def script(name, directory, *extra):
        subprocess.run([sys.executable, f'scripts/{name}', '--out', str(directory), *extra], check=True)

    try:
        if len(scene_rows(cfg)) != 40:
            raise RuntimeError('Expected the fixed 40-case catalog')
        sources = out/'external_source_sha256.json'
        if sources.exists():
            frozen = json.loads(sources.read_text())
            for path, expected in frozen.items():
                if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                    raise RuntimeError(f'Evaluation source changed: {path}')

        smoke_attempts = []
        for attempt in range(1, 4):
            suffix = '_smoke' if attempt == 1 else f'_smoke_retry{attempt:02d}'
            smoke = out.with_name(out.name+suffix)
            status('smoke', output=str(smoke), smoke_attempt=attempt)
            run(replace(cfg, output_root=str(smoke)), ('harness',), [20], 120)
            script('audit_results.py', smoke, '--strict')
            try:
                gate = smoke_gate(smoke)
            except RuntimeError as exc:
                smoke_attempts.append({'output': str(smoke), 'gate': 'failed', 'reason': str(exc)})
                dump(out/'review_smoke_attempts.json', smoke_attempts)
                if attempt < 3 and isinstance(exc, ReviewResponseError) and smoke_transient_only(smoke):
                    continue
                raise
            smoke_attempts.append({'output': str(smoke), 'gate': 'passed', **gate})
            dump(out/'review_smoke_attempts.json', smoke_attempts)
            break
        dump(out/'review_smoke_gate.json', gate)
        status('formal', smoke_gate=gate)
        run(cfg, ('harness',))
        script('audit_results.py', out, '--strict')
        script('report_results.py', out)
        script('summarize_harness40.py', out)
        status('completed', completed=40)
    except Exception as exc:
        status('failed', error_type=type(exc).__name__, error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-stdin', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--lock-fd', type=int)
    parser.add_argument('--check-launch', action='store_true')
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    cfg = load(CONFIG).run_config()
    if args.check_launch:
        child_root = subprocess.check_output([sys.executable, '-c',
            'from pamm_harness.settings import REPO_ROOT; print(REPO_ROOT)'],
            cwd='/tmp', text=True).strip()
        if child_root != PROJECT_ROOT or str(REPO_ROOT) != PROJECT_ROOT:
            raise RuntimeError('Launcher and child must use the isolated checkout')
        print(json.dumps({'status': 'ready', 'project_root': str(REPO_ROOT),
                          'child_project_root': child_root, 'config': CONFIG,
                          'output': cfg.output_root}))
        return
    key_name = cfg.action_review['api_key_env']
    if args.env_stdin:
        packet = json.load(sys.stdin)
        if set(packet) != {key_name} or not isinstance(packet[key_name], str) or not packet[key_name].strip():
            raise ValueError(f'Expected one nonempty environment value: {key_name}')
        os.environ[key_name] = packet[key_name]
        del packet
    validate_config(cfg.action_review, credentials=True)
    out = Path(cfg.output_root)
    out.mkdir(parents=True, exist_ok=True)
    if args.worker:
        if args.lock_fd is None:
            raise ValueError('Worker requires the inherited workflow lock')
        with os.fdopen(args.lock_fd, 'a'):
            worker(cfg, out)
        return
    with (out/'workflow.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({'status': 'already_running', 'output': str(out)}))
            return
        with (out/'workflow.log').open('a') as log:
            process = subprocess.Popen([sys.executable, '-u', 'scripts/launch_smolvla_review40.py',
                '--worker', '--lock-fd', str(lock.fileno())], stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                pass_fds=(lock.fileno(),))
        record = {'pid': process.pid, 'started': time.time(), 'config': CONFIG,
                  'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  'credential_environment_variable': key_name}
        dump(out/'workflow_launch.json', record)
        print(json.dumps({'status': 'started', 'pid': process.pid, 'output': str(out)}))


if __name__ == '__main__':
    main()
