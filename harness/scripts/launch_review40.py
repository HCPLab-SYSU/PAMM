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

from pamm_harness.settings import REPO_ROOT, load
from pamm_harness.planner.pamm_runner import dump, run, scene_rows
from pamm_harness.planner.tools.pamm_action_review import validate_config

CONFIG = 'configs/experiments/pamm_pi05_review40.yaml'


def smoke_gate(directory):
    audit = json.loads((directory/'artifact_audit.json').read_text())
    report = json.loads((directory/'20_harness/report.json').read_text())
    if audit['status'] != 'passed' or audit['completed'] != 1:
        raise RuntimeError('Smoke artifact audit failed')
    calls = report.get('action_review_calls', 0)
    if not report.get('action_review_enabled') or not calls or calls != report['policy_calls']:
        raise RuntimeError('Smoke must review every actual policy call')
    if report.get('action_review_fallbacks', 0):
        raise RuntimeError('Action review failed during the smoke test')
    return {'policy_calls': report['policy_calls'], 'review_calls': calls,
            'adjustments': report['action_review_adjustments'],
            'fallbacks': report['action_review_fallbacks'],
            'review_seconds': report['action_review_seconds']}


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

        smoke = out.with_name(out.name+'_smoke')
        status('smoke', output=str(smoke))
        run(replace(cfg, output_root=str(smoke)), ('harness',), [20], 120)
        script('audit_results.py', smoke, '--strict')
        gate = smoke_gate(smoke)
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
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    cfg = load(CONFIG).run_config()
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
            process = subprocess.Popen([sys.executable, '-u', 'scripts/launch_review40.py',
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
