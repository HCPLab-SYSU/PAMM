"""Version-bound durable catalog for resident human scene workers."""
import hashlib
import json
from pathlib import Path

SCHEMA = 'mm-human-preheat/2'


def code_digest(root):
    digest = hashlib.sha256()
    for folder in ('pamm', 'scripts'):
        for path in sorted((Path(root)/folder).rglob('*.py')):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def preheat_key(config, revision):
    payload = dict(schema=SCHEMA, config=config, revision=revision, grasp_assist=False)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def scan_preheated(directory, revision):
    result = {}
    if directory is None or not Path(directory).is_dir():
        return result
    for path in Path(directory).glob('*.json'):
        try:
            row = json.loads(path.read_text())
            if (row.get('schema') == SCHEMA and row.get('revision') == revision
                    and row.get('key') == preheat_key(row['config'], revision)):
                result[row['key']] = row
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return result


class SimulationClock:
    """Rebase the frame clock after a delayed frame."""
    def __init__(self, now, hz=20.):
        self.deadline = now
        self.overruns = 0
        self.hz = float(hz)

    def advance(self, started, finished, speed):
        period = 1. / self.hz / speed
        self.deadline += period
        if self.deadline < finished:
            self.overruns += 1
            self.deadline = max(started + period, finished)
