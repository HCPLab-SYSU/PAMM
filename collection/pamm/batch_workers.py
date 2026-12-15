"""Host-local dispatch and explicit storage/resource gates for frozen attempts."""
import json
import csv
import io
import subprocess
from pathlib import Path

from .collection_contract import manifest_digest
from .runtime import validate_execution


def local_queue(path):
    path = Path(path).resolve()
    mounts = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        fields = line.split()
        separator = fields.index('-')
        mount = Path(fields[4].replace('\\040', ' '))
        if path == mount or mount in path.parents:
            mounts.append((len(mount.parts), fields[separator+1]))
    filesystem = max(mounts, default=(0, 'unknown'))[1]
    if filesystem in ('cifs', 'smb3', 'nfs', 'nfs4', 'fuse.sshfs', 'unknown'):
        raise ValueError('SQLite queue requires a verified local filesystem')


def assigned_requests(batch, machine, evidence=None):
    if batch.get('schema') != 'mm-concurrent-batch/1':
        raise ValueError('Unsupported concurrent batch')
    if manifest_digest({k:v for k,v in batch.items() if k != 'sha256'}) != batch.get('sha256'):
        raise ValueError('Frozen batch digest mismatch')
    requests = batch['requests']
    if not requests or any(not row.get('worker_machine') for row in requests):
        raise ValueError('Every request must be assigned before dispatch')
    if batch.get('purpose') == 'final_acceptance':
        from .smoke_batch import validate_quartets
        if len(requests) != 8 or any(row.get('n_tidy') != 4 or row.get('max_steps') != 14000 or
                                    row.get('max_wall_seconds') != 3600 for row in requests):
            raise ValueError('Final acceptance requires the eight bounded four-object requests')
        validate_quartets(requests)
    ids = [manifest_digest(row) for row in requests]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate frozen request')
    cases = [manifest_digest({k:v for k,v in row.items() if k != 'worker_machine'}) for row in requests]
    if len(cases) != len(set(cases)):
        raise ValueError('Attempt assigned to multiple hosts')
    assigned = [row for row in requests if row['worker_machine'] == machine]
    if not assigned:
        raise ValueError('No work assigned to this host')
    if len({manifest_digest(row.get('execution', {})) for row in assigned}) != 1:
        raise ValueError('Host batch must use one frozen code/configuration snapshot')
    for row in assigned:
        validate_execution(row, evidence)
    return assigned


def available_memory():
    values = {line.split(':')[0]: int(line.split()[1])*1024
              for line in Path('/proc/meminfo').read_text().splitlines()}
    available = values['MemAvailable']
    # Containers expose host /proc/meminfo even when their cgroup is much smaller.
    root = Path('/sys/fs/cgroup')
    for limit_file, used_file in [('memory.max','memory.current'),
                                  ('memory/memory.limit_in_bytes','memory/memory.usage_in_bytes')]:
        try:
            limit = (root/limit_file).read_text().strip()
            if limit != 'max':
                available = min(available, max(0, int(limit)-int((root/used_file).read_text())))
        except (OSError, ValueError):
            continue
    return available


def gpu_sample(indices):
    try:
        fields = ['index', 'utilization.gpu', 'memory.used', 'memory.total',
                  'ecc.errors.uncorrected.volatile.total']
        result = subprocess.run(['nvidia-smi', '--query-gpu='+','.join(fields),
                                 '--format=csv,noheader,nounits'], capture_output=True,
                                text=True, timeout=5, check=True)
        rows = []
        for values in csv.reader(io.StringIO(result.stdout), skipinitialspace=True):
            if int(values[0]) not in indices:
                continue
            rows.append(dict(index=int(values[0]), utilization=float(values[1]),
                used_mib=float(values[2]), total_mib=float(values[3]),
                uncorrected_errors=int(values[4]) if values[4].isdigit() else None))
        if {row['index'] for row in rows} != set(indices):
            raise ValueError('Requested GPU is absent')
        return dict(devices=rows, error='uncorrected_gpu_error' if any(
            row['uncorrected_errors'] for row in rows) else None)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(devices=[], error=repr(exc))


def ramp_gate(previous, current):
    allowed = (previous['slots'], current['slots']) in ((4,6), (6,8))
    allowed &= min(previous['seconds'], current['seconds']) >= 1800
    allowed &= previous['throughput'] > 0 and current['throughput'] >= 1.15*previous['throughput']
    allowed &= current['min_available_memory_bytes'] >= 20*1024**3
    allowed &= not any(current.get(k) for k in ('gpu_errors', 'storage_errors', 'new_timeout_errors'))
    return dict(accepted=bool(allowed), selected_slots=current['slots'] if allowed else previous['slots'])
