"""Identify interrupted workers without reviving or deleting their jobs."""
import hashlib
import json
import os
from pathlib import Path
import socket


def process_identity(pid=None):
    pid = os.getpid() if pid is None else int(pid)
    try:
        machine = hashlib.sha256(Path('/etc/machine-id').read_bytes().strip()).hexdigest()
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
        machine, boot = None, None
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        start, state = fields[19], fields[0]
    except (OSError,IndexError):
        start, state = None, None
    return dict(schema='mm-worker/1',host=socket.gethostname(),machine=machine,boot=boot,
                pid=pid,start_ticks=start,process_state=state)


def owner_status(owner, current=None, probe=process_identity):
    if isinstance(owner,str):
        try:
            owner=json.loads(owner)
        except (ValueError,TypeError):
            return 'unknown_owner'
    if not isinstance(owner,dict) or owner.get('schema') != 'mm-worker/1':
        return 'unknown_owner'
    current = current or process_identity()
    if not owner.get('machine') or owner['machine'] != current.get('machine'):
        return 'unknown_remote_host'
    if not owner.get('boot') or not current.get('boot'):
        return 'unknown_boot'
    if owner['boot'] != current['boot']:
        return 'interrupted_host_reboot'
    live=probe(owner['pid'])
    if live.get('start_ticks') is None or live.get('process_state') == 'Z':
        return 'interrupted_process_exit'
    if live['start_ticks'] != owner.get('start_ticks'):
        return 'interrupted_pid_reuse'
    return 'running'
