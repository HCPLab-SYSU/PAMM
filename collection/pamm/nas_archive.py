"""Stage immutable local results, then publish only after another host reads them."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

from .collection_schedule import atomic_manifest
from .collection_contract import manifest_digest
from .job_lifecycle import process_identity

SCHEMA = 'mm-nas-archive/1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def safe_name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', value):
        raise ValueError('Invalid archive identity')
    return value


def checked_path(directory, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError('Invalid archive member')
    candidate = directory/path
    if not candidate.resolve().is_relative_to(directory.resolve()) or candidate.is_symlink():
        raise ValueError('Archive member escapes directory')
    return candidate


def stage(source, nas_root, batch, machine=None):
    source, nas_root = Path(source), Path(nas_root)
    machine = machine or process_identity()['machine']
    meta = json.loads((source/'manifest.json').read_text())
    if meta.get('human_source'):
        from .human_disposition import excluded
        if excluded(meta):
            raise ValueError('Abandoned or unresolved human session; keep audit data in session storage')
    if meta.get('status') in (None, 'running', 'finalizing'):
        raise ValueError('Cannot archive an active or unknown result')
    key = safe_name(meta['job_id'])
    directory = nas_root/safe_name(batch)
    final = directory/key
    if final.exists():
        manifest = json.loads((final/'archive_manifest.json').read_text())
        if manifest['source_manifest_sha256'] != sha256(source/'manifest.json'):
            raise ValueError('Existing archive belongs to a different result')
        verify(final)
        if not (final/'COMPLETE.json').exists():
            raise ValueError('Published archive lacks completion receipt')
        return dict(status='archived', directory=str(final), job_id=key)
    pending = directory/('.pending-'+key)
    pending.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    members = {str(Path('job')/path.relative_to(source)):path
               for path in source.rglob('*') if path.is_file()}
    dependency = meta.get('artifacts', {}).get('replay_model')
    if dependency is None and (source/'partial_checkpoint.json').exists():
        checkpoint = json.loads((source/'partial_checkpoint.json').read_text())
        dependency = (checkpoint.get('replay_model') or {}).get('binary_artifact')
    if dependency:
        relative = Path(dependency['relative_path'])
        if len(relative.parts) != 3 or relative.parts[:2] != ('..', 'replay_models'):
            raise ValueError('Unexpected external replay model path')
        members[str(Path('replay_models')/relative.name)] = source/relative
    copied = []
    try:
        for relative, path in sorted(members.items()):
            if path.is_symlink():
                raise ValueError('Symlink in immutable result')
            target = checked_path(pending, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            before = path.stat()
            digest = sha256(path)
            with path.open('rb') as reader, target.open('xb') as writer:
                shutil.copyfileobj(reader, writer, 8*1024*1024)
                writer.flush()
                os.fsync(writer.fileno())
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('Source changed during archival')
            if sha256(target) != digest:
                raise ValueError('NAS copy checksum mismatch')
            copied.append(dict(path=relative, bytes=before.st_size, sha256=digest))
        manifest = dict(schema=SCHEMA, job_id=key, batch=batch, source_machine=machine,
            source_manifest_sha256=sha256(source/'manifest.json'), members=copied,
            copy_seconds=time.monotonic()-started, bytes=sum(row['bytes'] for row in copied))
        atomic_manifest(pending/'archive_manifest.json', manifest)
        return dict(status='pending_peer', directory=str(pending), job_id=key,
                    bytes=manifest['bytes'], copy_seconds=manifest['copy_seconds'])
    except BaseException as exc:
        atomic_manifest(pending/'ARCHIVE_ERROR.json', dict(error=repr(exc), local_retained=True))
        raise


def verify(directory):
    directory = Path(directory)
    manifest = json.loads((directory/'archive_manifest.json').read_text())
    if manifest.get('schema') != SCHEMA:
        raise ValueError('Unsupported archive schema')
    expected = set()
    for row in manifest['members']:
        if row['path'] in expected:
            raise ValueError('Duplicate archive member')
        expected.add(row['path'])
        path = checked_path(directory, row['path'])
        if path.stat().st_size != row['bytes'] or sha256(path) != row['sha256']:
            raise ValueError('Archive checksum mismatch: '+row['path'])
    if 'job/manifest.json' not in expected or sha256(directory/'job/manifest.json') != manifest['source_manifest_sha256']:
        raise ValueError('Archive lacks bound source manifest')
    actual = {str(p.relative_to(directory)) for folder in ('job', 'replay_models')
              for p in (directory/folder).rglob('*') if p.is_file()}
    if actual != expected:
        raise ValueError('Archive contains undeclared or missing files')
    return manifest


def verify_and_publish(directory, machine=None):
    directory = Path(directory)
    started = time.monotonic()
    manifest = verify(directory)
    machine = machine or process_identity()['machine']
    if machine == manifest['source_machine']:
        raise ValueError('Publication requires an independent host read')
    final = directory.parent/safe_name(manifest['job_id'])
    if directory.name != '.pending-'+manifest['job_id'] or final.exists():
        raise ValueError('Expected a pending archive and an available destination')
    receipt = dict(schema=SCHEMA, job_id=manifest['job_id'], verifier_machine=machine,
        source_machine=manifest['source_machine'], archive_manifest_sha256=manifest_digest(manifest),
        read_seconds=time.monotonic()-started, bytes=manifest['bytes'], verified_at=time.time())
    atomic_manifest(directory/'COMPLETE.json', receipt)
    os.rename(directory, final)
    return dict(status='archived', directory=str(final), **receipt)


def dispatch_capacity(local_root, pending_archives, concurrent, min_free_gib=20):
    free = shutil.disk_usage(local_root).free
    # Reserve a worst-case raw/chunk/model allowance for every running slot.
    required = (min_free_gib+4*concurrent)*1024**3
    return dict(allowed=free >= required and pending_archives < concurrent,
                free_bytes=free, required_bytes=required, pending_archives=pending_archives)
