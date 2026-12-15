"""Journal trusted, server-owned checkpoints and shared snapshots."""
import contextlib
from dataclasses import dataclass
import io
import importlib
from collections import deque
import os
from pathlib import Path
import pickle
import uuid
import weakref
import queue
import threading
import zlib


@dataclass(frozen=True)
class Snapshot:
    state: dict


class Journal:
    def __init__(self, directory, *, async_io=False):
        self.directory = Path(directory)
        self.objects = self.directory / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.known = {}
        self.loaded = {}
        self.model_content = {}
        self._writes = queue.Queue(maxsize=2048) if async_io else None
        self._handles, self._dirty = {}, set()
        self._error = None
        self._pack_id = uuid.uuid4().hex
        self._pack_offset = 0
        self._pending_bytes = 0
        self._byte_lock = threading.Lock()
        if async_io:
            self._thread = threading.Thread(target=self._writer, daemon=True, name='human-nas-writer')
            self._thread.start()

    def check(self):
        if self._error is not None:
            raise OSError('NAS journal write failed; recording must stop') from self._error

    def _writer(self):
        while True:
            item = self._writes.get()
            batch = [item]
            if item is not None:
                for _ in range(63):
                    try:
                        batch.append(self._writes.get_nowait())
                    except queue.Empty:
                        break
            try:
                if item is None:
                    self._close_handles()
                    return
                if self._error is None:
                    appends, publications, other = {}, {}, []
                    for path, data, mode, publish in batch:
                        if mode == 'ab':
                            appends.setdefault(path, []).append(data)
                        elif publish is not None:
                            publications[path] = (path, data, mode, publish)
                        else:
                            other.append((path, data, mode, publish))
                    # All referenced objects and the ordered event prefix are
                    # durable before publishing the newest checkpoint in batch.
                    for path, chunks in appends.items():
                        self._write(path, b''.join(chunks), 'ab', None)
                    if publications or other or self._writes.empty():
                        self._sync()
                    for args in other + list(publications.values()):
                        self._write(*args)
            except Exception as exc:
                self._error = exc
            finally:
                if item is not None:
                    with self._byte_lock:
                        self._pending_bytes -= sum(len(row[1]) for row in batch)
                for _ in batch:
                    self._writes.task_done()

    def _write(self, path, data, mode, publish=None):
        if mode == 'ab' and self._writes is not None:
            stream = self._handles.get(path)
            if stream is None:
                created = not path.exists()
                stream = self._handles[path] = path.open('ab')
                if created:
                    os.fsync(stream.fileno())
                    self._fsync_directory(path.parent)
            stream.write(data)
            stream.flush()
            self._dirty.add(path)
            return
        with path.open(mode) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if publish is not None:
            os.replace(path, publish)
        self._fsync_directory(path.parent)

    @staticmethod
    def _fsync_directory(directory):
        descriptor = os.open(directory, os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _sync(self):
        for path in list(self._dirty):
            os.fsync(self._handles[path].fileno())
            self._dirty.discard(path)

    def _close_handles(self):
        try:
            if self._error is None:
                self._sync()
        except Exception as exc:
            self._error = exc
        finally:
            for stream in self._handles.values():
                with contextlib.suppress(Exception):
                    stream.close()
            self._handles.clear()

    def _submit(self, path, data, mode, publish=None):
        self.check()
        if self._writes is None:
            return self._write(path, data, mode, publish)
        with self._byte_lock:
            if self._pending_bytes + len(data) > 256 * 1024**2:
                raise OSError('NAS journal backlog exceeded 256 MiB; pause recording')
            self._pending_bytes += len(data)
        try:
            self._writes.put_nowait((path, data, mode, publish))
        except queue.Full:
            with self._byte_lock:
                self._pending_bytes -= len(data)
            raise OSError('NAS journal queue is full; pause recording')

    def append_event(self, data):
        self._submit(self.directory / 'events.jsonl', data.encode('utf8'), 'ab')

    def flush(self):
        if self._writes is not None:
            self._writes.join()
        self.check()

    def io_status(self):
        return dict(pending_writes=self._writes.unfinished_tasks if self._writes is not None else 0,
                    pending_bytes=self._pending_bytes, error=str(self._error) if self._error else None)

    def close(self):
        self.flush()
        if self._writes is not None:
            self._writes.put(None)
            self._thread.join()

    @staticmethod
    def _external(value):
        return isinstance(value, Snapshot) or (type(value).__module__ == "pamm.interactive_env" and
            type(value).__name__ in ("HistoryNode", "HistoryPrefix", "ImmutableHistory", "ReplayModel"))

    @staticmethod
    def _model_key(value):
        if type(value).__name__ != "ReplayModel" or not hasattr(value, "manifest"):
            return None
        manifest=value.manifest
        fields=("binary_sha256","xml_sha256","schema","state","mujoco_version","model_source")
        if not manifest.get("binary_sha256") or not manifest.get("xml_sha256"):
            return None
        return tuple(manifest.get(key) for key in fields)

    def _identity(self, value):
        found = self.known.get(id(value))
        if found and found[0]() is value:
            return found[1]
        content=self._model_key(value)
        if content in self.model_content:
            key=self.model_content[content]
            self._remember(value,key)
            return key
        return None

    def _remember(self, value, key):
        self.known[id(value)] = (weakref.ref(value), key)
        content=self._model_key(value)
        if content is not None:
            self.model_content[content]=key

    def _store(self, value):
        known = self._identity(value)
        if known:
            return known
        # Store linked transitions oldest first, avoiding Python recursion depth
        # on a long previously unsaved branch.
        if type(value).__name__ == "HistoryNode":
            todo, node = [], value
            while node is not None and self._identity(node) is None:
                todo.append(node)
                node = node.previous
            for node in reversed(todo):
                self._store_one(node)
            return self._identity(value)
        return self._store_one(value)

    def _store_one(self, value):
        data = self._dumps(value, skip=value)
        if self._writes is not None:
            data = zlib.compress(data, level=1)
            key = ('packed-z1-v1', self._pack_id, self._pack_offset, len(data))
            self._submit(self.objects / (self._pack_id + '.pack'), data, 'ab')
            self._pack_offset += len(data)
        else:
            key = uuid.uuid4().hex
            self._submit(self.objects / (key + '.pkl'), data, 'xb')
        self._remember(value, key)
        return key

    def _dumps(self, value, skip=None):
        journal = self
        stream = io.BytesIO()
        class Writer(pickle.Pickler):
            def persistent_id(self, obj):
                if obj is not skip and journal._external(obj):
                    return ("human-checkpoint-object-v1", journal._store(obj), type(obj).__module__, type(obj).__name__)
                return None
        Writer(stream, protocol=5).dump(value)
        return stream.getvalue()

    def _loads(self, data):
        journal = self
        pending = deque()
        class Reader(pickle.Unpickler):
            def persistent_load(self, identity):
                kind, key, module, name = identity
                permitted = ((module == __name__ and name == 'Snapshot') or
                    (module == 'pamm.interactive_env' and name in ('HistoryNode','HistoryPrefix','ImmutableHistory','ReplayModel')))
                packed = isinstance(key, tuple) and len(key) == 4 and key[0] == 'packed-z1-v1'
                file_key = key[1] if packed else key
                valid_key = isinstance(file_key, str) and len(file_key) == 32 and all(c in '0123456789abcdef' for c in file_key)
                if packed:
                    valid_key = valid_key and type(key[2]) is int and type(key[3]) is int and key[2] >= 0 and key[3] > 0
                if kind != 'human-checkpoint-object-v1' or not permitted or not valid_key:
                    raise pickle.UnpicklingError('Invalid checkpoint object reference')
                if key not in journal.loaded:
                    cls = getattr(importlib.import_module(module), name)
                    # A forward shell lets long linked histories be resolved by
                    # a work queue, never a recursive unpickle call chain.
                    shell = object.__new__(cls)
                    journal.loaded[key] = shell
                    journal._remember(shell,key)
                    pending.append((key,shell))
                return journal.loaded[key]
        result = Reader(io.BytesIO(data)).load()
        while pending:
            key,shell = pending.popleft()
            if isinstance(key, tuple):
                with (journal.objects / (key[1]+'.pack')).open('rb') as stream:
                    stream.seek(key[2])
                    data = stream.read(key[3])
                if len(data) != key[3]:
                    raise pickle.UnpicklingError('Incomplete packed checkpoint object')
                data = zlib.decompress(data)
            else:
                data = (journal.objects/(key+'.pkl')).read_bytes()
            value = Reader(io.BytesIO(data)).load()
            if type(value) is not type(shell):
                raise pickle.UnpicklingError('Checkpoint object type mismatch')
            vars(shell).update(vars(value))
            journal._remember(shell,key)
        return result

    def save(self, state):
        # Compressed (about 10x): the current branch's packed actions grow the
        # checkpoint with the session and it is rewritten on every persist.
        data = zlib.compress(self._dumps(state), 1)
        temporary = self.directory / "checkpoint.pending"
        self._submit(temporary, data, 'wb', self.directory / 'checkpoint.pkl')

    def load(self):
        self.flush()
        data = (self.directory / "checkpoint.pkl").read_bytes()
        data = zlib.decompress(data)
        return self._loads(data)
