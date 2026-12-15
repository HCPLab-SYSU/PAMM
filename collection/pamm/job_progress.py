"""Observable, cooperative job limits and durable partial trajectory chunks."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import faulthandler
import json
import os
from pathlib import Path
import threading
import time

import numpy as np

from .collection_schedule import atomic_manifest

_active = ContextVar("collection_progress", default=None)


class WallTimeLimit(RuntimeError):
    pass


def motion_phase(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        monitor = _active.get()
        # The decorator also supports standalone, argument-free progress phases.
        if not args:
            if monitor is None:
                return function(*args, **kwargs)
            with monitor.phase(function.__name__):
                return function(*args, **kwargs)
        ctrl = args[0]
        stack = getattr(ctrl, '_motion_stack', [])
        ctrl._motion_stack = stack
        stack.append(function.__name__)
        previous_placement = getattr(ctrl, '_placement_context', None)
        if function.__name__ == 'place':
            fixture = args[3] if len(args) > 3 else kwargs.get('home_fixture')
            ctrl._placement_context = dict(body=args[1], fixture=getattr(fixture, 'name', None))
        try:
            if monitor is None:
                return function(*args, **kwargs)
            with monitor.phase(function.__name__):
                return function(*args, **kwargs)
        finally:
            if function.__name__ == 'place':
                ctrl._placement_context = previous_placement
            # A preview replaces plain controller state, including this list.
            ctrl._motion_stack.pop()
    return wrapped


class JobProgress:
    def __init__(self, output, max_wall_seconds=3600, heartbeat_seconds=60,
                 stall_seconds=300, chunk_frames=256):
        if min(max_wall_seconds, heartbeat_seconds, stall_seconds, chunk_frames) <= 0:
            raise ValueError("Progress limits must be positive")
        self.output = Path(output)
        self.max_wall_seconds = max_wall_seconds
        self.heartbeat_seconds, self.stall_seconds = heartbeat_seconds, stall_seconds
        self.chunk_frames = chunk_frames
        self.started = self.last_progress = time.monotonic()
        self.last_dump = self.started
        self.stack, self.timings, self.object = [], {}, None
        self.formal_steps = self.preview_steps = self.saved_frames = 0
        self.work_units = {}
        self.chunks, self.model, self.recorder = [], None, None
        self.segments, self.actions = [], []
        self._stop = threading.Event()
        from .resource_usage import ResourceUsage
        self.resources = ResourceUsage()

    def __enter__(self):
        from .durable_log import DurableLog
        from .job_lifecycle import process_identity
        self.log = DurableLog(self.output/'run.log').__enter__()
        self.worker = process_identity()
        self.token = _active.set(self)
        self.thread = threading.Thread(target=self._heartbeat, name="collection-heartbeat", daemon=True)
        self.thread.start()
        self.publish()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self.thread.join(timeout=5)
        _active.reset(self.token)
        try:
            self.publish(finished=True)
        finally:
            self.log.__exit__()

    def check_budget(self):
        if time.monotonic()-self.started >= self.max_wall_seconds:
            raise WallTimeLimit(f"wall_time_limit_{self.max_wall_seconds}s")
        if os.environ.get('COLLECT_JOB_STORAGE_BYTES') and self.saved_frames:
            from .storage_budget import StorageBudget
            import shutil
            # Stop cooperatively before finalization needs another full copy.
            if 2*sum(row['bytes'] for row in self.chunks) > .8*int(os.environ['COLLECT_JOB_STORAGE_BYTES']):
                raise StorageBudget('checkpoint_allowance_reached')
            if shutil.disk_usage(self.output).free < 2*1024**3:
                raise StorageBudget('local_free_space_floor')

    def work(self, name, units=1):
        """Non-physics progress, e.g. compressed rows or exported frames."""
        self.work_units[name] = self.work_units.get(name,0)+units
        self.last_progress = time.monotonic()

    @contextmanager
    def phase(self, name, enforce_budget=True):
        if enforce_budget:
            self.check_budget()
        self.stack.append(name)
        start = time.monotonic()
        self.last_progress = start
        try:
            yield
        finally:
            self.timings[name] = self.timings.get(name, 0.) + time.monotonic()-start
            self.stack.pop()
            self.last_progress = time.monotonic()

    def bind(self, ctrl):
        original = ctrl.env.step
        def step(action, *args, **kwargs):
            self.check_budget()
            response = original(action, *args, **kwargs)
            if ctrl.on_step is None:
                self.preview_steps += 1
            else:
                self.formal_steps += 1
            self.last_progress = time.monotonic()
            return response
        ctrl.env.step = step

    def attach(self, recorder, segments, actions):
        self.recorder, self.segments, self.actions = recorder, segments, actions
        recorder.checkpoint_callback = self.maybe_checkpoint

    def segment(self, kind, obj):
        self.flush()
        self.object = obj
        self.last_progress = time.monotonic()
        self.publish(action_kind=kind)

    def maybe_checkpoint(self):
        if len(self.recorder.transitions)-self.saved_frames >= self.chunk_frames:
            self.flush()

    def flush(self):
        if self.recorder is None or len(self.recorder.transitions) <= self.saved_frames:
            return
        # Saving is allowed after the cooperative wall limit. Publishing this
        # phase distinguishes compression/I/O from a stalled physical primitive.
        start = time.monotonic()
        self.stack.append('save_partial')
        self.publish()
        try:
            self._flush()
        finally:
            self.timings['save_partial'] = self.timings.get('save_partial', 0.) + time.monotonic()-start
            self.stack.pop()
            self.last_progress = time.monotonic()

    def _flush(self):
        if self.recorder is None:
            return
        end = len(self.recorder.transitions)
        if end <= self.saved_frames:
            return
        from .replay_state import externalize_model, file_sha256
        from .trajectory_schema import component_arrays, aligned_next_states
        rows = self.recorder.transitions[self.saved_frames:end]
        if self.model is None:
            self.model = externalize_model(rows[0]["replay_model"], self.output)
        arrays = component_arrays(rows, replay_model=self.model)
        geometry_schema = getattr(self.recorder, 'observation_geometry', None)
        if geometry_schema is not None:
            arrays['observation_geometry'] = np.array(geometry_schema)
        arrays.update({key: np.stack([r["obs"][key] for r in rows]) for key in rows[0]["obs"]})
        arrays["action"] = np.stack([r["action"] for r in rows])
        final = self.recorder.final_obs
        arrays["next_state"] = np.stack([r["next_obs"]["state"] for r in rows]) if all("next_obs" in r for r in rows) else aligned_next_states(arrays["state"], final["state"])
        arrays.update({"final_"+k: v for k, v in final.items()})
        arrays["frame_start"] = np.array(self.saved_frames)
        arrays["frame_stop"] = np.array(end)
        path = self.output / "chunks" / f"{self.saved_frames:08d}-{end:08d}.npz"
        path.parent.mkdir(exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("xb") as stream:
            from .storage_budget import BudgetWriter
            np.savez_compressed(BudgetWriter(stream, self.output), **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        self.chunks.append(dict(path=str(path.relative_to(self.output)), start=self.saved_frames,
                                stop=end, bytes=path.stat().st_size, sha256=file_sha256(path)))
        self.saved_frames = end
        atomic_manifest(self.output/"partial_checkpoint.json", dict(schema="mm-partial-checkpoint/1",
            frames=end, chunks=self.chunks, replay_model=self.model,
            observation_geometry=geometry_schema,
            segments=self.segments, actions=self.actions, quality_review_required=True,
            finalized=False, note="Interrupted-job evidence; final trajectory supersedes checkpoints"))

    def publish(self, **extra):
        now = time.monotonic()
        row = dict(phase=list(self.stack), object=self.object, formal_steps=self.formal_steps,
                   preview_steps=self.preview_steps, saved_frames=self.saved_frames,
                   wall_seconds=now-self.started, no_progress_seconds=now-self.last_progress,
                   stalled=now-self.last_progress >= self.stall_seconds,
                   phase_seconds=dict(self.timings), work_units=dict(self.work_units), **extra)
        row['resources'] = self.resources.sample()
        row['worker'] = self.worker
        # Thread-specific temporary names avoid heartbeat/final publication races.
        path = self.output/"progress.json"
        temporary = path.with_name(f"progress.{threading.get_ident()}.tmp")
        with temporary.open("w") as stream:
            json.dump(row, stream, ensure_ascii=False)
        temporary.replace(path)
        return row

    def _heartbeat(self):
        while not self._stop.wait(self.heartbeat_seconds):
            row = self.publish()
            print("[heartbeat] " + json.dumps(row, ensure_ascii=False), flush=True)
            now = time.monotonic()
            if row["stalled"] and now-self.last_dump >= self.stall_seconds:
                with (self.output/"stalled_stacks.log").open("a") as stream:
                    stream.write(json.dumps(row)+"\n")
                    stream.flush()
                    faulthandler.dump_traceback(file=stream, all_threads=True)
                self.last_dump = now


def active_progress():
    return _active.get()
