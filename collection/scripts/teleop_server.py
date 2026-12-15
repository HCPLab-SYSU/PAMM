"""Serve authenticated teleoperation sessions with one simulation worker per session."""
from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import contextlib
import hashlib
import hmac
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import secrets
import shutil
import sys
import threading
import time
import traceback
import uuid

from aiohttp import web, WSMsgType

from pamm.collection_schedule import atomic_manifest
from pamm.interactive_scoring import ScoringQueue, available_memory_gib
from pamm.scene_preheat import SCHEMA as PREHEAT_SCHEMA, preheat_key, scan_preheated, code_digest, SimulationClock

HERE = Path(__file__).resolve().parent


def jsonable(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [jsonable(v) for v in sorted(value, key=str)]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def encode_views(views):
    from PIL import Image
    result = {}
    for name in ("base", "wrist", "top", "side"):
        if name not in views:
            continue
        stream = io.BytesIO()
        Image.fromarray(views[name]).save(stream, format="JPEG", quality=82)
        result[name] = "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")
    return result


def replace_latest(output, message):
    try:
        output.put_nowait(message)
        return
    except queue.Full:
        pass
    with contextlib.suppress(queue.Empty):
        output.get_nowait()
    with contextlib.suppress(queue.Full):
        output.put_nowait(message)


def export_receipt(manifest):
    """Return the operation metadata displayed in the collection UI."""
    visible={key:manifest[key] for key in ('job_id','directory','status','task_success','success',
        'frames','archive','archive_status','greedy_score_status','greedy_score_job_id',
        'preference_score_status') if key in manifest}
    source=manifest.get('human_source',{})
    visible['edit_provenance']={key:source[key] for key in ('branch_id','parent_branch','root_step',
        'exported_steps','mode','provenance','simulation_hz') if key in source}
    return visible


def owner_tag(owner):
    return int.from_bytes(hashlib.sha256(str(owner).encode()).digest()[:6], 'big')


def refresh_transport_lease(session, pulse):
    if pulse is None or session.owner is None:
        return
    with pulse.get_lock():
        tag, timestamp = pulse[:]
    if tag == owner_tag(session.owner):
        session.last_heartbeat = max(session.last_heartbeat, timestamp)


def drain_commands(commands, owner, limit=32):
    """Up to `limit` queued packets, without the _acquire/_release pair of a
    connection that has already gone. A page that connects while the worker is
    still loading and leaves before it is ready (back to the lobby, refresh)
    queues both; taking a parked background session over for it made the scene
    that person's with nobody at the controls, and it left the claim list."""
    batch = []
    for _ in range(limit):
        try:
            batch.append(commands.get_nowait())
        except queue.Empty:
            break
    gone = {p.get('owner') for p in batch if p['message'].get('type') == '_release'} - {owner}
    return [p for p in batch if not (p['message'].get('type') in ('_acquire', '_release') and p.get('owner') in gone)]


MAX_RESUMABLE_ERRORS = 2       # after this many raised errors a session is finished (partial export), not resumed


def record_failure(directory, kind, message, **fields):
    """Append a worker's exception, signal or exit status to the session failure log."""
    row = dict(time=time.time(), kind=kind, message=message, **fields)
    directory = Path(directory)
    if directory.is_dir():
        with contextlib.suppress(OSError):
            with (directory / 'failures.jsonl').open('a') as stream:
                stream.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
    return row


def failure_count(directory, kind='exception'):
    with contextlib.suppress(OSError, ValueError):
        with (Path(directory) / 'failures.jsonl').open() as stream:
            return sum(1 for line in stream if line.strip() and json.loads(line).get('kind') == kind)
    return 0


def resumable_after_error(directory):
    """Check for a recovery checkpoint and compare the failure count with the resume limit."""
    directory = Path(directory)
    return (directory / 'checkpoint.pkl').is_file() and failure_count(directory) <= MAX_RESUMABLE_ERRORS


def session_worker(config, identity, commands, events, frames, options, pulse=None, close_signal=None):
    """Own live physics here; preview uses a separate model and render thread."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ["PAMM_GRASP_ATTACHMENT"] = "position"
    os.environ["PAMM_GRASP_ASSIST"] = "0"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    if options.get("gpu") is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(options["gpu"])
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(options["gpu"])
    session = None
    env = None
    preview = None

    def emit(message):
        try:
            events.put(message, timeout=.25)
        except queue.Full:
            if session is not None:
                session.pause("event_backpressure")

    try:
        from pamm.interactive_env import PreferenceTidyEnv
        from pamm.interactive_session import InteractiveSession
        # Attachment policy cannot be overridden by browser/request config.
        config = {**config, "grasp_assist": False, "preference_scoring": "deferred", "human_contact_response": "annotate_v2",
                  "guidance": identity["mode"] == "guided", "defer_images": options.get("defer_images", True)}
        config['options'] = {**config.get('options', {}), 'preference_scoring': 'deferred', 'human_contact_response': 'annotate_v2'}
        env = PreferenceTidyEnv(config)
        env.reset(seed=config.get("seed"), options=config.get("options"))
        # G1-D: the screened scene is the PandaOmron one it was transplanted from (env.source_identity).
        screened_state_id = (getattr(env, 'source_identity', None) or {}).get('initial_state_id', env.initial_state_id)
        if (config.get('expected_room_identity') and config['expected_room_identity'] != env.room_identity
                or config.get('expected_initial_state_id') and config['expected_initial_state_id'] != screened_state_id):
            raise ValueError('Screened physical initial state could not be reproduced')
        # Build the initial route before advertising a ready scene. Queries
        # thereafter reuse the room grid instead of blocking first control.
        env.guidance()
        if identity.get('preheat'):
            from PIL import Image
            directory = Path(options['preheated_dir'])
            directory.mkdir(parents=True, exist_ok=True)
            key = preheat_key(identity['source_config'], options['revision'])
            thumbnail = env.render_views(size=options['view_size'])
            Image.fromarray(thumbnail['top']).save(directory/(key+'.jpg'))
            record = dict(schema=PREHEAT_SCHEMA, key=key, revision=options['revision'],
                config=identity['source_config'], request_id=identity['request_id'], status='verified',
                initial_state_id=env.initial_state_id, room_identity=env.room_identity,
                episode=env.episode, assets=env.ctx.get('assets_used'),
                validation=dict(admission_profile='interactive', physical_grasp_verified=None,
                    scene_admission=getattr(env.ctrl,'scene_admission',None)),
                thumbnail=key+'.jpg', verified_at=time.time())
            atomic_manifest(directory/(key+'.json'), jsonable(record))
            emit(dict(type='warm_ready', record=jsonable(record)))
            # Keep this exact environment resident; claim does not run reset.
            while True:
                packet = commands.get()
                message = packet['message']
                if message['type'] == '_shutdown':
                    env.close()
                    return
                if message['type'] != '_claim':
                    continue
                identity = message['identity']
                env.guidance_enabled = identity['mode'] == 'guided'
                config = {**config, 'guidance': env.guidance_enabled}
                if not env.guidance_enabled:
                    env._request = None
                break
        session = InteractiveSession(env, options["output"], session_id=identity["id"],
            nickname=identity["nickname"], mode=identity["mode"],
            nas_root=options.get("nas_root"), heartbeat_timeout=options["heartbeat_timeout"],
            recover=bool(identity.get("recover")), async_journal=True)
        atomic_manifest(session.directory / "session.json", {**identity, "config":config,
            "worker_pid":os.getpid(), "status":"ready", "created_at":time.time()})
        if identity.get('background'):
            # Scheduler start or resume: the built-in driver takes the lease.
            session.start_background(by=identity.get('background_by') or '后台调度')
        emit(dict(type="ready", status=jsonable(session.status())))
        control_hz = float(getattr(getattr(env, 'env', None), 'control_freq', 20.))   # 30 for the G1-D
        tick_clock = SimulationClock(time.monotonic(), hz=control_hz)
        from pamm.interactive_preview import LatestPreview, NativePreview
        preview = LatestPreview(NativePreview, lambda frame: replace_latest(frames,frame))
        preview_fps = 0.
        next_frame = time.monotonic()
        rate_start, rate_steps, actual_hz = time.monotonic(), 0, 0.
        step_seconds, active_seconds, active_steps = 0., 0., 0
        last_loop = time.monotonic()
        next_resource_check = 0.
        resource_ok = True
        last_status = 0.
        status = None
        running = True
        exit_mode = 'close'        # 'suspend': save and stop, keep the session resumable
        while running:
            # Accepted close is independent of lease expiry, motion FIFO and
            # browser disconnect. Finish the current atomic save/seek first.
            if close_signal is not None and close_signal.is_set():
                break
            refresh_transport_lease(session, pulse)
            # A long synchronous task must not replay stale motion afterwards.
            if time.monotonic()-last_loop > options['heartbeat_timeout'] and getattr(session, 'assist', None) is None:
                session.pause('worker_busy_completed')
            # Bounded work before each clock tick prevents command flooding from
            # creating extra physics or starving safety/heartbeat checks.
            for packet in drain_commands(commands, session.owner):
                if close_signal is not None and close_signal.is_set():
                    running = False
                    break
                refresh_transport_lease(session, pulse)
                owner, message = packet.get("owner"), packet["message"]
                if (message.get('type') in ('input', 'resume', 'step') and
                        time.monotonic()-packet.get('received_at', time.monotonic()) > options['heartbeat_timeout']):
                    # Keep running assists active when stale keyboard input arrives.
                    if owner == session.owner and not (message.get('type') == 'input' and session.assist is not None):
                        session.pause('stale_motion_discarded')
                    continue
                try:
                    kind = message.get("type")
                    if kind == '_preview_fps':
                        preview_fps = min(float(options['fps']),float(message['fps']))
                        continue
                    if kind == "_acquire":
                        granted = session.acquire(owner, message.get("operator"), takeover=message.get("takeover") is True)
                        emit(dict(type="lease", connection=owner, granted=granted,
                                  message="已取得控制权，保持暂停，请手动继续。" if granted else "控制席仍由另一连接持有；同一操作者可点击接管，其他操作者需等待释放。",
                                  status=jsonable(session.status())))
                    elif kind == "_release":
                        session.release(owner)
                    elif kind == "_shutdown":
                        running = False
                        break
                    elif kind == "_suspend":
                        running, exit_mode = False, 'suspend'
                        break
                    else:
                        if kind in ('seek', 'export', 'close', 'replan', 'checkpoint'):
                            emit(dict(type='status', status={**jsonable(session.status()),
                                'busy': True, 'busy_reason': kind}))
                        result = session.command(owner, message)
                        if kind in ('checkpoint', 'export', 'abandon', 'seek'):
                            session.journal.flush()
                        if result is not None and result.get("closed"):
                            emit(dict(type="_score_exports", exports=jsonable(result.get("exports",[]))))
                            emit(dict(type="closed",connection=owner))
                            running = False
                            break
                        if result is not None and result.get("reply"):
                            emit(dict(jsonable(result), type=result["reply"], connection=owner))
                        if result is not None and result.get("background"):
                            emit(dict(type="handed_off", connection=owner,
                                      message="已交给后台继续；这一条在您这里结束，可以领取下一个场景。"))
                        if result is not None and "job_id" in result:
                            emit(dict(type="_score_exports",exports=[jsonable(result)]))
                            visible = export_receipt(result)
                            emit(dict(type="exported", connection=owner, manifest=jsonable(visible)))
                    if kind != 'heartbeat':
                        emit(dict(type="status", status=jsonable(session.status())))
                except Exception as exc:
                    error = dict(type="error", connection=owner, message=str(exc), command=message.get("type"))
                    if isinstance(exc, PermissionError):
                        error.update(code='lease_lost', message='控制权已过期或转移，请重新连接 / 接管。', status=jsonable(session.status()))
                    emit(error)
            if not running:
                break
            now = time.monotonic()
            if not session.paused or session.pending_steps:
                active_seconds += now-last_loop
            last_loop = now
            if now >= next_resource_check:
                resource_ok = available_memory_gib() >= options["min_free_ram_gib"]
                next_resource_check = now + 1.
                if not resource_ok:
                    session.pause("memory_reserve")
            refresh_transport_lease(session, pulse)
            driven = session.background_step(resources_ok=resource_ok)
            if driven == 'success':
                # The background finished the episode: save it as "完成并保存".
                atomic_manifest(session.directory / 'lifecycle.json', dict(schema='mm-human-lifecycle/1',
                    state='closing', reason='background_success', requested_at=time.time(), step=session.step_number))
                emit(dict(type='status', status=jsonable(session.status())))
                break
            if driven:
                emit(dict(type='status', status=jsonable(session.status())))
            if now >= tick_clock.deadline and resource_ok:
                before_tick = time.monotonic()
                executed = int(session.tick())
                rate_steps += executed
                active_steps += executed
                step_seconds += (time.monotonic()-before_tick)*executed
                tick_clock.advance(now, time.monotonic(), session.speed)
            if now-rate_start >= 2.:
                actual_hz = rate_steps/(now-rate_start)
                rate_start, rate_steps = now, 0
            # Frames carry the latest full status (at most 0.5 s old). Rebuilding
            # guidance and the recommendation for every 10 fps frame took about a
            # third of the control step budget.
            if now-last_status >= .5 or (preview_fps > 0 and now >= next_frame and status is None):
                status = jsonable(session.status())
                status['timing'] = dict(actual_hz=actual_hz, realtime_factor=actual_hz/control_hz,
                    target_hz=control_hz*session.speed, overruns=tick_clock.overruns,
                    control_step_ms=1000.*step_seconds/max(1,active_steps),
                    active_hz=active_steps/max(.001,active_seconds),
                    preview_render_ms=1000.*preview.last_seconds, preview_fps=preview_fps,
                    preview_error=preview.error)
                status['recording_io'] = session.journal.io_status()
                if now-last_status >= .5:
                    emit(dict(type='status',status=status))
                    last_status = now
            if preview_fps > 0 and now >= next_frame and status is not None:
                import mujoco
                import numpy as np
                model,data=env.env.sim.model._model,env.env.sim.data._data
                spec=mujoco.mjtState.mjSTATE_INTEGRATION
                state=np.empty(mujoco.mj_stateSize(model,spec))
                mujoco.mj_getState(model,data,state,spec)
                preview.submit(dict(model=env._model_ref.manifest,state=state,status=status,
                    bounds=env._top_bounds(),size=options['view_size'],interaction=env.interaction_context(),
                    live=env.minimap_live() if hasattr(env,'minimap_live') else None))
                next_frame=now+1./preview_fps
            time.sleep(.003)
        preview.close()
        if exit_mode == 'suspend':
            # Keep everything resumable: no export, no lifecycle entry. The
            # recover path rebuilds the scene and restores this exact state.
            session.end_assist('suspended')
            session.pause('suspended')
            session.persist()
            # Read everything from the live scene before the journal and the
            # scene close: after that, guidance/status would raise.
            final = jsonable(session.status())
            homed, objects = session._homed()
            session.journal.close()
            with contextlib.suppress(Exception):
                env.close()
            atomic_manifest(session.directory / "session.json", {**identity, "config":config,
                "worker_pid":os.getpid(), "status":"suspended", "suspended_at":time.time(),
                "step":session.step_number, "homed":homed, "objects":objects,
                "operator":session.operator, "background":jsonable(session.background),
                "last_background":jsonable(session.last_background)})
            emit(dict(type='suspended', status=final))
            return
        emit(dict(type='closing'))
        # An abandon sent together with close (abandon-and-end, reject layout)
        # can still be queued behind the close signal: apply it first.
        while True:
            try:
                packet = commands.get_nowait()
            except queue.Empty:
                break
            if packet['message'].get('type') == 'abandon':
                with contextlib.suppress(Exception):
                    session.command(packet.get('owner'), packet['message'])
        exports = session.close()
        if exports:
            emit(dict(type="_score_exports",exports=jsonable(exports)))
        atomic_manifest(session.directory / "session.json", {**identity, "config":config,
            "worker_pid":os.getpid(), "status":"closed", "ended_at":time.time()})
        emit(dict(type="closed"))
    except BaseException as exc:
        if preview is not None:
            preview.close()
        partial = None
        failure = f"{type(exc).__name__}: {exc}"
        directory = Path(options["output"]) / identity["id"]
        trace = traceback.format_exc()
        step = getattr(session, 'step_number', None)
        print(f"worker of {identity['id']} raised at step {step}:\n{trace}", file=sys.stderr, flush=True)
        record_failure(directory, 'exception', failure, traceback=trace, step=step, mode=identity.get('mode'),
                       background=bool(identity.get('background')), code=options.get('code'))
        resumable = not identity.get('preheat') and resumable_after_error(directory)
        if identity.get('preheat') and options.get('preheated_dir'):
            key=preheat_key(identity['source_config'],options['revision'])
            atomic_manifest(Path(options['preheated_dir'])/(key+'.json'), dict(
                schema=PREHEAT_SCHEMA,key=key,revision=options['revision'],config=identity['source_config'],
                request_id=identity['request_id'],status='failed',error=f'{type(exc).__name__}: {exc}',failed_at=time.time()))
        if session is not None:
            with contextlib.suppress(Exception):
                session.pause("worker_error")
            if resumable:
                # Nothing is persisted from this possibly half-updated state; the queued journal writes land.
                with contextlib.suppress(Exception):
                    session.journal.flush()
            else:
                with contextlib.suppress(Exception):
                    partial = session.export()
            with contextlib.suppress(Exception):
                session.env.close()
        elif env is not None:
            with contextlib.suppress(Exception):
                env.close()
        emit(dict(type="failed", message=failure, resumable=resumable,
                  partial=jsonable(partial) if identity["mode"] == "guided" else None))


DRAIN_GRACE_S = 5.     # after a worker exits, wait at most this long for its last messages


class QueueDrain:
    """Drain the worker pipe in a daemon thread and forward items to a local queue. The event loop
    stays responsive when a worker exits mid-message. The latest parameter limits the number of
    queued frames.
    """
    def __init__(self, source, name, latest=None):
        self.source, self.stopped, self.settled_at = source, False, 0.
        self.local = collections.deque(maxlen=latest)
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stopped:
            try:
                item = self.source.get(timeout=.1)
            except queue.Empty:
                self.settled_at = time.monotonic()      # the pipe was empty at this moment
                continue
            except (EOFError, OSError, ValueError):
                self.settled_at = time.monotonic()
                return
            self.local.append(item)

    def get_nowait(self):
        try:
            return self.local.popleft()
        except IndexError:
            raise queue.Empty from None

    def settled_since(self, moment):
        """Nothing left to read: the thread found the pipe empty after `moment` and every item was taken."""
        return self.settled_at > moment and not self.local


def worker_drains(handle):
    if getattr(handle, 'event_drain', None) is None:
        handle.event_drain = QueueDrain(handle.events, f'events-{handle.id[:8]}')
        handle.frame_drain = QueueDrain(handle.frames, f'frames-{handle.id[:8]}', latest=3)
    return handle.event_drain, handle.frame_drain


class WorkerHandle:
    def __init__(self, context, config, identity, options):
        self.id, self.identity = identity["id"], identity
        self.close_signal = context.Event()
        self.closing = False
        self.pulse = context.Array('d', [0., 0.])
        self.commands = context.Queue(maxsize=64)
        self.events = context.Queue(maxsize=64)
        self.frames = context.Queue(maxsize=2)
        self.process = context.Process(target=session_worker,
            args=(config, identity, self.commands, self.events, self.frames, options, self.pulse, self.close_signal),
            name=f"human-{self.id[:8]}", daemon=False)
        self.clients = {}
        self.status = dict(session_id=self.id, nickname=identity["nickname"], mode=identity["mode"],
                           paused=True, initializing=True, step=0, control_connected=False)
        self.latest_frame = None
        self.failure = None
        self.task = None
        self.pending_controller = None
        self.score_jobs = {}
        self.warm_ready = False
        self.created_at = time.monotonic()
        # Background collection: driver state reported by the worker
        # ('running' | 'parked' | None) and suspension bookkeeping.
        self.background_state = None
        self.suspending = False
        self.suspended = False

    def send(self, owner, message):
        if message.get('type') == 'heartbeat':
            with self.pulse.get_lock():
                self.pulse[:] = [owner_tag(owner), time.monotonic()]
            return
        if message.get('type') == '_shutdown':
            # Warm workers still read the FIFO; live workers also see this
            # signal after any ongoing noninterruptible operation.
            self.close_signal.set()
        try:
            self.commands.put_nowait(dict(owner=owner, message=message, received_at=time.monotonic()))
        except queue.Full as exc:
            if message.get('type') in ('_release', '_shutdown'):
                return
            raise ValueError("输入繁忙，操作未提交；请等待状态更新后重试") from exc

    def brief(self):
        return dict(id=self.id, nickname=self.identity["nickname"], mode=self.identity["mode"],
                    request_id=self.identity["request_id"], status=self.status,
                    alive=self.process.is_alive(), failure=self.failure)


def _client_message(handle, connection, message):
    output = dict(message)
    if "status" in output:
        status = dict(output["status"])
        owner = status.pop("owner", None)
        status["score_jobs"] = list(handle.score_jobs.values()) if hasattr(handle,"score_jobs") else []
        output["status"] = status
        output["role"] = "control" if owner == connection else "watch"
        output["session_id"] = handle.id
    return output


def accept_status(handle, message):
    status = message.get('status')
    if not isinstance(status, dict):
        return True
    if status.get('status_revision', 0) < handle.status.get('status_revision', 0):
        return False
    if getattr(handle, 'closing', False):
        status = {**status, 'closing':True, 'busy':True, 'busy_reason':'close'}
    handle.status = status
    handle.status['initializing'] = False
    background = status.get('background') if 'background' in status else None
    handle.background_state = background.get('state') if isinstance(background, dict) else None
    return True


BACKGROUND_STATES = ('running', 'parked')


def is_background(handle):
    """Count preloaded and scheduled workers against the background budget."""
    if getattr(handle, 'background_state', None) in BACKGROUND_STATES:
        return True
    identity, status = getattr(handle, 'identity', None) or {}, getattr(handle, 'status', None) or {}
    return bool(identity.get('background') or identity.get('preload')) and bool(status.get('initializing'))


async def pump_worker(app, handle):
    terminal = False
    events, frames = worker_drains(handle)
    while not terminal:
        for _ in range(64):
            try:
                message = events.get_nowait()
            except queue.Empty:
                break
            if message.get('type') == 'warm_ready':
                handle.warm_ready = True
                handle.record = message['record']
                app['preheated'][message['record']['key']] = message['record']
                continue
            if message.get("type") == "_score_exports":
                for exported in message.get("exports",[]):
                    if exported.get('task_success') is True and exported.get('status') != 'abandoned':
                        handle.successful_exports = getattr(handle, 'successful_exports', 0) + 1
                    await app["scoring"].submit(handle.id, exported)
                continue
            if not accept_status(handle, message):
                continue
            if message['type'] == 'closing':
                handle.closing = True
                handle.status.update(closing=True, busy=True, busy_reason='close')
            if message['type'] == 'suspended':
                handle.suspended = True
                handle.suspending = True
            if message["type"] in ("failed", "closed"):
                # Keep draining multiprocessing feeders until actual process
                # exit, then reap it. A terminal UI event alone is not waitpid.
                handle.terminal_reported = True
                handle.failure = message.get("message")
                handle.resumable_failure = message["type"] == "failed" and bool(message.get("resumable"))
                handle.closing = True
                handle.status.update(closing=True, busy=True, busy_reason='close')
                # UI completion means the process actually exited, not merely
                # that export/env.close returned in the worker.
                message = dict(type='closing')
            target = message.get("connection")
            for connection, client in list(handle.clients.items()):
                if target and target != connection:
                    continue
                await enqueue_client(client, _client_message(handle, connection, message))
        latest = None
        for _ in range(3):
            try:
                latest = frames.get_nowait()
            except queue.Empty:
                break
        if latest is not None:
            current = accept_status(handle, latest)
            handle.latest_frame = latest
            for connection, client in list(handle.clients.items()):
                if not current and client.get('stream') != 'frames':
                    continue
                await enqueue_client(client, _client_message(handle, connection, latest))
        if not handle.process.is_alive() and handle.process.exitcode is not None:
            # Drain until the reader threads found the pipes empty after the exit (a feeder may lag the exit), or
            # give up on a pipe left with a partial message (its reader thread waits for good).
            exited_at = getattr(handle, 'exited_at', None) or time.monotonic()
            handle.exited_at = exited_at
            drained = events.settled_since(exited_at) and frames.settled_since(exited_at)
            if getattr(handle, "observed_exit", False) and (drained or time.monotonic() - exited_at > DRAIN_GRACE_S):
                terminal = True
                if handle.process.exitcode and not handle.failure:
                    handle.failure = f"Worker exited with code {handle.process.exitcode}; saved evidence retained"
                    for client in handle.clients.values():
                        await enqueue_client(client, dict(type="failed", message=handle.failure))
                note_background_start_death(app, handle)
            handle.observed_exit = True
        await asyncio.sleep(.025)
    handle.process.join(timeout=0)
    events.stopped = frames.stopped = True
    output = (app.get('options') or {}).get('output')
    directory = Path(output) / handle.id if output else None
    exitcode = handle.process.exitcode or 0
    if directory is None:
        pass
    elif exitcode < 0:
        record_failure(directory, 'signal', f'killed by signal {-exitcode}', step=handle.status.get('step'))
    elif exitcode and not getattr(handle, 'terminal_reported', False):
        record_failure(directory, 'exit', f'exited with code {exitcode}', step=handle.status.get('step'))
    if (not getattr(handle, 'suspended', False) and (handle.process.exitcode or 0) < 0
            and not getattr(handle, 'successful_exports', 0) and not getattr(handle, 'layout_rejection', None)
            and (Path(app['options']['output']) / handle.id / 'checkpoint.pkl').exists()):
        print(f"worker of {handle.id} killed by signal {-handle.process.exitcode}: kept reserved, listed as resumable",
              flush=True)
        handle.suspended, handle.failure = True, None
    error = None
    if (not getattr(handle, 'suspended', False) and getattr(handle, 'resumable_failure', False) and handle.failure
            and not getattr(handle, 'successful_exports', 0) and not getattr(handle, 'layout_rejection', None)
            and directory is not None and (directory / 'checkpoint.pkl').exists()):
        # The worker raised (see failures.jsonl) and kept its journal: resumable like a killed one.
        print(f"worker of {handle.id} failed ({handle.failure}): kept reserved, listed as resumable", flush=True)
        error, handle.suspended, handle.failure = handle.failure, True, None
    if getattr(handle, 'suspended', False) and not handle.failure:
        # Saved and resumable: keep the scene reserved, list it for "继续 / 接管".
        handle.status = {**handle.status, "paused":True, "control_connected":False,
                         "closed":False, "closing":False, "busy":False, "owner":None, "suspended":True}
        app['sessions'].pop(handle.id, None)
        row = suspended_row(Path(app['options']['output']) / handle.id)
        if row:
            app['suspended'][handle.id] = row
        for connection, client in list(handle.clients.items()):
            await enqueue_client(client, dict(type='suspended', slot_released=True,
                message=(f'会话出错（{error}），已退回最近的存盘点，可以在大厅里继续或接管。' if error else
                         '会话已存盘，可以在大厅里继续或接管。'), role='watch'))
        return
    handle.status = {**handle.status, "paused":True, "control_connected":False,
                     "closed":True, "closing":False, "busy":False, "owner":None}
    if app.get('pool') and handle.id in app['sessions']:
        # Share the admission lock with claims and preheating: atomic replace
        # requires exactly one inventory writer, including across threads.
        async with app['admission_lock']:
            if getattr(handle, 'layout_rejection', None):
                await asyncio.to_thread(app['pool'].reject_layout, handle.identity['request_id'],
                    session_id=handle.id, reason=handle.layout_rejection)
            else:
                await asyncio.to_thread(app['pool'].finish, handle.identity['request_id'],
                    session_id=handle.id, outcome='failed' if handle.failure else 'closed',
                    success=getattr(handle, 'successful_exports', 0) > 0, reason=handle.failure)
    for connection, client in list(handle.clients.items()):
        await enqueue_client(client, dict(type='failed' if handle.failure else 'closed',
            message=handle.failure, slot_released=True,
            status={k:v for k,v in handle.status.items() if k != 'owner'}, role='watch'))


async def enqueue_client(client, message):
    outgoing = client["outgoing"]
    stream = client.get('stream', 'all')
    if message['type'] == 'frame' and stream == 'state':
        now = time.monotonic()
        if now < client.get('next_frame_status', 0):
            return
        client['next_frame_status'] = now + .5
        # State-only clients still observe clock/lease changes while no command
        # is arriving. Never attach JPEGs to the control connection.
        message = {k:message[k] for k in ('status', 'role', 'session_id') if k in message}
        message['type'] = 'status'
    if stream == 'frames' and message['type'] not in ('frame', 'failed', 'closed'):
        return
    revision = message.get('status', {}).get('status_revision', 0) if isinstance(message.get('status'), dict) else 0
    client['status_revision'] = max(client.get('status_revision', 0), revision)
    if message["type"] == "frame":
        now = time.monotonic()
        if now < client.get('next_frame', 0):
            return
        client['next_frame'] = now + 1. / client.get('preview_fps', 10.)
        # Camera frames are lossy previews. Control acknowledgements are not.
        client["frame"] = message
        return
    if message['type'] in ('status', 'pong'):
        # Replaceable snapshots are not command receipts; slow links only need
        # the newest one. Preserve leases/errors/export results in FIFO.
        client[message['type']] = message
        return
    try:
        outgoing.put_nowait(message)
    except asyncio.QueueFull:
        await client["ws"].close(code=1013, message=b"Slow client; reconnect to paused session")


async def send_client(client):
    while not client["ws"].closed:
        try:
            message = client["outgoing"].get_nowait()
        except asyncio.QueueEmpty:
            message = client.pop("pong", None) or client.pop("status", None) or client.pop("frame", None)
        if message is None:
            await asyncio.sleep(.02)
            continue
        if message['type'] == 'frame' and message.get('status', {}).get('status_revision', 0) < client.get('status_revision', 0):
            continue
        try:
            await asyncio.wait_for(client["ws"].send_json(message), timeout=10.)
        except (TypeError, ValueError) as exc:
            print(f"send_client: dropped a {message.get('type')} message: {exc}", flush=True)
            continue
        except (asyncio.TimeoutError, ConnectionError, RuntimeError):
            await client["ws"].close()
            break


def load_requests(path):
    text = Path(path).read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        data = data.get("requests", [data])
    result = {}
    for index, row in enumerate(data):
        identity = str(row.get("id", row.get("request_id", index)))
        if identity in result:
            raise ValueError("Duplicate request identifier")
        result[identity] = dict(id=identity, label=row.get("label", identity), config=row.get("config", row))
    if not result:
        raise ValueError("At least one request is required")
    return result


async def maintain_preheat(app):
    # Resident pool + active sessions never exceed the configured GPU seats.
    while True:
        if app['admission_lock'].locked():
            await asyncio.sleep(.2)
            continue
        try:
            if app.get('room_catalogs'):
                from pamm.human_room_catalog import read_catalog
                async with app['admission_lock']:
                    for path, revision in app['room_catalogs']:
                        catalog = await asyncio.to_thread(read_catalog, path, revision or app['options']['revision'])
                        if catalog:
                            app['pool'].import_catalog(shard_catalog(catalog, app['options'].get('catalog_shard')))
                    app['catalog_error'] = None
            for request_id, handle in list(app['warm'].items()):
                if not handle.process.is_alive():
                    handle.process.join(timeout=0)
                    app['warm'].pop(request_id)
                    if handle.failure or handle.process.exitcode:
                        app['preheat_failed'].add(request_id)
                        # Killed by a signal (machine shutdown, OOM, a kill) without
                        # reporting a failure says nothing about the scene: skip it
                        # for this run, never retire it from the pool.
                        killed = (handle.process.exitcode or 0) < 0 and not getattr(handle, 'terminal_reported', False)
                        if app.get('pool') and not killed:
                            app['pool'].finish(request_id, outcome=handle.failure or 'validation_failed')
                        app['preheated'].update(scan_preheated(app['preheated_dir'],app['options']['revision']))
            active=seats_in_use(app)
            now=time.monotonic()
            app['pending_recoveries']={key:expiry for key,expiry in app['pending_recoveries'].items() if expiry>now}
            free=min(app['options']['max_sessions']-active-len(app['pending_recoveries']),app['options']['max_warm'])-len(app['warm'])
            if app.get('pool'):
                app['requests'] = app['pool'].pending()
            pending=[r for r in app['requests'] if r not in app['warm'] and r not in app['preheat_failed']]
            # Spread resident slots across room families; never evict a ready
            # entry that is currently offered in the lobby.
            pending.sort(key=lambda r:(preheat_key(app['requests'][r]['config'],app['options']['revision']) in app['preheated'],
                sum(h.identity['source_config'].get('seeds')==app['requests'][r]['config'].get('seeds') for h in app['warm'].values())))
            if free>0 and pending:
                admission_resources(app, for_person=False)
                rid=pending[0];source=app['requests'][rid]
                identity=dict(id=uuid.uuid4().hex,nickname='场景预热',mode='guided',request_id=rid,
                    preheat=True,source_config=source['config'])
                handle=WorkerHandle(app['context'],source['config'],identity,app['options'])
                handle.process.start();app['warm'][rid]=handle
                handle.task=asyncio.create_task(pump_worker(app,handle))
        except (OSError, ValueError, KeyError) as exc:
            app['catalog_error'] = str(exc)
        except web.HTTPException:
            pass
        await asyncio.sleep(1.)


def background_pick(app):
    """Select a pending scene for background collection."""
    import random
    pool = app['pool']
    entries = pool.data['entries']
    # A layout the background already tried stops at the same place again
    # (physics and plans are deterministic): leave it to people.
    pending = [rid for rid in pool.pending() if rid not in app['warm'] and rid not in app['preheat_failed']
               and not entries[rid].get('background_attempts')]
    if not pending:
        return None
    done = {}
    for row in entries.values():
        if row['state'] == 'consumed':
            done[row.get('family'), json.dumps(row['config'].get('seeds'), sort_keys=True)] = \
                done.get((row.get('family'), json.dumps(row['config'].get('seeds'), sort_keys=True)), 0) + 1
    prefer = (app.get('options') or {}).get('background_prefer') or ()
    def key(rid):
        row = entries[rid]
        layout = (row.get('family'), json.dumps(row['config'].get('seeds'), sort_keys=True))
        target = row['config'].get('target') or rid.rsplit('-', 1)[-1]
        return (target not in prefer, -done.get(layout, 0), random.random())
    return min(pending, key=key)


def start_background_session(app, rid):
    source = app['requests'][rid] if rid in app['requests'] else dict(id=rid, config=app['pool'].data['entries'][rid]['config'])
    identity = dict(id=uuid.uuid4().hex, nickname='后台托管', mode='guided', request_id=rid,
                    background=True, background_by='后台调度')
    app['pool'].reserve(rid, identity['id'])
    entry = app['pool'].data['entries'][rid]
    entry['background_attempts'] = entry.get('background_attempts', 0) + 1
    app['pool'].save()
    handle = WorkerHandle(app['context'], source['config'], identity, app['options'])
    handle.process.start()
    app['sessions'][handle.id] = handle
    handle.task = asyncio.create_task(pump_worker(app, handle))
    app['requests'] = app['pool'].pending()
    print(f"background: start {rid} as {handle.id}", flush=True)
    return handle


BACKGROUND_START_DEATH_S = 180.       # a background worker gone this soon after its start never ran its scene
BACKGROUND_DEATH_WINDOW_S = 600.      # starts pause while two such deaths fall within this window


def note_background_start_death(app, handle):
    """Requeue the scene and record an early worker failure for the background scheduler's cooldown."""
    if not (getattr(handle, 'identity', None) or {}).get('background') or not getattr(handle, 'failure', None):
        return
    if time.monotonic() - getattr(handle, 'created_at', 0.) > BACKGROUND_START_DEATH_S:
        return
    app.setdefault('background_start_deaths', []).append(time.monotonic())
    pool = app.get('pool')
    entry = pool.data['entries'].get(handle.identity.get('request_id')) if pool else None
    if entry and entry.get('background_attempts'):
        entry['background_attempts'] -= 1
        if not entry['background_attempts']:
            entry.pop('background_attempts')
        pool.save()
    print(f"background: {handle.id} died {time.monotonic() - handle.created_at:.0f} s after its start "
          f"({handle.failure}); scene {handle.identity.get('request_id')} left untried", flush=True)


def user_rss_gib():
    """Sum resident memory for processes owned by the current account."""
    if not Path("/proc").is_dir():
        import psutil
        total = 0
        for process in psutil.process_iter(["uids", "memory_info"], ad_value=None):
            owner = process.info.get("uids")
            memory = process.info.get("memory_info")
            if owner and owner.real == os.getuid() and memory:
                total += memory.rss
        return total / 1024**3
    uid, total = os.getuid(), 0
    for name in os.listdir('/proc'):
        if not name.isdigit():
            continue
        try:
            owner = None
            with open(f'/proc/{name}/status') as stream:
                for line in stream:
                    if line.startswith('Uid:'):
                        owner = int(line.split()[1])
                    elif line.startswith('VmRSS:'):
                        if owner == uid:
                            total += int(line.split()[1])
                        break
        except (OSError, ValueError, IndexError):
            continue
    return total / 1048576.


# The account may go above its budget by this much before background sessions are saved to give memory back
# (starting needs room under the budget; the gap keeps the two from alternating).
USER_BUDGET_SLACK_GIB = 5.


def user_budget_room(app):
    """GiB this account can still add under --user-rss-budget-gib, counting the scenes of this server that are still
    being built at their admission size (None: no budget)."""
    options = app['options']
    budget = options.get('user_rss_budget_gib', 0.)
    if not budget:
        return None
    growing = sum(options.get('scene_memory_gib', 0.) for h in list(app['sessions'].values()) + list(app['warm'].values())
                  if h.process.is_alive() and h.status.get('initializing', False) and not getattr(h, 'warm_ready', False))
    return budget - user_rss_gib() - growing


def user_budget_message(used_gib, budget_gib, need_gib, saved):
    '''The refusal when the account's memory budget is used up: current use, the limit, the size of a scene and when to retry.'''
    state = f'现在占用 {used_gib:.1f} GiB（含正在加载的场景），上限 {budget_gib:.0f} GiB，开一个场景要 {need_gib:.0f} GiB'
    if saved:
        return f'本账号在这台服务器上的内存已接近管理员设定的上限（{state}）：正在把一个后台场景存盘腾出内存，请约 30 秒后重试。'
    return f'本账号在这台服务器上的内存已接近管理员设定的上限（{state}），暂时不能再开场景；建议约 5 分钟后重试。'


def make_room_for_person(app):
    """Save one background session of this server to disk (resumable) so that a person's scene fits the account's
    budget; True if one was asked to save. A session already saving counts (its memory is on its way back)."""
    live = [h for h in app['sessions'].values() if h.process.is_alive() and not getattr(h, 'closing', False)]
    if any(getattr(h, 'suspending', False) and getattr(h, 'background_state', None) in BACKGROUND_STATES for h in live):
        return True
    live = [h for h in live if not getattr(h, 'suspending', False)]
    running = [h for h in live if h.background_state == 'running'
               or (h.identity.get('background') and h.status.get('initializing'))]
    parked = [h for h in live if h.background_state == 'parked']
    kept = preload_targets(app)
    victim = budget_victim(running, parked, [h for h in parked if h.id not in kept])
    if victim is None:
        return False
    suspend_handle(victim, 'user_memory_budget_for_person')
    return True


def budget_victim(running, parked, spare):
    """The background session to save first when memory must be given back: the oldest spare parked one, then the
    oldest parked one, then the newest running one."""
    if parked:
        return min(spare or parked, key=lambda h: (h.status.get('background') or {}).get('parked_at', 0.))
    return max(running, key=lambda h: h.created_at) if running else None


async def background_round(app):
    """One scheduling decision: yield memory to people, keep the parked set
    small, resume interrupted background runs, then start new ones."""
    options = app['options']
    now = time.monotonic()
    live = [h for h in app['sessions'].values() if h.process.is_alive() and not getattr(h, 'closing', False)
            and not getattr(h, 'suspending', False)]
    running = [h for h in live if h.background_state == 'running'
               or (h.identity.get('background') and h.status.get('initializing'))]
    parked = [h for h in live if h.background_state == 'parked']
    # The next claims, kept in memory by preload_round, are not the parked set.
    kept = preload_targets(app)
    spare = [h for h in parked if h.id not in kept]
    available = available_memory_gib()
    human_need = options['min_free_ram_gib'] + options.get('scene_memory_gib', 0.)
    if available < human_need and (parked or running):
        if now - app.get('background_yield_at', 0.) > 30.:
            suspend_handle(budget_victim(running, parked, spare), 'memory_for_people')
            app['background_yield_at'] = now
        return
    # the account's own budget (memoryguard), shared with every other process of the account.
    room = user_budget_room(app)
    if room is not None and room < -USER_BUDGET_SLACK_GIB and (parked or running):
        if now - app.get('background_yield_at', 0.) > 30.:
            suspend_handle(budget_victim(running, parked, spare), 'user_memory_budget')
            app['background_yield_at'] = now
        return
    if len(spare) > options['max_parked']:
        oldest = min(spare, key=lambda h: (h.status.get('background') or {}).get('parked_at', 0.))
        suspend_handle(oldest, 'parked_limit')
        return
    if len(running) >= options['max_background'] or available < human_need + options['background_reserve_gib']:
        return
    # A background start keeps one scene's room free for a person or an agent taking a scene over.
    if room is not None and room < 2 * options.get('scene_memory_gib', 0.):
        return
    deaths = [t for t in app.get('background_start_deaths', []) if now - t < BACKGROUND_DEATH_WINDOW_S]
    app['background_start_deaths'] = deaths
    if len(deaths) >= 2:
        if now - app.get('background_pause_note', 0.) > 60.:
            print(f"background: {len(deaths)} workers died right after their start in the last "
                  f"{BACKGROUND_DEATH_WINDOW_S / 60:.0f} min; no new starts for now", flush=True)
            app['background_pause_note'] = now
        return
    for sid, row in list(app['suspended'].items()):
        if (row.get('background') or {}).get('state') == 'running':
            try:
                saved = recoverable(app, sid)
            except web.HTTPException as exc:
                print(f"background: cannot resume {sid}: {exc.text}", flush=True)
                app['suspended'].pop(sid, None)
                continue
            spawn_recovery(app, saved, background=True)
            print(f"background: resume {sid}", flush=True)
            return
    if app.get('pool'):
        rid = background_pick(app)
        if rid:
            start_background_session(app, rid)


def preload_targets(app):
    """Ids of the sessions "领取下一个场景" hands out next (guided), which
    preload_round keeps loaded in memory."""
    count = app['options'].get('preload_claims', 0)
    if count <= 0:
        return set()
    return {row['id'] for row in claim_candidates(app, 'guided')[:count] if row['kind'] != 'scene'}


def preload_round(app):
    """Load the next saved session a person would be given, so a claim is a
    takeover of a session already in memory instead of a cold load. It loads
    parked (the background driver does not restart) and counts as background,
    not a human seat. One load at a time, with the background's memory reserve."""
    options = app['options']
    count = options.get('preload_claims', 0)
    if count <= 0:
        return None
    if any(h.identity.get('preload') and h.status.get('initializing') and h.process.is_alive()
           for h in app['sessions'].values()):
        return None
    need = options['min_free_ram_gib'] + options.get('scene_memory_gib', 0.) + options.get('background_reserve_gib', 0.)
    for row in claim_candidates(app, 'guided')[:count]:
        if row['kind'] != 'resume':
            continue
        if available_memory_gib() < need:
            return None
        room = user_budget_room(app)
        if room is not None and room < 2 * options.get('scene_memory_gib', 0.):
            return None
        try:
            saved = recoverable(app, row['id'])
        except web.HTTPException as exc:
            print(f"preload: cannot load {row['id']}: {exc.text}", flush=True)
            app['suspended'].pop(row['id'], None)
            continue
        handle = spawn_recovery(app, saved, background=False, preload=True)
        handle.preload_row = row
        print(f"preload: {row['id']} homed {row['homed']}/{row['objects']}", flush=True)
        return handle
    return None


async def maintain_background(app):
    while True:
        await asyncio.sleep(5.)
        try:
            async with app['admission_lock']:
                if app['options'].get('max_background', 0) > 0:
                    await background_round(app)
                preload_round(app)
        except (OSError, ValueError, KeyError) as exc:
            print(f"background scheduler: {type(exc).__name__}: {exc}", flush=True)


def shard_catalog(catalog, shard):
    """Keep the rooms of one server ("K/N"): two servers can serve one growing
    catalog without ever offering the same scene twice. Rooms, not requests,
    are split so the four targets of a layout stay together."""
    if not shard:
        return catalog
    index, count = (int(v) for v in shard.split('/'))
    if not 0 <= index < count:
        raise ValueError('Catalog shard must be K/N with 0 <= K < N')
    keep = [r for r in catalog['requests'] if int(r['room_identity'][:8], 16) % count == index]
    return dict(catalog, requests=keep)


def idle_close_due(handle, now, options):
    """True when a live session has had no controller long enough to give its
    seat back. Empty sessions (step 0) go after idle_release_min; sessions with
    recorded steps only after idle_close_min (0 disables). Closing exports the
    current branch, so nothing recorded is lost; an unsuccessful scene returns
    to the lobby."""
    status = handle.status
    if (getattr(handle, 'closing', False) or getattr(handle, 'suspending', False) or status.get('initializing')
            or not handle.process.is_alive() or is_background(handle)):
        return False
    if status.get('control_connected') or getattr(handle, 'last_attended', None) is None:
        handle.last_attended = now
        return False
    limit = options.get('idle_release_min', 0) if not status.get('step') else options.get('idle_close_min', 0)
    return bool(limit) and now - handle.last_attended > 60. * limit


def idle_suspend_due(handle, now, options):
    """A session with recorded steps and no controller for idle_suspend_min is
    saved to disk (not finalized): its seat and memory are freed and it stays in
    its operator's "继续" list."""
    limit = options.get('idle_suspend_min', 0)
    status = handle.status
    if not limit or not status.get('step') or status.get('control_connected'):
        return False
    if (getattr(handle, 'closing', False) or getattr(handle, 'suspending', False) or status.get('initializing')
            or not handle.process.is_alive() or is_background(handle)):
        return False
    return getattr(handle, 'last_attended', None) is not None and now - handle.last_attended > 60. * limit


def suspend_handle(handle, reason):
    handle.suspending = True
    print(f"suspend: session {handle.id} ({reason}) step {handle.status.get('step')}", flush=True)
    with contextlib.suppress(ValueError):
        handle.send(None, dict(type='_suspend', reason=reason))


async def reclaim_idle_seats(app):
    while True:
        await asyncio.sleep(5.)
        now = time.monotonic()
        for handle in list(app['sessions'].values()):
            if idle_suspend_due(handle, now, app['options']):
                suspend_handle(handle, 'idle')
                continue
            if not idle_close_due(handle, now, app['options']):
                continue
            path = Path(app['options']['output']) / handle.id / 'lifecycle.json'
            with contextlib.suppress(OSError):
                await asyncio.to_thread(atomic_manifest, path, dict(schema='mm-human-lifecycle/1',
                    state='closing', reason='idle_reclaim', requested_at=time.time(),
                    idle_minutes=round((now - handle.last_attended) / 60., 1), step=handle.status.get('step')))
            print(f"idle reclaim: session {handle.id} step {handle.status.get('step')} "
                  f"idle {(now - handle.last_attended) / 60.:.1f} min", flush=True)
            handle.closing = True
            handle.status.update(closing=True, busy=True, busy_reason='close')
            handle.close_signal.set()
            for client in list(handle.clients.values()):
                await enqueue_client(client, dict(type='closing', accepted=True, slot_released=False))


def seats_in_use(app):
    """Seats held by live sessions. A closing session saves in the background
    and no longer holds its operator's seat; RAM admission still accounts for
    its memory until the worker exits."""
    return sum(h.process.is_alive() and not getattr(h, 'closing', False) and not getattr(h, 'suspending', False)
               and not is_background(h) for h in app['sessions'].values())


def valid_token(app, candidate):
    return isinstance(candidate, str) and hmac.compare_digest(app["token"], candidate)


@web.middleware
async def security(request, handler):
    if request.path.startswith("/api/"):
        authorization = request.headers.get("Authorization", "")
        if not authorization.startswith("Bearer ") or not valid_token(request.app, authorization[7:]):
            raise web.HTTPUnauthorized(text="Valid access token required")
    # Do not permit a different origin to drive authenticated browser controls.
    origin = request.headers.get("Origin")
    if origin and origin.rstrip("/") != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden(text="Cross-origin control is disabled")
    response = await handler(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


async def index(request):
    return web.FileResponse(request.app['ui'])


async def requests_index(request):
    options = request.app['options']
    memory_wait = available_memory_gib() < options['min_free_ram_gib'] + options.get('scene_memory_gib',0.)
    occupied = seats_in_use(request.app) >= options['max_sessions']
    return web.json_response([dict(id=row["id"], label=row["label"],
        room=row.get('room_identity'), split=row.get('split'),
        can_claim=not occupied,
        target_preference=row["config"].get("target_preference", row["config"].get("target")),
        readiness=('rejected' if row['id'] in request.app['preheat_failed'] else 'ready' if row['id'] in request.app['warm'] and request.app['warm'][row['id']].warm_ready
                   else 'warming' if row['id'] in request.app['warm'] else 'resource_wait' if memory_wait else 'cold'),
        validation=request.app['preheated'].get(preheat_key(row['config'],request.app['options']['revision']),{}).get('status','pending'))
        for row in request.app["requests"].values()
        if row['id'] not in request.app['preheat_failed']])


BACKGROUND_FIELDS = ('state', 'code', 'reason', 'homed', 'objects', 'by', 'since_step', 'parked_step', 'parked_at')


def background_brief(info):
    return {k: info[k] for k in BACKGROUND_FIELDS if k in info} if isinstance(info, dict) else None


async def list_sessions(request):
    # Lobby listings never transmit another session's guidance or scores.
    rows = [dict(id=h.id, nickname=h.identity['nickname'],
        mode=h.identity['mode'], request_id=h.identity['request_id'],
        status={key:h.status[key] for key in ('step','paused','initializing','closing','closed','control_connected',
                                              'operator','homed','objects') if key in h.status},
        background=background_brief(h.status.get('background')) or (
            dict(state='starting', by='后台调度') if h.identity.get('background') and h.status.get('initializing') else
            dict(state='starting', by='预先加载') if h.identity.get('preload') and h.status.get('initializing') else None),
        last_background=background_brief(h.status.get('last_background')),
        suspending=bool(getattr(h, 'suspending', False)), suspended=False,
        alive=h.process.is_alive(),failure=h.failure,slot_released=not h.process.is_alive() or bool(getattr(h,'closing',False)))
        for h in request.app['sessions'].values()]
    for row in request.app['suspended'].values():
        rows.append(dict(id=row['id'], nickname=row['nickname'], mode=row['mode'], request_id=row['request_id'],
            status=dict(step=row['step'], paused=True, closed=False, control_connected=False,
                        operator=row['operator'], homed=row.get('homed'), objects=row.get('objects')),
            background=background_brief(row.get('background')), last_background=background_brief(row.get('last_background')),
            suspending=False, suspended=True, suspended_at=row.get('suspended_at'),
            alive=False, failure=None, slot_released=True))
    return web.json_response(rows)


def abandoned_on_disk(directory):
    """True when an operator gave this session up (disposition.json). It stays listed and can be resumed by its id, but
    is not handed out again by \"claim next\" or re-run by the background."""
    with contextlib.suppress(OSError, ValueError):
        return json.loads((Path(directory) / 'disposition.json').read_text()).get('abandoned') is True
    return False


def suspended_row(directory):
    """Lobby summary of a saved, resumable session (None if not resumable)."""
    directory = Path(directory)
    try:
        saved = json.loads((directory / 'session.json').read_text())
    except (OSError, ValueError):
        return None
    if (saved.get('status') == 'closed' or (directory / 'lifecycle.json').exists()
            or not (directory / 'checkpoint.pkl').is_file()):
        return None
    step = saved.get('step')
    if step is None:
        with contextlib.suppress(OSError, ValueError, IndexError):
            with (directory / 'events.jsonl').open('rb') as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - 8192))
                step = json.loads(stream.read().decode('utf-8', 'ignore').strip().splitlines()[-1]).get('step')
    return dict(id=saved['id'], nickname=saved.get('nickname'), mode=saved.get('mode', 'guided'),
                request_id=saved.get('request_id'), step=step or 0, homed=saved.get('homed'),
                objects=saved.get('objects'), operator=saved.get('operator') or saved.get('nickname'),
                background=_background_state(saved), last_background=saved.get('last_background'),
                abandoned=abandoned_on_disk(directory),
                suspended_at=saved.get('suspended_at') or (directory / 'session.json').stat().st_mtime)


def _background_state(saved):
    """Read the saved background state, falling back to the last parked state after a worker
    interruption.
    """
    background = saved.get('background')
    if isinstance(background, dict):
        return background
    last = saved.get('last_background')
    return last if isinstance(last, dict) and last.get('state') == 'parked' else None


def scan_suspended(app):
    """Find resumable sessions on disk and restore pending scene reservations, newest session first."""
    rows = {}
    output = Path(app['options']['output'])
    pool = app.get('pool')
    if pool:
        orphans = {}
        for path in output.glob('*/session.json'):
            try:
                saved = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            entry = pool.data['entries'].get(saved.get('request_id'))
            if (saved.get('status') in ('ready', 'suspended') and entry and entry.get('state') == 'pending'
                    and (path.parent / 'checkpoint.pkl').exists() and not list(path.parent.glob('exports/*/manifest.json'))):
                orphans.setdefault(saved['request_id'], []).append((path.stat().st_mtime, saved['id']))
        for rid, found in orphans.items():
            session_id = max(found)[1]
            pool.reserve(rid, session_id)
            print(f"scan_suspended: {session_id} owns {rid} again (its reservation had been released by a crash)",
                  flush=True)
    for path in sorted(output.glob('*/session.json')):
        try:
            saved = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        status = saved.get('status')
        if status == 'ready':
            entry = pool.data['entries'].get(saved.get('request_id')) if pool else None
            if not entry or entry.get('state') != 'reserved' or entry.get('session_id') != saved.get('id'):
                continue
            pid = int(saved.get('worker_pid') or 0)
            if pid > 0:
                try:
                    os.kill(pid, 0)
                    continue
                except ProcessLookupError:
                    pass
                except PermissionError:
                    continue
        elif status != 'suspended':
            continue
        row = suspended_row(path.parent)
        if row:
            rows[row['id']] = row
    return rows


def admission_resources(app, resident=False, for_person=True):
    available = available_memory_gib()
    required = app["options"]["min_free_ram_gib"]
    if not resident:
        required += app['options'].get('scene_memory_gib', 0.)
        # Constructors have not yet allocated their full model/render memory.
        # Reserve their remaining budget before starting another constructor.
        handles = list(app['sessions'].values()) + list(app['warm'].values())
        required += sum(app['options'].get('scene_memory_gib', 0.) for h in handles
            if h.process.is_alive() and h.status.get('initializing',False) and not h.warm_ready)
    if available < required:
        raise web.HTTPServiceUnavailable(text=f"服务器内存不足：可用 {available:.1f} GiB，安全启动需 {required:.1f} GiB；场景未启动，请稍后刷新。")
    room = None if resident else user_budget_room(app)
    if room is not None and room < app['options'].get('scene_memory_gib', 0.):
        # A scene started now would be the account's newest process, the one memoryguard stops first: people and
        # agents get memory from the background instead (one saved session per request; the retry comes after it).
        saved = for_person and make_room_for_person(app)
        budget = app['options']['user_rss_budget_gib']
        raise web.HTTPServiceUnavailable(text=user_budget_message(budget - room, budget, app['options'].get('scene_memory_gib', 0.), saved))
    output=Path(app['options']['output'])
    free=shutil.disk_usage(output).free / 1024**3
    if free < app['options']['min_free_gib']:
        raise web.HTTPInsufficientStorage(text="Local disk reserve reached; new sessions paused")


async def create_session(request):
    async with request.app['admission_lock']:
        return await _create_session(request)


def operator_fields(body):
    nickname = str(body.get("nickname", "")).strip()
    if not nickname or len(nickname) > 80:
        raise web.HTTPBadRequest(text="Operator name is required (1–80 characters)")
    mode = body.get("mode", "guided")
    if mode not in ("guided", "unguided"):
        raise web.HTTPBadRequest(text="Unknown collection mode")
    return nickname, mode


async def _create_session(request):
    app = request.app
    body = await request.json()
    nickname, mode = operator_fields(body)
    source = app["requests"].get(str(body.get("request_id")))
    if source is None:
        raise web.HTTPBadRequest(text="Unknown request identifier")
    if seats_in_use(app) >= app["options"]["max_sessions"]:
        raise web.HTTPConflict(text="All human simulation slots are occupied")
    return web.json_response(await claim_request(app, source, nickname, mode), status=202)


async def claim_request(app, source, nickname, mode):
    """Reserve a pending scene for a person and start (or hand over) its worker."""
    candidate = app['warm'].get(source['id'])
    if app.get('pool') and app['pool'].data['entries'][source['id']]['state'] != 'pending':
        raise web.HTTPConflict(text='此场景已被领取，请刷新场景列表')
    if candidate is not None:
        admission_resources(app, resident=ready_handle(app, source['id']))
    if candidate is None:
        # A validated catalog request can be claimed on demand. Release only
        # unused residents, and finish releasing before assigning inventory.
        while seats_in_use(app) + len(app['warm']) >= app['options']['max_sessions']:
            if not app['warm']:
                raise web.HTTPConflict(text='所有人工仿真席位已占用，请等待会话结束')
            rid, unused = next(iter(app['warm'].items()))
            if not getattr(unused, 'retiring', False):
                unused.send(None, dict(type='_shutdown'))
                unused.retiring = True
            deadline = time.monotonic() + 20.
            while unused.process.is_alive() and time.monotonic() < deadline:
                await asyncio.sleep(.05)
            if unused.process.is_alive():
                raise web.HTTPServiceUnavailable(text='正在释放预热席位，请稍后重试；场景尚未领取')
            app['warm'].pop(rid, None)
        admission_resources(app)
    config = source['config']  # Never substitute a different preference from a cache.
    identity = dict(id=uuid.uuid4().hex,nickname=nickname,mode=mode,request_id=source['id'])
    if app.get('pool'):
        app['pool'].reserve(source['id'], identity['id'])
    handle=app['warm'].pop(source['id'],None)
    if handle is not None and not handle.process.is_alive():
        handle=None
    if handle is not None:
        ready=handle.warm_ready
        handle.id,handle.identity=identity['id'],identity
        handle.status.update(session_id=handle.id,nickname=nickname,mode=mode,initializing=True)
        handle.send(None,dict(type='_claim',identity=identity))
    else:
        ready=False
        handle=WorkerHandle(app['context'],config,identity,app['options'])
        handle.process.start()
        handle.task=asyncio.create_task(pump_worker(app,handle))
    app['sessions'][handle.id]=handle
    if app.get('pool'):
        app['requests'] = app['pool'].pending()
    return dict(id=handle.id,status='claiming' if ready else 'initializing',mode=mode,preheat_hit=ready)


# A scene handed out by "claim next" is not handed to a second person while
# the first one's page connects (or loads it from disk).
CLAIM_HOLD_SECONDS = 90.


# An agent that handed a scene back waits on it (mmagent watches with stream=state; a browser watches with frames). If the
# background parks again meanwhile the scene is still that agent's: not offered to others while it keeps watching, for so long.
WATCHER_HOLD_SECONDS = 1800.


def watched_after_handback(handle):
    bg = handle.status.get('background') or {}
    return (time.time() - float(bg.get('parked_at') or 0.) < WATCHER_HOLD_SECONDS
            and any(client.get('stream') == 'state' for client in handle.clients.values()))


def claim_candidates(app, mode, holder=None):
    """What a person can be given next, closest to completion first: scenes
    the background parked for a person (running in memory or saved to disk)
    and fresh pending scenes (nothing done yet). Equal progress goes to what
    opens fastest, then to parked scenes (only people finish those), then to
    the one waiting longest. Background runs that succeeded are saved and
    closed, so they are never offered; nor are sessions an operator abandoned.
    ``holder`` is who is asking: the client's claimant id, or the nickname of a browser."""
    now = time.monotonic()
    holds, holders = app['claim_holds'], app.setdefault('claim_holders', {})
    for key, until in list(holds.items()):
        if until < now:
            handle = app['sessions'].get(key)
            if handle is not None and handle.process.is_alive() and handle.status.get('initializing'):
                holds[key] = now + CLAIM_HOLD_SECONDS
                continue
            holds.pop(key)
            holders.pop(key, None)
    # A held scene is still offered to the person holding it: back in the
    # lobby while it loads, "claim next" gives them the same one, not another load.
    mine = {key for key in holds if holder and holders.get(key) == holder}
    rows = []
    if mode == 'guided':                     # background sessions are guided
        for h in app['sessions'].values():
            bg = h.status.get('background') or {}
            free = h.id not in holds or h.id in mine
            if (getattr(h, 'background_state', None) == 'parked' and h.process.is_alive() and free
                    and not getattr(h, 'closing', False) and not getattr(h, 'suspending', False)
                    and not h.status.get('control_connected') and not h.status.get('abandoned')
                    and not watched_after_handback(h)):
                rows.append(dict(kind='takeover', id=h.id, request_id=h.identity.get('request_id'),
                                 homed=bg.get('homed') or 0, objects=bg.get('objects') or 4, load=0,
                                 waiting=bg.get('parked_at') or 0.))
            elif (h.status.get('initializing') and h.process.is_alive() and getattr(h, 'preload_row', None)
                    and (h.identity.get('preload') and h.id not in holds or h.id in mine)):
                # Still loading for the next claim (or for this person): sooner than a cold load.
                rows.append(dict(h.preload_row, kind='loading', id=h.id, load=1))
        for sid, row in app['suspended'].items():
            bg = row.get('background') or {}
            if (bg.get('state') == 'parked' and sid not in holds and row.get('mode', 'guided') == 'guided'
                    and not row.get('abandoned')):
                rows.append(dict(kind='resume', id=sid, request_id=row.get('request_id'),
                                 homed=row.get('homed') or bg.get('homed') or 0,
                                 objects=row.get('objects') or bg.get('objects') or 4, load=2,
                                 waiting=bg.get('parked_at') or row.get('suspended_at') or 0.))
    for rid in app['requests']:
        if rid in app['preheat_failed']:
            continue
        load = 0 if ready_handle(app, rid) else 1 if rid in app['warm'] else 2
        rows.append(dict(kind='scene', id=rid, request_id=rid, homed=0, objects=1, load=load, waiting=now))
    rows.sort(key=lambda r: (r['id'] not in mine, -r['homed'] / max(r['objects'], 1), r['load'],
                             r['kind'] == 'scene', r['waiting']))
    return rows


async def claim_next(request):
    async with request.app['admission_lock']:
        return await _claim_next(request)


async def _claim_next(request):
    """「领取下一个场景」: give the person the unfinished scene closest to completion."""
    app = request.app
    body = await request.json()
    nickname, mode = operator_fields(body)
    # A client that may run in several copies under one name (mmagent) sends its own id; a browser is its nickname.
    holder = str(body.get('claimant') or '')[:64] or nickname
    if seats_in_use(app) >= app["options"]["max_sessions"]:
        raise web.HTTPConflict(text='所有人工仿真席位已占用，请等待会话结束')
    errors = []
    for row in claim_candidates(app, mode, holder):
        handle = app['sessions'].get(row['id']) if row['kind'] in ('takeover', 'loading') else None
        preloaded = bool(handle and handle.identity.get('preload'))
        if preloaded:
            handle.identity['preload'] = False
        try:
            if row['kind'] == 'takeover':
                result = dict(id=row['id'], status='takeover')
            elif row['kind'] == 'loading':
                result = dict(id=row['id'], status='recovering')
                row = dict(row, kind='resume')
            elif row['kind'] == 'resume':
                start_recovery(app, row['id']).preload_row = row
                result = dict(id=row['id'], status='recovering')
            else:
                result = await claim_request(app, app['requests'][row['id']], nickname, mode)
        except web.HTTPException as exc:
            errors.append(exc.text)
            continue
        if row['kind'] != 'scene':
            app['claim_holds'][row['id']] = time.monotonic() + CLAIM_HOLD_SECONDS
            app.setdefault('claim_holders', {})[row['id']] = holder
        print(f"claim next: {nickname} -> {row['kind']}{' (preloaded)' if preloaded else ''} {row['id']} "
              f"homed {row['homed']}/{row['objects']}", flush=True)
        return web.json_response(dict(result, kind=row['kind'], request_id=row['request_id'],
                                      homed=row['homed'], objects=row['objects']), status=202)
    raise web.HTTPConflict(text=errors[-1] if errors else '暂时没有可领取的场景')


async def recover_session(request):
    async with request.app['admission_lock']:
        return await _recover_session(request)


def recoverable(app, identity):
    """The saved identity of a resumable session, or an HTTP error."""
    if len(identity) != 32 or any(c not in '0123456789abcdef' for c in identity):
        raise web.HTTPNotFound()
    existing = app['sessions'].get(identity)
    if existing and existing.process.is_alive():
        raise web.HTTPConflict(text='Session worker is already alive; reconnect instead')
    directory = Path(app['options']['output']) / identity
    if not (directory/'checkpoint.pkl').is_file() or not (directory/'session.json').is_file():
        raise web.HTTPNotFound(text='No recoverable local checkpoint')
    if (directory/'lifecycle.json').exists():
        raise web.HTTPConflict(text='此会话已请求结束，不能恢复控制；数据仍保留')
    saved = json.loads((directory/'session.json').read_text())
    if saved.get('status') == 'closed':
        raise web.HTTPConflict(text='Session was finalized; create a new session instead')
    old_pid = saved.get('worker_pid')
    # Fail closed if a former worker may still own the recording after parent exit.
    if old_pid:
        try:
            os.kill(int(old_pid), 0)
        except ProcessLookupError:
            pass
        except PermissionError:
            raise web.HTTPConflict(text='Previous worker ownership is uncertain')
        else:
            raise web.HTTPConflict(text='Previous worker process still exists; do not duplicate it')
    return saved


def spawn_recovery(app, saved, *, background, preload=False):
    saved = dict(saved, recover=True, background=bool(background), preload=bool(preload))
    if background:
        saved['background_by'] = '后台继续'
    handle = WorkerHandle(app['context'], saved['config'], saved, app['options'])
    handle.process.start()
    app['sessions'][saved['id']] = handle
    app['suspended'].pop(saved['id'], None)
    app['pending_recoveries'].pop(saved['id'], None)
    handle.task = asyncio.create_task(pump_worker(app, handle))
    return handle


async def _recover_session(request):
    identity = request.match_info['identity']
    start_recovery(request.app, identity)
    return web.json_response(dict(id=identity,status='recovering'),status=202)


def start_recovery(app, identity):
    """A person continues or takes over a saved session (seat and memory permitting)."""
    saved = recoverable(app, identity)
    if seats_in_use(app) >= app['options']['max_sessions']:
        raise web.HTTPConflict(text='All simulation slots are occupied')
    admission_resources(app)
    if seats_in_use(app)+len(app['warm']) >= app['options']['max_sessions']:
        # Reserve the retiring warm slot for this recovery. Otherwise the
        # preheater immediately fills it before the browser's retry arrives.
        app['pending_recoveries'][identity]=time.monotonic()+30.
        if app['warm']:
            retiring=next(iter(app['warm'].values()))
            if not getattr(retiring,'retiring',False):
                retiring.send(None,dict(type='_shutdown'))
                retiring.retiring=True
        raise web.HTTPServiceUnavailable(text='正在释放预热席位，请稍后重试恢复')
    # A person continues or takes over: the driver never restarts on its own.
    return spawn_recovery(app, saved, background=False)


def ready_handle(app, rid):
    h = app['warm'].get(rid)
    return bool(h and h.process.is_alive() and h.warm_ready and not getattr(h, 'retiring', False))


async def request_close(app, handle, connection):
    if handle.status.get('owner') != connection:
        raise PermissionError('控制权已转移，请接管后再结束会话')
    if getattr(handle, 'closing', False):
        return
    # Write intent before accepting; process crash cannot resurrect the session.
    path = Path(app['options']['output']) / handle.id / 'lifecycle.json'
    await asyncio.to_thread(atomic_manifest, path, dict(schema='mm-human-lifecycle/1',
        state='closing', requested_at=time.time()))
    handle.closing = True
    handle.status.update(closing=True, busy=True, busy_reason='close')
    handle.close_signal.set()
    for client in list(handle.clients.values()):
        await enqueue_client(client, dict(type='closing', accepted=True, slot_released=False))


async def websocket(request):
    app = request.app
    handle = app["sessions"].get(request.query.get("session"))
    if handle is None:
        raise web.HTTPNotFound(text="Unknown session")
    role = request.query.get("role", "watch")
    if role not in ("control", "watch"):
        raise web.HTTPBadRequest(text="Unknown role")
    stream = request.query.get('stream', 'all')
    if stream not in ('all', 'state', 'frames') or (stream == 'frames' and role != 'watch'):
        raise web.HTTPBadRequest(text='Invalid preview stream')
    try:
        preview_fps = float(request.query.get('fps', '10'))
        if preview_fps not in (2., 5., 10.):
            raise ValueError()
    except ValueError:
        raise web.HTTPBadRequest(text='Preview fps must be 2, 5, or 10')
    ws = web.WebSocketResponse(max_msg_size=16*1024, heartbeat=15, compress=False)
    await ws.prepare(request)
    # Never put tokens in URLs/access logs. Authenticate before exposing state.
    try:
        auth = await asyncio.wait_for(ws.receive_json(), timeout=10.)
    except Exception:
        await ws.close(code=1008, message=b"Authentication required")
        return ws
    if auth.get("type") != "auth" or not valid_token(app, auth.get("token")):
        await ws.close(code=1008, message=b"Authentication failed")
        return ws
    if (not handle.process.is_alive() or handle.status.get('closed') or
            getattr(handle, 'closing', False)):
        released = not handle.process.is_alive()
        await ws.send_json(dict(type='closed' if released else 'closing',
            slot_released=released, message='席位已释放' if released else '正在保存并释放席位，请等待状态确认'))
        await ws.close(code=1000)
        return ws
    connection = uuid.uuid4().hex
    client = dict(ws=ws, outgoing=asyncio.Queue(maxsize=24), frame=None, stream=stream, preview_fps=preview_fps)
    handle.clients[connection] = client
    preview_interest(handle)
    sender = asyncio.create_task(send_client(client))
    operator = str(auth.get("operator", auth.get("nickname", handle.identity["nickname"]))).strip()[:80]
    try:
        if role == "control":
            if not operator:
                await ws.close(code=1008, message=b"Operator name required")
                return ws
            if is_background(handle) and seats_in_use(app) >= app['options']['max_sessions']:
                await ws.send_json(dict(type='error', code='seats_full', message='人工席位已满，暂时不能接管；请稍后再试。'))
                await ws.close(code=1000)
                return ws
            handle.send(connection, dict(type="_acquire", operator=operator, takeover=auth.get('takeover') is True))
        await enqueue_client(client, _client_message(handle, connection, dict(type="status", status=handle.status)))
        if handle.latest_frame:
            await enqueue_client(client, _client_message(handle, connection, handle.latest_frame))
        async for message in ws:
            if message.type != WSMsgType.TEXT:
                continue
            try:
                body = json.loads(message.data)
                if not isinstance(body, dict):
                    raise ValueError("Expected JSON object")
                if role != "control":
                    if body.get("type") != "heartbeat":
                        raise PermissionError("Read-only spectator")
                    continue
                if body.get("type", "").startswith("_"):
                    raise ValueError("Reserved command")
                if body.get('type') == 'close':
                    await request_close(app, handle, connection)
                    continue
                if getattr(handle, 'closing', False):
                    if body.get('type') == 'heartbeat':
                        await enqueue_client(client, dict(type='pong', server_time=time.time()))
                    else:
                        await enqueue_client(client, dict(type='closing', accepted=True))
                    continue
                if handle.status.get("initializing") and body.get("type") != "heartbeat":
                    raise ValueError("Environment initialization is pending")
                if handle.status.get("initializing"):
                    continue
                if handle.status.get('owner') != connection:
                    if body.get('type') == 'heartbeat':
                        continue
                    await enqueue_client(client, _client_message(handle, connection, dict(
                        type='error', code='lease_lost', message='此连接没有控制权；请点击“重新连接 / 接管”后再操作。', status=handle.status)))
                    continue
                if body.get('type') == 'reject_layout':
                    # Operator judges this object layout unusable: mark the
                    # session abandoned (recordings kept), retire the layout for
                    # all four targets, and end the session.
                    reason = str(body.get('reason', '')).strip()[:300]
                    if not reason:
                        raise ValueError('请写明拒绝这个布局的原因')
                    handle.layout_rejection = reason
                    handle.send(connection, dict(type='abandon', seq=body.get('seq'), reason='layout_rejected: ' + reason))
                    await request_close(app, handle, connection)
                    continue
                handle.send(connection, body)
                if body.get('type') == 'heartbeat':
                    await enqueue_client(client, dict(type='pong', server_time=time.time()))
            except (ValueError, PermissionError, OSError) as exc:
                await enqueue_client(client, dict(type="error", command=body.get("type"), message=str(exc)))
    finally:
        handle.clients.pop(connection, None)
        preview_interest(handle)
        if role == "control":
            with contextlib.suppress(ValueError):
                handle.send(connection, dict(type="_release"))
        sender.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await sender
    return ws


def preview_interest(handle):
    """Generate only the fastest preview actually requested by viewers."""
    fps = max((c.get('preview_fps',10.) for c in handle.clients.values()
               if c.get('stream','all') in ('all','frames')), default=0.)
    if fps == getattr(handle, '_preview_fps', 0.):
        return
    handle._preview_fps = fps
    with contextlib.suppress(ValueError):
        handle.send(None, dict(type='_preview_fps',fps=fps))


async def cleanup(app):
    for name in ('preheat_task', 'background_task', 'reclaim_task'):
        if app.get(name):
            app[name].cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await app[name]
    # Keep references even when a pump moves its session to the suspended list.
    handles = list(app['sessions'].values()) + list(app['warm'].values())
    for handle in app['warm'].values():
        if handle.process.is_alive():
            handle.send(None,dict(type='_shutdown'))
    live = [h for h in app['sessions'].values() if h.process.is_alive()]
    print(f"shutdown: suspending {len(live)} live session(s), {len(app['warm'])} warm scene(s)", flush=True)
    for handle in live:
        # Closing sessions finish their save; all others are saved resumable
        # (no export): operators continue and background runs resume later.
        if getattr(handle, 'closing', False):
            continue
        suspend_handle(handle, 'shutdown')
    # Exports can exceed two minutes. Keep consuming events/frames until the
    # workers exit and their pumps finish score submission and pool accounting.
    # Cancelling pumps early strands queue feeders, then multiprocessing.join.
    pending = {h.task for h in handles if h.task is not None}
    while pending:
        done, pending = await asyncio.wait(pending, timeout=120.)
        for task in done:
            task.result()
        if pending:
            print('shutdown: still draining', len(pending), 'worker(s); saves retained', flush=True)
    print('shutdown: workers left', sum(h.process.is_alive() for h in handles), flush=True)
    await app['scoring'].close()
    for handle in handles:
        for client in list(handle.clients.values()):
            await client['ws'].close(code=1001, message=b'Server shutting down')


def make_app(*, requests, token, output, ui=None, max_sessions=2, nas_root=None,
             gpu=None, fps=10, view_size=448, min_free_gib=12, heartbeat_timeout=2.,
             min_free_ram_gib=20., score_workers=1, score_timeout=300.,
             preheated_dir=None, preheat_enabled=True, scene_memory_gib=0., scene_pool=None,
             room_catalog=None, scene_revision=None, max_warm=2, defer_images=True, catalog_shard=None,
             idle_release_min=10., idle_close_min=0., idle_suspend_min=30., max_background=0, max_parked=8,
             background_reserve_gib=16., preload_claims=0, user_rss_budget_gib=0., background_prefer=()):
    if not token or len(token) < 16:
        raise ValueError("Access token must contain at least 16 characters")
    if not 1 <= max_sessions <= 24:
        raise ValueError("max_sessions must be 1..24 (RAM admission still applies per scene)")
    if not 1 <= fps <= 20:
        raise ValueError("Preview fps must be in [1,20]")
    Path(output).mkdir(parents=True, exist_ok=True)
    app = web.Application(middlewares=[security], client_max_size=16*1024)
    app["token"], app["requests"], app["sessions"] = token, requests, {}
    app['pool'] = None
    if room_catalog and not scene_pool:
        raise ValueError('Room catalog requires a durable scene pool')
    # --room-catalog PATH[=REVISION], repeatable; without a revision the catalog is bound to --scene-revision.
    entries = [room_catalog] if isinstance(room_catalog, str) else list(room_catalog or [])
    app['room_catalogs'] = [tuple(entry.split('=', 1)) if '=' in entry else (entry, None) for entry in entries]
    app['room_catalog'], app['catalog_error'] = (entries[0] if entries else None), None
    if scene_pool:
        from pamm.human_scene_pool import HumanScenePool
        app['pool'] = HumanScenePool(scene_pool, requests, history=output, catalog_managed=bool(room_catalog))
        app['requests'] = app['pool'].pending()
    app["context"] = mp.get_context("spawn")
    app["ui"] = str(ui or HERE / "teleop_ui.html")
    app["options"] = dict(output=str(Path(output).resolve()), max_sessions=max_sessions,
        nas_root=str(nas_root) if nas_root else None, gpu=gpu, fps=fps, view_size=view_size,
        min_free_gib=min_free_gib, heartbeat_timeout=heartbeat_timeout,min_free_ram_gib=min_free_ram_gib,
        scene_memory_gib=scene_memory_gib, max_warm=max(0, min(int(max_warm), max_sessions)),
        defer_images=defer_images, catalog_shard=catalog_shard,
        idle_release_min=float(idle_release_min), idle_close_min=float(idle_close_min),
        idle_suspend_min=float(idle_suspend_min), max_background=max(0, int(max_background)),
        background_prefer=tuple(t.strip().upper() for t in background_prefer if t.strip()),
        max_parked=max(0, int(max_parked)), background_reserve_gib=float(background_reserve_gib),
        preload_claims=max(0, int(preload_claims)), user_rss_budget_gib=max(0., float(user_rss_budget_gib)))
    if catalog_shard:
        shard_catalog(dict(requests=[]), catalog_shard)
    # Scene preheating: scan existing, then start background worker for missing.
    if preheated_dir is None and nas_root:
        preheated_dir = Path(nas_root) / "preheated"
    app["preheated_dir"] = Path(preheated_dir) if preheated_dir else None
    app['options']['revision']=scene_revision or code_digest(HERE.parent)
    app['options']['code']=code_digest(HERE.parent)[:16]       # recorded with every worker failure
    app['options']['preheated_dir']=str(app['preheated_dir']) if app['preheated_dir'] else None
    app["preheated"] = scan_preheated(app["preheated_dir"],app['options']['revision'])
    app['warm'],app['preheat_failed']={},set()
    app['pending_recoveries'], app['claim_holds'], app['claim_holders'] = {}, {}, {}
    app['admission_lock']=asyncio.Lock()
    app['suspended'] = scan_suspended(app)
    app['preheat_failed'].update(row['request_id'] for row in app['preheated'].values() if row.get('status')=='failed')
    app["preheat_enabled"] = preheat_enabled and app["preheated_dir"] is not None
    app["preheat_process"] = None
    app["preheat_stop"] = None
    app.router.add_get("/", index)
    app.router.add_get("/api/requests", requests_index)
    app.router.add_get("/api/sessions", list_sessions)
    app.router.add_post("/api/sessions", create_session)
    app.router.add_post("/api/sessions/{identity}/recover", recover_session)
    app.router.add_post("/api/claim_next", claim_next)
    app.router.add_get("/ws", websocket)
    async def notify_score(session_id,row):
        handle=app["sessions"].get(session_id)
        if handle is None:return
        visible={key:row[key] for key in ("job_id","status","output","reason","archive") if key in row}
        if handle.identity["mode"] == "guided" and "report" in row:
            visible["report"]=row["report"]
        handle.score_jobs[row["job_id"]]=visible
        for client in handle.clients.values():
            await enqueue_client(client,dict(type="score_status",**visible))
    app["scoring"] = ScoringQueue(output,notify_score,slots=score_workers,timeout=score_timeout,
        min_ram_gib=min_free_ram_gib+scene_memory_gib,nas_root=nas_root,
        can_start=lambda: not any(not h.status.get('paused', True) or h.status.get('pending_steps', 0)
                                 for h in app['sessions'].values()))
    async def start_scoring(app):app["scoring"].start()
    app.on_startup.append(start_scoring)
    async def start_preheat(app):
        if not app["preheat_enabled"]:
            return
        app['preheat_task']=asyncio.create_task(maintain_preheat(app))
    app.on_startup.append(start_preheat)
    async def start_reclaim(app):
        app['reclaim_task'] = asyncio.create_task(reclaim_idle_seats(app))
    app.on_startup.append(start_reclaim)
    async def start_background(app):
        app['background_task'] = asyncio.create_task(maintain_background(app))
    app.on_startup.append(start_background)
    app.on_cleanup.append(cleanup)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Set a LAN address explicitly for laboratory access")
    parser.add_argument("--port", type=int, default=5700)
    parser.add_argument("--requests", required=True, help="JSON/JSONL frozen interactive environment configs")
    parser.add_argument("--output", required=True, help="Local atomic recording and session directory")
    parser.add_argument("--token-file", required=True, help="Access token file")
    parser.add_argument("--nas-root")
    parser.add_argument("--gpu", help="Worker CUDA_VISIBLE_DEVICES; simulator stays out of the web process")
    parser.add_argument("--max-sessions", type=int, default=2)
    parser.add_argument("--max-warm", type=int, default=2, help="Preheated idle scenes kept resident (each holds a full scene in RAM)")
    parser.add_argument("--record-images", action="store_true", help="Store per-step RGB in exports (default: deferred, backfilled offline)")
    parser.add_argument("--catalog-shard", help="K/N: serve only the catalog rooms with hash %% N == K (multi-server)")
    parser.add_argument("--fps", type=int, default=10, help="Preview only; simulation/data remain 20 Hz")
    parser.add_argument("--view-size", type=int, default=448)
    parser.add_argument("--min-free-gib", type=float, default=12)
    parser.add_argument("--heartbeat-timeout", type=float, default=2.)
    parser.add_argument("--min-free-ram-gib",type=float,default=20.)
    parser.add_argument("--scene-memory-gib",type=float,default=0.,help="Extra admission RAM per new or still-initializing scene")
    parser.add_argument("--score-workers",type=int,default=1,choices=(0,1))
    parser.add_argument("--score-timeout",type=float,default=300.)
    parser.add_argument("--preheated-dir",help="Directory with verified preheated scenes; default NAS_ROOT/preheated")
    parser.add_argument("--scene-pool", help="Durable consumable preference/layout inventory JSON")
    parser.add_argument("--room-catalog", action="append",
                        help="Version-bound screened room catalog JSON, PATH or PATH=REVISION (repeatable: one per "
                             "difficulty; without =REVISION it must match --scene-revision)")
    parser.add_argument("--scene-revision", help="Screened physics revision when only the server/UI changed")
    parser.add_argument("--no-preheat",action="store_true",help="Disable background scene preheating")
    parser.add_argument("--ui", help="Operator page to serve (default scripts/teleop_ui.html)")
    parser.add_argument("--idle-release-min", type=float, default=10.,
                        help="Close a session with no recorded steps after this many minutes without a controller (0: never)")
    parser.add_argument("--idle-close-min", type=float, default=0.,
                        help="Close (and save) a session with recorded steps after this many minutes without a controller (0: never)")
    parser.add_argument("--idle-suspend-min", type=float, default=30.,
                        help="Save to disk (resumable, frees seat and RAM) a session with steps after this many minutes without a controller (0: never)")
    parser.add_argument("--max-background", type=int, default=0,
                        help="Background autopilot sessions running at once (0: background collection off)")
    parser.add_argument("--background-prefer", default="",
                        help="Comma-separated target preferences the background starts first (e.g. F)")
    parser.add_argument("--max-parked", type=int, default=8,
                        help="Background sessions kept in RAM while waiting for a person; older ones are saved to disk")
    parser.add_argument("--background-reserve-gib", type=float, default=16.,
                        help="RAM kept free for people (beyond a scene's admission) before starting background work")
    parser.add_argument("--preload-claims", type=int, default=0,
                        help="Saved sessions that 「领取下一个场景」 hands out next, kept loaded in RAM ahead of the claim (0: off)")
    parser.add_argument("--user-rss-budget-gib", type=float, default=0.,
                        help="Resident memory of ALL processes of this account kept under this (195/196 memoryguard stops "
                             "the account's newest process above 100 GiB): background starts wait, background sessions are "
                             "saved above it, people get memory from the background (0: off)")
    args = parser.parse_args()
    token_path = Path(args.token_file)
    if not token_path.is_file():
        token_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(token_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(secrets.token_urlsafe(32) + "\n")
    if token_path.stat().st_mode & 0o077:
        parser.error("Token file must be private (chmod 600)")
    token = token_path.read_text().strip()
    if not token:
        parser.error('Token file is empty; supply a private, non-empty token file')
    app = make_app(requests=load_requests(args.requests), token=token,
        output=args.output, max_sessions=args.max_sessions, nas_root=args.nas_root,
        gpu=args.gpu, fps=args.fps, view_size=args.view_size, min_free_gib=args.min_free_gib,
        heartbeat_timeout=args.heartbeat_timeout,min_free_ram_gib=args.min_free_ram_gib,
        score_workers=args.score_workers,score_timeout=args.score_timeout,
        preheated_dir=args.preheated_dir,preheat_enabled=not args.no_preheat,
        scene_memory_gib=args.scene_memory_gib,scene_pool=args.scene_pool,room_catalog=args.room_catalog,
        scene_revision=args.scene_revision, max_warm=args.max_warm, defer_images=not args.record_images,
        catalog_shard=args.catalog_shard, ui=args.ui,
        idle_release_min=args.idle_release_min, idle_close_min=args.idle_close_min,
        idle_suspend_min=args.idle_suspend_min, max_background=args.max_background,
        max_parked=args.max_parked, background_reserve_gib=args.background_reserve_gib,
        preload_claims=args.preload_claims, user_rss_budget_gib=args.user_rss_budget_gib,
        background_prefer=args.background_prefer.split(','))
    print(f"Human collection server: {args.host}:{args.port}; token file: {token_path}; attachment disabled", flush=True)
    web.run_app(app, host=args.host, port=args.port, access_log=None, print=None)


if __name__ == "__main__":
    main()
