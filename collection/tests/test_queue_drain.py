import asyncio
import queue
import threading
import time
from types import SimpleNamespace

from test_teleop_server import FakeHandle, write_session


class StuckQueue:
    """A worker's queue whose writer died in the middle of a message: get() never returns (pipe_read)."""
    def __init__(self):
        self.entered = threading.Event()

    def get(self, timeout=None):
        self.entered.set()
        threading.Event().wait()          # forever, like _recv_bytes on a partial message


def _pump(tmp_path, handle):
    from collection.scripts.teleop_server import pump_worker
    app = {'pool': SimpleNamespace(finish=lambda *a, **k: None), 'admission_lock': asyncio.Lock(),
           'sessions': {handle.id: handle}, 'suspended': {}, 'options': dict(output=str(tmp_path)),
           'background_start_deaths': []}
    async def scenario():
        started = time.monotonic()
        await asyncio.wait_for(pump_worker(app, handle), timeout=10.)
        return time.monotonic() - started
    return asyncio.run(scenario())


def _handle(sid, events, exitcode=-15):
    h = FakeHandle(); h.id = sid; h.failure = None; h.identity = dict(h.identity, request_id='r')
    h.process = SimpleNamespace(is_alive=lambda: False, exitcode=exitcode, join=lambda timeout: None)
    h.events, h.frames = events, queue.Queue()
    return h


def test_a_worker_pipe_left_with_a_partial_message_does_not_freeze_the_server(tmp_path, monkeypatch):
    import collection.scripts.teleop_server as server
    monkeypatch.setattr(server, 'DRAIN_GRACE_S', .3)
    sid = 'm' * 32
    write_session(tmp_path, sid, status='ready', step=5)
    stuck = StuckQueue()
    elapsed = _pump(tmp_path, _handle(sid, stuck))
    assert stuck.entered.is_set() and elapsed < 5.               # the pump ended; only the reader thread waits


def test_messages_sent_just_before_the_exit_are_still_handled(tmp_path):
    sid = 'n' * 32
    write_session(tmp_path, sid, status='ready', step=5)
    events = queue.Queue()
    events.put(dict(type='failed', message='AttributeError: x', resumable=True))
    h = _handle(sid, events, exitcode=0)
    _pump(tmp_path, h)
    assert h.failure is None and getattr(h, 'resumable_failure', False) and h.suspended   # kept resumable
