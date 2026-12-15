import asyncio
import queue
from types import SimpleNamespace

from test_teleop_server import FakeHandle, write_session


def _killed_worker(tmp_path, sid, exitcode, checkpoint=True, failure=None, resumable=False):
    from collection.scripts.teleop_server import pump_worker
    d = write_session(tmp_path, sid, status='ready', step=7)
    if not checkpoint:
        (d / 'checkpoint.pkl').unlink()
    finished = []

    async def scenario():
        h = FakeHandle(); h.id = sid; h.failure = failure; h.identity = dict(h.identity, request_id='r')
        if failure:            # the worker's "failed" message (session_worker's except block)
            h.terminal_reported, h.resumable_failure = True, resumable
        h.process = SimpleNamespace(is_alive=lambda: False, exitcode=exitcode, join=lambda timeout: None)
        h.events = queue.Queue(); h.frames = queue.Queue()
        app = {'pool': SimpleNamespace(finish=lambda *a, **k: finished.append((a, k))), 'admission_lock': asyncio.Lock(),
               'sessions': {sid: h}, 'suspended': {}, 'options': dict(output=str(tmp_path)),
               'background_start_deaths': []}
        await asyncio.wait_for(pump_worker(app, h), timeout=3.)
        return app
    return asyncio.run(scenario()), finished


def test_a_worker_killed_by_a_signal_keeps_its_saved_scene_reserved_and_listed(tmp_path):
    sid = 'a' * 32
    app, finished = _killed_worker(tmp_path, sid, -15)
    assert not finished and sid in app['suspended']          # memory guard / kill: resumable, not "failed"


def test_a_killed_worker_without_a_checkpoint_or_a_crash_still_ends_as_before(tmp_path):
    app, finished = _killed_worker(tmp_path, 'b' * 32, -9, checkpoint=False)
    assert finished and finished[0][1]['outcome'] == 'failed'
    app, finished = _killed_worker(tmp_path, 'c' * 32, 1)     # an error exit (not a signal) is a failure
    assert finished and finished[0][1]['outcome'] == 'failed'


def test_startup_gives_a_crash_released_scene_back_to_its_newest_resumable_session(tmp_path):
    import os, time
    from collection.scripts.teleop_server import scan_suspended
    old, new = 'd' * 32, 'e' * 32
    write_session(tmp_path, old, status='ready', worker_pid=0)
    time.sleep(.01)
    p = write_session(tmp_path, new, status='suspended', step=9)
    os.utime(p / 'session.json', (time.time() + 5, time.time() + 5))
    entries = {'r': dict(state='pending', session_id=None)}
    reserved = []
    def reserve(rid, session_id):
        reserved.append((rid, session_id)); entries[rid].update(state='reserved', session_id=session_id)
    pool = SimpleNamespace(data=dict(entries=entries), reserve=reserve)
    rows = scan_suspended({'options': dict(output=str(tmp_path)), 'pool': pool})
    assert reserved == [('r', new)] and new in rows and old not in rows


def test_a_crashed_session_with_the_background_flag_is_listed_with_its_last_parked_state(tmp_path):
    from collection.scripts.teleop_server import suspended_row
    d = write_session(tmp_path, 'f' * 32, status='ready', background=True,
                      last_background=dict(state='parked', reason='x', homed=1, objects=4))
    assert suspended_row(d)['background']['state'] == 'parked'
    d = write_session(tmp_path, 'g' * 32, status='ready', background=False)
    assert suspended_row(d)['background'] is None


def test_a_worker_that_raised_with_its_journal_kept_stays_reserved_and_listed(tmp_path):
    sid = 'h' * 32
    app, finished = _killed_worker(tmp_path, sid, 0, failure="AttributeError: x", resumable=True)
    assert not finished and sid in app['suspended']


def test_a_worker_that_raised_too_often_ends_with_the_reason_in_the_pool(tmp_path):
    app, finished = _killed_worker(tmp_path, 'i' * 32, 0, failure="AttributeError: x", resumable=False)
    assert finished and finished[0][1]['outcome'] == 'failed' and finished[0][1]['reason'] == "AttributeError: x"


def test_resumable_after_error_until_the_limit(tmp_path):
    from collection.scripts.teleop_server import MAX_RESUMABLE_ERRORS, record_failure, resumable_after_error, failure_count
    d = write_session(tmp_path, 'j' * 32, status='ready', step=3)
    for n in range(MAX_RESUMABLE_ERRORS):
        record_failure(d, 'exception', 'G', step=n)
        record_failure(d, 'signal', 'killed by signal 15')            # kills do not count
        assert resumable_after_error(d)
    record_failure(d, 'exception', 'G')
    assert failure_count(d) == MAX_RESUMABLE_ERRORS + 1 and not resumable_after_error(d)
    fresh = write_session(tmp_path, 'k' * 32, status='ready')
    record_failure(fresh, 'exception', 'G')
    assert resumable_after_error(fresh)
    (fresh / 'checkpoint.pkl').unlink()                                # nothing saved yet: nothing to resume
    assert not resumable_after_error(fresh)


def test_a_killed_worker_leaves_its_reason_in_failures_jsonl(tmp_path):
    import json
    sid = 'l' * 32
    _killed_worker(tmp_path, sid, -15)
    rows = [json.loads(line) for line in (tmp_path / sid / 'failures.jsonl').read_text().splitlines()]
    assert [(r['kind'], r['message']) for r in rows] == [('signal', 'killed by signal 15')]
