import threading

import pytest

from pamm.interactive_journal import Journal, Snapshot


def test_slow_disk_does_not_block_control_and_publication_is_ordered(tmp_path):
    journal = Journal(tmp_path, async_io=True)
    entered, release = threading.Event(), threading.Event()
    original = journal._write
    def slow(*args):
        entered.set()
        assert release.wait(5)
        original(*args)
    journal._write = slow
    journal.append_event('{"step":1}\n')
    assert entered.wait(2)
    state = {'current': Snapshot({'value': 1}), 'actions': [1]}
    journal.save(state)
    state['actions'].append(2)
    journal.append_event('{"step":2}\n')
    assert journal.io_status()['pending_writes'] >= 3
    assert not (tmp_path/'checkpoint.pkl').exists()
    release.set()
    journal.flush()
    restored = Journal(tmp_path).load()
    assert restored['actions'] == [1]
    assert restored['current'].state['value'] == 1
    assert (tmp_path/'events.jsonl').read_text().splitlines() == ['{"step":1}', '{"step":2}']
    journal.close()


def test_disk_error_never_reports_success(tmp_path):
    journal = Journal(tmp_path, async_io=True)
    def fail(*args):
        raise OSError('injected NAS failure')
    journal._write = fail
    journal.save({'step': 2})
    with pytest.raises(OSError, match='NAS journal write failed'):
        journal.flush()
    with pytest.raises(OSError):
        journal.append_event('{}\n')
    assert not (tmp_path/'checkpoint.pkl').exists()


def test_sustained_events_are_batched_without_reordering(tmp_path):
    journal = Journal(tmp_path, async_io=True)
    entered, release = threading.Event(), threading.Event()
    calls = []
    original = journal._write
    def slow(*args):
        calls.append(args[1])
        entered.set()
        assert release.wait(5)
        original(*args)
    journal._write = slow
    journal.append_event('0\n')
    assert entered.wait(2)
    for step in range(1, 100):
        journal.append_event(str(step)+'\n')
    release.set()
    journal.flush()
    assert len(calls) <= 3
    assert (tmp_path/'events.jsonl').read_text().splitlines() == list(map(str,range(100)))
    journal.close()


def test_sync_checkpoint_can_be_extended_with_packed_objects(tmp_path):
    sync = Journal(tmp_path)
    sync.save({'current':Snapshot({'step':20})})
    new = Journal(tmp_path,async_io=True)
    previous = new.load()['current']
    new.save({'previous':previous,'current':Snapshot({'step':40})})
    new.close()
    loaded = Journal(tmp_path).load()
    assert loaded['previous'].state['step'] == 20
    assert loaded['current'].state['step'] == 40
    assert len(list((tmp_path/'objects').glob('*.pack'))) == 1


def test_truncated_pack_is_rejected(tmp_path):
    import pickle
    journal = Journal(tmp_path,async_io=True)
    journal.save({'current':Snapshot({'step':40})})
    journal.close()
    next((tmp_path/'objects').glob('*.pack')).write_bytes(b'')
    with pytest.raises(pickle.UnpicklingError,match='Incomplete packed'):
        Journal(tmp_path).load()


def test_appends_are_made_durable_before_the_checkpoint_that_follows(tmp_path):
    journal = Journal(tmp_path, async_io=True)
    order, entered, release = [], threading.Event(), threading.Event()
    write, sync = journal._write, journal._sync
    def logged_write(path, data, mode, publish=None):
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
        order.append('publish' if publish is not None else mode)
        write(path, data, mode, publish)
    def logged_sync():
        order.append('sync')
        sync()
    journal._write, journal._sync = logged_write, logged_sync
    journal.append_event('{"step":0}\n')
    assert entered.wait(2)
    for step in range(1, 30):
        journal.append_event('{"step":%d}\n' % step)
    journal.save({'current': Snapshot({'step': 29})})
    release.set()
    journal.flush()
    assert order.index('publish') > max(i for i, kind in enumerate(order) if kind == 'ab')
    assert 'sync' in order[:order.index('publish')]
    journal.close()
    assert len((tmp_path/'events.jsonl').read_text().splitlines()) == 30
    assert Journal(tmp_path).load()['current'].state['step'] == 29


def test_checkpoint_is_compressed_and_reloads(tmp_path):
    import pickle
    journal = Journal(tmp_path, async_io=True)
    journal.save({'actions': list(range(5000))})
    journal.close()
    data = (tmp_path/'checkpoint.pkl').read_bytes()
    assert data[:1] == b'x' and len(data) < len(pickle.dumps(list(range(5000)), protocol=5))
    assert Journal(tmp_path).load()['actions'][-1] == 4999
