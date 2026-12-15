"""Shutdown must keep queue consumers alive until saving workers finish."""
import asyncio
import multiprocessing as mp
import time
from types import SimpleNamespace

from collection.scripts import teleop_server as server


def test_cleanup_waits_past_report_interval_and_finishes_bookkeeping(monkeypatch):
    async def exercise():
        order = []
        waits = []
        real_wait = asyncio.wait

        async def short_wait(tasks, *, timeout):
            waits.append(timeout)
            return await real_wait(tasks, timeout=.01)

        monkeypatch.setattr(server.asyncio, 'wait', short_wait)
        app = dict(sessions={}, warm={})

        async def scoring_close():
            order.append('scoring_closed')

        app['scoring'] = SimpleNamespace(close=scoring_close)

        async def scheduler():
            try:
                await asyncio.Event().wait()
            finally:
                order.append('scheduler_stopped')

        for name in ('preheat_task', 'background_task', 'reclaim_task'):
            app[name] = asyncio.create_task(scheduler())
        await asyncio.sleep(0)

        handles = []
        for name, closing, warm in (('saving', True, False), ('suspending', False, False), ('warm', False, True)):
            state = {'alive': True}
            commands = []

            async def ws_close(*, code, message, name=name):
                order.append(name + '_client_closed')

            handle = SimpleNamespace(id=name, closing=closing, status={'step': 3},
                clients={'viewer': {'ws': SimpleNamespace(close=ws_close)}},
                process=SimpleNamespace(is_alive=lambda state=state: state['alive']),
                send=lambda owner, message, commands=commands: commands.append(message), task=None)

            async def pump(handle=handle, state=state, name=name):
                await asyncio.sleep(.05)
                state['alive'] = False
                # Child exit is not the end: queue draining and pool updates follow.
                await asyncio.sleep(.03)
                order.append(name + '_accounted')
                if name == 'suspending':
                    app['sessions'].pop(name)

            handle.task = asyncio.create_task(pump())
            app['warm' if warm else 'sessions'][name] = handle
            handles.append((handle, commands))

        await asyncio.wait_for(server.cleanup(app), timeout=2.)
        assert len(waits) > 1 and all(t == 120. for t in waits)
        assert order.count('scheduler_stopped') == 3
        assert handles[0][1] == []  # An export in progress must not receive suspend.
        assert handles[1][1][0]['type'] == '_suspend'
        assert handles[2][1][0]['type'] == '_shutdown'
        for handle, _ in handles:
            assert handle.task.done() and not handle.task.cancelled()
            assert order.index(handle.id + '_accounted') < order.index('scoring_closed')
            assert handle.id + '_client_closed' in order

    asyncio.run(exercise())


def _slow_queue_writer(events):
    time.sleep(.2)
    events.put(dict(type='status', status={'payload': 'x' * (2 * 1024 * 1024)}))
    events.put(dict(type='closed'))


def test_cleanup_drains_real_multiprocessing_feeder_after_long_save(monkeypatch):
    async def exercise():
        context = mp.get_context('spawn')
        events, frames = context.Queue(64), context.Queue(2)
        process = context.Process(target=_slow_queue_writer, args=(events,))
        process.start()
        real_wait = asyncio.wait
        reports = []

        async def short_wait(tasks, *, timeout):
            reports.append(timeout)
            return await real_wait(tasks, timeout=.01)

        monkeypatch.setattr(server.asyncio, 'wait', short_wait)
        scoring_closed = []

        async def scoring_close():
            scoring_closed.append(True)

        handle = SimpleNamespace(id='saving', identity={}, process=process, events=events,
            frames=frames, status={}, clients={}, failure=None, closing=True, task=None)
        app = dict(sessions={'saving': handle}, warm={}, pool=None,
                   scoring=SimpleNamespace(close=scoring_close))
        handle.task = asyncio.create_task(server.pump_worker(app, handle))
        try:
            await asyncio.wait_for(server.cleanup(app), timeout=10.)
            assert process.exitcode == 0 and not process.is_alive()
            assert handle.status['closed'] and handle.terminal_reported
            assert len(reports) > 1 and scoring_closed
            assert not handle.task.cancelled()
        finally:
            if not handle.task.done():
                handle.task.cancel()
                await asyncio.gather(handle.task, return_exceptions=True)
            if process.is_alive():
                process.terminate()
            process.join(timeout=2.)
            events.close()
            frames.close()

    asyncio.run(exercise())
