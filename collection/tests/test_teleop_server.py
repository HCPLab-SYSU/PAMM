import asyncio
import json
import queue
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer
from collection.scripts.teleop_server import make_app, load_requests, _client_message


TOKEN='a-secure-test-token-for-local-unit-tests'


class FakeProcess:
    def is_alive(self):return True


class FakeHandle:
    def __init__(self):
        self.id='f'*32
        self.identity=dict(id=self.id,nickname='Alice',mode='guided',request_id='r')
        self.clients={};self.process=FakeProcess();self.latest_frame=None;self.task=None
        self.status=dict(step=0,paused=True,owner=None,mode='guided')
        self.messages=[]
    def send(self,owner,message):self.messages.append((owner,message))


def test_http_and_websocket_auth_watchers_do_not_control(tmp_path):
    async def scenario():
        app=make_app(requests={'r':{'id':'r','label':'room','config':{'target':'C'}}},
                     token=TOKEN,output=tmp_path)
        # Test only I/O; worker lifecycle has independent core tests.
        app.on_cleanup.clear()
        app.on_startup.clear()
        handle=FakeHandle();app['sessions'][handle.id]=handle
        async with TestClient(TestServer(app)) as client:
            assert (await client.get('/api/requests')).status==401
            good={'Authorization':'Bearer '+TOKEN}
            response=await client.get('/api/requests',headers=good)
            assert response.status==200 and (await response.json())[0]['id']=='r'
            response=await client.get('/api/requests',headers={**good,'Origin':'http://evil.invalid'})
            assert response.status==403
            invalid=await client.ws_connect('/ws?session='+handle.id)
            await invalid.send_json({'type':'auth','token':'wrong'})
            assert (await invalid.receive()).type.name in ('CLOSE','CLOSED')
            watcher=await client.ws_connect('/ws?session='+handle.id+'&role=watch')
            await watcher.send_json({'type':'auth','token':TOKEN})
            state=await watcher.receive_json();assert state['role']=='watch'
            await watcher.send_json({'type':'step','seq':1,'count':5})
            assert (await watcher.receive_json())['type']=='error'
            assert handle.messages == [(None, {'type':'_preview_fps','fps':10.})]
            handle.messages.clear()
            control=await client.ws_connect('/ws?session='+handle.id+'&role=control')
            await control.send_json({'type':'auth','token':TOKEN,'nickname':'Bob'})
            await control.receive_json()
            assert handle.messages[0][1]=={'type':'_acquire','operator':'Bob','takeover':False}
            handle.status['owner']=handle.messages[0][0]
            await control.send_json({'type':'_shutdown'})
            assert (await control.receive_json())['type']=='error'
            await control.send_json({'type':'input','seq':1,'action':[0]*12})
            await asyncio.sleep(.04)
            assert handle.messages[-1][1]['type']=='input'
            await control.close();await watcher.close()
            await asyncio.sleep(.04)
            assert any(row[1]['type']=='_release' for row in handle.messages)
    asyncio.run(scenario())


def test_roles_never_expose_connection_identity():
    handle=FakeHandle()
    own=_client_message(handle,'abc',{'type':'status','status':{'owner':'abc','step':2}})
    assert own['role']=='control' and 'owner' not in own['status']
    watch=_client_message(handle,'other',{'type':'status','status':{'owner':'abc','step':2}})
    assert watch['role']=='watch'


def test_preview_demand_tracks_fastest_viewer_and_stops_without_viewers():
    from collection.scripts.teleop_server import preview_interest
    handle=FakeHandle()
    handle.clients={'a':{'stream':'state'},'b':{'stream':'frames','preview_fps':2.}}
    preview_interest(handle)
    assert handle.messages[-1][1]==dict(type='_preview_fps',fps=2.)
    handle.clients['c']={'stream':'frames','preview_fps':10.}
    preview_interest(handle)
    assert handle.messages[-1][1]['fps']==10.
    del handle.clients['c'];preview_interest(handle)
    assert handle.messages[-1][1]['fps']==2.
    del handle.clients['b'];preview_interest(handle)
    assert handle.messages[-1][1]['fps']==0.
    preview_interest(handle)
    assert len(handle.messages)==4


def test_old_preview_cannot_restore_previous_lease():
    from collection.scripts.teleop_server import accept_status
    handle=FakeHandle()
    assert accept_status(handle,dict(status={'status_revision':5,'owner':'new'}))
    assert not accept_status(handle,dict(status={'status_revision':4,'owner':'old'}))
    assert handle.status['owner']=='new'


def test_preview_and_control_streams_are_separate():
    from collection.scripts.teleop_server import enqueue_client
    async def scenario():
        state=dict(outgoing=asyncio.Queue(),frame=None,stream='state')
        preview=dict(outgoing=asyncio.Queue(),frame=None,stream='frames')
        frame=dict(type='frame',base='jpeg',status={'status_revision':1})
        status=dict(type='status',status={'status_revision':2})
        await enqueue_client(state,frame);await enqueue_client(state,status)
        await enqueue_client(preview,frame);await enqueue_client(preview,status)
        assert state['frame'] is None and state['outgoing'].empty()
        state_frame = state['status']
        assert state_frame['type']=='status' and 'base' not in state_frame
        assert preview['frame']==frame and preview['outgoing'].empty()
    asyncio.run(scenario())


def test_handoff_request_and_denied_heartbeat_do_not_flood_worker(tmp_path):
    async def scenario():
        app=make_app(requests={'r':{'id':'r','label':'room','config':{}}},token=TOKEN,output=tmp_path)
        app.on_cleanup.clear();app.on_startup.clear()
        handle=FakeHandle();handle.status['owner']='old';app['sessions'][handle.id]=handle
        async with TestClient(TestServer(app)) as client:
            ws=await client.ws_connect('/ws?session='+handle.id+'&role=control&stream=state')
            await ws.send_json({'type':'auth','token':TOKEN,'nickname':'Alice','takeover':True})
            assert (await ws.receive_json())['role']=='watch'
            assert handle.messages[0][1]=={'type':'_acquire','operator':'Alice','takeover':True}
            await ws.send_json({'type':'heartbeat'})
            await ws.send_json({'type':'abandon','seq':1})
            error=await ws.receive_json()
            assert error['code']=='lease_lost' and len(handle.messages)==1
            handle.status['owner']=handle.messages[0][0]
            await ws.send_json({'type':'abandon','seq':2})
            await asyncio.sleep(.05)
            assert handle.messages[-1][1]['type']=='abandon'
            await ws.close()
    asyncio.run(scenario())


def test_request_loader_json_and_jsonl(tmp_path):
    path=tmp_path/'requests.json'
    path.write_text(json.dumps({'requests':[{'id':'r','label':'room','config':{'target':'F'}}]}))
    assert load_requests(path)['r']['config']=={'target':'F'}
    path.write_text('{"id":"a","target":"C"}\n{"id":"b","target":"S"}\n')
    assert set(load_requests(path))=={'a','b'}


def test_terminal_event_does_not_stop_before_worker_exit_and_reap():
    from collection.scripts.teleop_server import pump_worker
    class FinishingProcess:
        exitcode=0
        def __init__(self):self.polls=0;self.joined=False
        def is_alive(self):self.polls+=1;return self.polls<4
        def join(self,timeout):self.joined=True
    async def scenario():
        handle=FakeHandle();handle.process=FinishingProcess();handle.failure=None
        handle.events=queue.Queue();handle.frames=queue.Queue()
        handle.events.put({'type':'closed'})
        await asyncio.wait_for(pump_worker({},handle),timeout=2.)
        assert handle.process.polls>=4 and handle.process.joined
        assert handle.status['closed'] and not handle.status['control_connected']
    asyncio.run(scenario())


def test_export_receipt_never_contains_hidden_scores_or_planner_evidence():
    from collection.scripts.teleop_server import export_receipt
    receipt=export_receipt(dict(job_id='j',directory='/data/j',frames=5,success=False,
        initial_components={'F':1},quality={'collision':0},decisions=[{'kind':'stage'}],
        human_source={'mode':'unguided','branch_id':'b1','provenance':'unprompted_editable',
                      'edits':[{'scores':{'S':1}}]},archive={'status':'pending_peer'}))
    assert receipt['frames']==5 and receipt['success'] is False
    assert receipt['edit_provenance']['mode']=='unguided'
    encoded=json.dumps(receipt)
    for secret in ('initial_components','quality','decisions','scores','stage'):
        assert secret not in encoded


def test_create_and_recover_apply_identical_resource_floor(tmp_path,monkeypatch):
    import collection.scripts.teleop_server as server
    async def scenario():
        app=make_app(requests={'r':{'id':'r','label':'room','config':{'target':'C'}}},
                     token=TOKEN,output=tmp_path)
        app.on_cleanup.clear();app.on_startup.clear()
        sid='b'*32;directory=tmp_path/sid;directory.mkdir()
        (directory/'checkpoint.pkl').write_bytes(b'not-read-before-admission')
        (directory/'session.json').write_text(json.dumps({'id':sid,'status':'ready','config':{}}))
        monkeypatch.setattr(server,'available_memory_gib',lambda:0.)
        async with TestClient(TestServer(app)) as client:
            headers={'Authorization':'Bearer '+TOKEN}
            created=await client.post('/api/sessions',headers=headers,json={'nickname':'Alice','request_id':'r'})
            recovered=await client.post('/api/sessions/'+sid+'/recover',headers=headers,json={})
            assert created.status==recovered.status==503
    asyncio.run(scenario())


def test_scene_memory_reservation_includes_pending_constructors(tmp_path,monkeypatch):
    import pytest
    from aiohttp import web
    import collection.scripts.teleop_server as server
    app=make_app(requests={'r':{'id':'r','label':'room','config':{}}},
        token=TOKEN,output=tmp_path,min_free_ram_gib=26.,scene_memory_gib=8.,min_free_gib=0.)
    monkeypatch.setattr(server,'available_memory_gib',lambda:33.)
    with pytest.raises(web.HTTPServiceUnavailable) as rejection:
        server.admission_resources(app)
    assert '安全启动需 34.0' in rejection.value.text
    server.admission_resources(app,resident=True)
    monkeypatch.setattr(server,'available_memory_gib',lambda:38.)
    server.admission_resources(app)
    app['warm']['r']=SimpleNamespace(process=FakeProcess(),status={'initializing':True},warm_ready=False)
    with pytest.raises(web.HTTPServiceUnavailable) as rejection:
        server.admission_resources(app)
    assert '安全启动需 42.0' in rejection.value.text


def test_recovery_reserves_retiring_warm_slot_until_retry(tmp_path, monkeypatch):
    import pytest
    from aiohttp import web
    import collection.scripts.teleop_server as server
    async def scenario():
        app=make_app(requests={'r':{'id':'r','label':'room','config':{}}},token=TOKEN,
            output=tmp_path,max_sessions=1,min_free_gib=0.)
        app.on_cleanup.clear();app.on_startup.clear()
        monkeypatch.setattr(server,'available_memory_gib',lambda:100.)
        sid='c'*32;directory=tmp_path/sid;directory.mkdir()
        (directory/'checkpoint.pkl').write_bytes(b'not-loaded-during-admission')
        (directory/'session.json').write_text('{}')
        warm=FakeHandle();app['warm']['r']=warm
        with pytest.raises(web.HTTPServiceUnavailable):
            await server._recover_session(SimpleNamespace(app=app,match_info={'identity':sid}))
        assert sid in app['pending_recoveries']
        assert warm.messages[-1][1]['type']=='_shutdown'
        for _ in range(40):
            with pytest.raises(web.HTTPServiceUnavailable):
                await server._recover_session(SimpleNamespace(app=app,match_info={'identity':sid}))
        assert len(warm.messages)==1  # retries cannot fill an initializing worker's queue
        app['warm'].clear()  # warm worker finished before the browser's retry
        def unexpected(*args,**kwargs):raise AssertionError('preheater stole reserved slot')
        monkeypatch.setattr(server,'WorkerHandle',unexpected)
        async def one_iteration(*args,**kwargs):raise asyncio.CancelledError
        monkeypatch.setattr(server.asyncio,'sleep',one_iteration)
        with pytest.raises(asyncio.CancelledError):await server.maintain_preheat(app)
        # An abandoned restore request cannot reserve a slot forever.
        app['pending_recoveries'][sid]=0.
        with pytest.raises(AssertionError,match='preheater stole'):
            await server.maintain_preheat(app)
    asyncio.run(scenario())


def test_heartbeats_do_not_fill_worker_queue_and_match_owner():
    import multiprocessing as mp
    import time
    from collection.scripts.teleop_server import WorkerHandle, refresh_transport_lease
    h=object.__new__(WorkerHandle)
    h.pulse=mp.get_context('spawn').Array('d',[0.,0.]);h.commands=queue.Queue(maxsize=1)
    h.send('a',{'type':'pause','seq':1})
    for _ in range(200):h.send('a',{'type':'heartbeat'})
    assert h.commands.qsize()==1
    session=SimpleNamespace(owner='a',last_heartbeat=0.)
    refresh_transport_lease(session,h.pulse)
    assert time.monotonic()-session.last_heartbeat<1
    session.owner='b';session.last_heartbeat=0.
    refresh_transport_lease(session,h.pulse)
    assert session.last_heartbeat==0.


def test_slow_client_keeps_latest_status_and_reliable_receipts():
    from collection.scripts.teleop_server import enqueue_client
    async def scenario():
        c=dict(outgoing=asyncio.Queue(maxsize=2),stream='state')
        await enqueue_client(c,dict(type='exported',manifest={'job_id':'saved'}))
        for i in range(1000):await enqueue_client(c,dict(type='status',status={'status_revision':i}))
        assert c['status']['status']['status_revision']==999
        assert c['outgoing'].qsize()==1
        assert c['outgoing'].get_nowait()['type']=='exported'
    asyncio.run(scenario())


def test_close_is_durable_and_independent_of_full_input_queue(tmp_path):
    import threading
    from collection.scripts.teleop_server import request_close, accept_status
    async def scenario():
        h=FakeHandle();h.close_signal=threading.Event();h.status['owner']='controller'
        h.closing=False
        (tmp_path/h.id).mkdir()
        app={'options':{'output':str(tmp_path)}}
        await request_close(app,h,'controller')
        assert h.close_signal.is_set() and h.closing
        assert json.loads((tmp_path/h.id/'lifecycle.json').read_text())['state']=='closing'
        assert not h.messages  # no FIFO or worker command lease involved
        accept_status(h,{'status':{'step':99,'owner':'controller'}})
        assert h.status['closing'] and h.status['busy_reason']=='close'
        await request_close(app,h,'controller')  # idempotent
    asyncio.run(scenario())


def test_dead_or_closing_worker_never_accepts_control(tmp_path):
    import threading
    async def scenario():
        app=make_app(requests={'r':{'id':'r','label':'r','config':{}}},token=TOKEN,output=tmp_path)
        app.on_cleanup.clear();app.on_startup.clear()
        h=FakeHandle();app['sessions'][h.id]=h
        async with TestClient(TestServer(app)) as c:
            for alive in (True,False):
                h.closing=True;h.process=SimpleNamespace(is_alive=lambda:alive)
                ws=await c.ws_connect('/ws?session='+h.id+'&role=control')
                await ws.send_json({'type':'auth','token':TOKEN,'nickname':'Alice'})
                result=await ws.receive_json()
                assert result['type']==('closing' if alive else 'closed')
                assert result['slot_released'] is (not alive)
                assert not h.messages
                await ws.close()
    asyncio.run(scenario())


def test_pool_api_lists_pending_scenes_with_readiness(tmp_path,monkeypatch):
    import collection.scripts.teleop_server as server
    monkeypatch.setattr(server,'available_memory_gib',lambda:1000.)
    async def scenario():
        config={'target':'F','seeds':{'env_seed':1,'object_seed':2},'episode':{'episode_id':'x'}}
        app=make_app(requests={'r':{'id':'r','label':'r','config':config}},token=TOKEN,
                     output=tmp_path/'sessions',scene_pool=tmp_path/'pool.json')
        app.on_cleanup.clear();app.on_startup.clear()
        req=SimpleNamespace(app=app)
        assert json.loads((await server.requests_index(req)).text)[0]['readiness']=='cold'
        h=FakeHandle();h.warm_ready=False;app['warm']['r']=h
        assert json.loads((await server.requests_index(req)).text)[0]['readiness']=='warming'
        h.warm_ready=True
        assert json.loads((await server.requests_index(req)).text)[0]['readiness']=='ready'
        h.retiring=True
        assert json.loads((await server.requests_index(req)).text)[0]['readiness']=='ready'
        app['pool'].reserve('r','a'*32)
        app['requests']=app['pool'].pending()
        assert json.loads((await server.requests_index(req)).text)==[]
    asyncio.run(scenario())


def test_cold_catalog_claim_retires_unused_resident_before_reserving(tmp_path,monkeypatch):
    import collection.scripts.teleop_server as server
    async def scenario():
        configs={key:{'id':key,'label':key,'config':{'target':'F','seeds':{'env_seed':1,'object_seed':n},
            'episode':{'episode_id':key}}} for n,key in enumerate(('a','b','c'))}
        app=make_app(requests=configs,token=TOKEN,output=tmp_path/'sessions',
                     scene_pool=tmp_path/'pool.json')
        app.on_cleanup.clear();app.on_startup.clear()
        class Resident(FakeHandle):
            def __init__(self):
                super().__init__();self.alive=True;self.warm_ready=True
                self.process=SimpleNamespace(is_alive=lambda:self.alive)
            def send(self,owner,message):
                super().send(owner,message)
                if message['type']=='_shutdown':self.alive=False
        app['warm']={'a':Resident(),'b':Resident()}
        class Started(FakeHandle):
            def __init__(self,context,config,identity,options):
                super().__init__();self.id=identity['id'];self.identity=identity
            def start(self):pass
        # WorkerHandle starts through its process attribute.
        class Worker(Started):
            def __init__(self,*args):
                super().__init__(*args)
                self.process=SimpleNamespace(is_alive=lambda:True,start=lambda:None)
        monkeypatch.setattr(server,'WorkerHandle',Worker)
        monkeypatch.setattr(server,'admission_resources',lambda *args,**kwargs:None)
        async def idle(*args):await asyncio.sleep(3600)
        monkeypatch.setattr(server,'pump_worker',idle)
        req=SimpleNamespace(app=app,json=lambda:asyncio.sleep(0,result={'request_id':'c','nickname':'Tester','mode':'guided'}))
        result=await server.create_session(req)
        assert result.status==202
        assert len(app['warm'])==1 and 'a' not in app['warm']
        assert app['pool'].data['entries']['c']['state']=='reserved'
        assert app['pool'].data['entries']['a']['state']=='pending'
        assert len(app['sessions'])==1
        for h in app['sessions'].values():h.task.cancel()
    asyncio.run(scenario())


def test_closing_connection_keeps_transport_heartbeat(tmp_path):
    import threading
    async def scenario():
        app=make_app(requests={'r':{'id':'r','label':'r','config':{}}},token=TOKEN,output=tmp_path)
        app.on_cleanup.clear();app.on_startup.clear()
        h=FakeHandle();h.closing=False;h.close_signal=threading.Event();app['sessions'][h.id]=h
        (tmp_path/h.id).mkdir()
        async with TestClient(TestServer(app)) as c:
            ws=await c.ws_connect('/ws?session='+h.id+'&role=control&stream=state')
            await ws.send_json({'type':'auth','token':TOKEN,'nickname':'Alice'})
            await ws.receive_json();h.status['owner']=h.messages[0][0]
            await ws.send_json({'type':'close','seq':1})
            assert (await ws.receive_json())['type']=='closing'
            await ws.send_json({'type':'heartbeat'})
            assert (await ws.receive_json())['type']=='pong'
            assert h.close_signal.is_set()
            await ws.close()
    asyncio.run(scenario())


def test_simultaneous_exits_serialize_inventory_commits():
    import time
    from collection.scripts.teleop_server import pump_worker
    async def scenario():
        inside=[];completed=[]
        def finish(*args,session_id,**kwargs):
            assert not inside
            inside.append(session_id);time.sleep(.03);completed.append(inside.pop())
        handles=[]
        for key in ('first','second'):
            h=FakeHandle();h.id=key;h.process=SimpleNamespace(is_alive=lambda:False,exitcode=0,join=lambda timeout:None)
            h.failure=None;h.events=queue.Queue();h.frames=queue.Queue();handles.append(h)
        app={'pool':SimpleNamespace(finish=finish),'admission_lock':asyncio.Lock(),
             'sessions':{h.id:h for h in handles}}
        await asyncio.gather(*(pump_worker(app,h) for h in handles))
        assert set(completed)=={'first','second'}
    asyncio.run(scenario())


def test_closing_sessions_do_not_hold_a_seat():
    from collection.scripts.teleop_server import seats_in_use
    class Process:
        def __init__(self, alive): self.alive = alive
        def is_alive(self): return self.alive
    class Handle:
        def __init__(self, alive, closing): self.process, self.closing = Process(alive), closing
    app = {'sessions': {'a': Handle(True, False), 'b': Handle(True, True), 'c': Handle(False, False)}}
    assert seats_in_use(app) == 1


def test_catalog_shards_split_rooms_without_overlap():
    from collection.scripts.teleop_server import shard_catalog
    rows = [dict(id=f'r{i}-{t}', room_identity=f'{i:08x}' + 'a' * 56) for i in range(6) for t in 'FCGS']
    catalog = dict(requests=rows)
    a, b = shard_catalog(catalog, '0/2')['requests'], shard_catalog(catalog, '1/2')['requests']
    assert len(a) + len(b) == len(rows) and not {r['id'] for r in a} & {r['id'] for r in b}
    assert all(len({r['room_identity'] for r in part}) * 4 == len(part) for part in (a, b))


def test_idle_sessions_give_their_seat_back():
    from types import SimpleNamespace
    from collection.scripts.teleop_server import idle_close_due
    alive = SimpleNamespace(is_alive=lambda: True)
    options = dict(idle_release_min=10., idle_close_min=0.)
    empty = SimpleNamespace(status=dict(step=0, control_connected=False), process=alive)
    assert not idle_close_due(empty, 0., options)            # first sighting starts the clock
    assert not idle_close_due(empty, 9 * 60., options)
    assert idle_close_due(empty, 11 * 60., options)
    worked = SimpleNamespace(status=dict(step=500, control_connected=False), process=alive)
    assert not idle_close_due(worked, 0., options)
    assert not idle_close_due(worked, 10 * 3600., options)    # idle_close_min=0: recorded work is never closed
    assert idle_close_due(worked, 10 * 3600., dict(options, idle_close_min=30.))
    attended = SimpleNamespace(status=dict(step=0, control_connected=True), process=alive)
    assert not idle_close_due(attended, 0., options) and not idle_close_due(attended, 3600., options)
    attended.status['control_connected'] = False
    assert not idle_close_due(attended, 3600. + 60., options)  # clock restarts at the last controller
    closing = SimpleNamespace(status=dict(step=0, control_connected=False), process=alive, closing=True)
    assert not idle_close_due(closing, 0., options) and not idle_close_due(closing, 3600., options)


# ---- background collection ------------------------------------------------
def test_background_sessions_use_their_own_budget_not_a_human_seat():
    from collection.scripts.teleop_server import seats_in_use, is_background
    def handle(state=None, background=False, initializing=False):
        h = FakeHandle(); h.background_state = state
        h.identity = dict(h.identity, background=background); h.status = dict(h.status, initializing=initializing)
        return h
    app = {'sessions': {'human': handle(), 'run': handle('running'), 'park': handle('parked'),
                        'boot': handle(background=True, initializing=True), 'taken': handle(None, background=True)}}
    assert seats_in_use(app) == 2                    # the human one and the taken-over one
    assert is_background(app['sessions']['boot']) and not is_background(app['sessions']['taken'])


def write_session(root, sid, **fields):
    d = root / sid; d.mkdir(parents=True)
    (d / 'checkpoint.pkl').write_bytes(b'x')
    (d / 'events.jsonl').write_text(json.dumps(dict(event='action', step=41)) + '\n')
    (d / 'session.json').write_text(json.dumps(dict(id=sid, nickname='Alice', mode='guided', request_id='r', config={}, **fields)))
    return d


def test_suspended_sessions_are_listed_for_continue_or_takeover(tmp_path):
    from collection.scripts.teleop_server import scan_suspended
    write_session(tmp_path, 'a' * 32, status='suspended', step=120, homed=1, objects=4, operator='Bob',
                  background=dict(state='parked', reason='没抓到', homed=1, objects=4))
    write_session(tmp_path, 'b' * 32, status='closed')
    gone = write_session(tmp_path, 'c' * 32, status='suspended'); (gone / 'lifecycle.json').write_text('{}')
    write_session(tmp_path, 'd' * 32, status='ready', worker_pid=0)       # crashed, scene still reserved
    write_session(tmp_path, 'e' * 32, status='ready', worker_pid=0)       # crashed, scene not reserved any more
    pool = SimpleNamespace(data=dict(entries={'r': dict(state='reserved', session_id='d' * 32)}))
    rows = scan_suspended({'options': dict(output=str(tmp_path)), 'pool': pool})
    assert set(rows) == {'a' * 32, 'd' * 32}
    assert rows['a' * 32]['background']['state'] == 'parked' and rows['a' * 32]['operator'] == 'Bob'
    assert rows['d' * 32]['step'] == 41                                   # read from the event log

    async def scenario():
        app = make_app(requests={'r': {'id': 'r', 'label': 'room', 'config': {'target': 'C'}}}, token=TOKEN, output=tmp_path)
        async with TestClient(TestServer(app)) as client:
            listed = await (await client.get('/api/sessions', headers={'Authorization': 'Bearer ' + TOKEN})).json()
            row = next(r for r in listed if r['id'] == 'a' * 32)
            assert row['suspended'] and not row['alive'] and row['background']['reason'] == '没抓到'
    asyncio.run(scenario())


def test_background_pick_starts_preferred_targets_first():
    from collection.scripts.teleop_server import background_pick
    entries = {f'scene-{t}': dict(state='pending', family=t, config=dict(target=t, seeds=dict(env_seed=i)))
               for i, t in enumerate('CSGF')}
    entries['done'] = dict(state='consumed', family='C', config=dict(target='C', seeds=dict(env_seed=0)))
    pool = SimpleNamespace(data=dict(entries=entries), pending=lambda: {k: v for k, v in entries.items() if v['state'] == 'pending'})
    app = {'pool': pool, 'warm': {}, 'preheat_failed': set(), 'options': dict(background_prefer=('F',))}
    assert background_pick(app) == 'scene-F'          # before the C scene whose layout already has a success
    app['options']['background_prefer'] = ()
    assert background_pick(app) == 'scene-C'


def test_background_pick_leaves_tried_and_preheated_scenes_to_people():
    from collection.scripts.teleop_server import background_pick
    def entry(state, seeds, family='f', attempts=0):
        return dict(state=state, family=family, config=dict(seeds=dict(env_seed=seeds)), background_attempts=attempts)
    entries = {'tried': entry('pending', 1, attempts=1), 'warm': entry('pending', 2),
               'fresh': entry('pending', 3), 'sibling': entry('pending', 4), 'done': entry('consumed', 4)}
    pool = SimpleNamespace(data=dict(entries=entries), pending=lambda: {k: v for k, v in entries.items() if v['state'] == 'pending'})
    app = {'pool': pool, 'warm': {'warm': object()}, 'preheat_failed': set()}
    assert background_pick(app) == 'sibling'          # its layout already has a collected target
    entries['sibling']['state'] = 'reserved'
    assert background_pick(app) == 'fresh'
    entries['fresh']['state'] = 'reserved'
    assert background_pick(app) is None


def test_background_round_yields_memory_and_bounds_parked_scenes(monkeypatch):
    import collection.scripts.teleop_server as server
    def handle(state, created, parked_at=0.):
        h = FakeHandle(); h.background_state = state; h.created_at = created
        h.status = dict(h.status, background=dict(state=state, parked_at=parked_at)); return h
    options = dict(min_free_ram_gib=20., scene_memory_gib=8., max_background=2, max_parked=1, background_reserve_gib=16.)
    sessions = {'p1': handle('parked', 1, 10.), 'p2': handle('parked', 2, 5.), 'r1': handle('running', 3)}
    app = {'options': options, 'sessions': sessions, 'suspended': {}, 'pool': None, 'warm': {}}
    monkeypatch.setattr(server, 'available_memory_gib', lambda: 100.)
    asyncio.run(server.background_round(app))
    assert [m['type'] for _, m in sessions['p2'].messages] == ['_suspend']     # oldest parked goes to disk
    assert not sessions['p1'].messages
    monkeypatch.setattr(server, 'available_memory_gib', lambda: 10.)          # people need the memory
    asyncio.run(server.background_round(app))
    assert [m['type'] for _, m in sessions['p1'].messages] == ['_suspend']


def test_suspended_worker_exit_keeps_its_scene_and_lists_it(tmp_path):
    from collection.scripts.teleop_server import pump_worker
    sid = 'a' * 32
    write_session(tmp_path, sid, status='suspended', step=7)
    finished = []
    async def scenario():
        h = FakeHandle(); h.id = sid; h.failure = None
        h.process = SimpleNamespace(is_alive=lambda: False, exitcode=0, join=lambda timeout: None)
        h.events = queue.Queue(); h.frames = queue.Queue(); h.events.put({'type': 'suspended'})
        app = {'pool': SimpleNamespace(finish=lambda *a, **k: finished.append(a)), 'admission_lock': asyncio.Lock(),
               'sessions': {sid: h}, 'suspended': {}, 'options': dict(output=str(tmp_path))}
        await asyncio.wait_for(pump_worker(app, h), timeout=2.)
        assert not finished and sid not in app['sessions'] and app['suspended'][sid]['step'] == 7
    asyncio.run(scenario())


def test_idle_sessions_with_work_are_saved_to_disk_not_closed():
    from collection.scripts.teleop_server import idle_suspend_due
    alive = SimpleNamespace(is_alive=lambda: True)
    options = dict(idle_suspend_min=30.)
    def handle(step, connected=False, **extra):
        h = SimpleNamespace(status=dict(step=step, control_connected=connected), process=alive, identity={}, last_attended=0.)
        h.__dict__.update(extra); return h
    assert not idle_suspend_due(handle(500), 29 * 60., options)
    assert idle_suspend_due(handle(500), 31 * 60., options)
    assert not idle_suspend_due(handle(0), 3600., options)                     # empty sessions are released instead
    assert not idle_suspend_due(handle(500, connected=True), 3600., options)
    assert not idle_suspend_due(handle(500, background_state='parked'), 3600., options)
    assert not idle_suspend_due(handle(500, suspending=True), 3600., options)
    assert not idle_suspend_due(handle(500), 3600., dict(idle_suspend_min=0.))


def test_claim_next_gives_the_scene_closest_to_completion(tmp_path, monkeypatch):
    import collection.scripts.teleop_server as server
    output = tmp_path / 'sessions'
    saved = 'a' * 32
    write_session(output, saved, status='suspended', step=900, homed=3, objects=4,
                  background=dict(state='parked', reason='没抓到', homed=3, objects=4, parked_at=5.))
    write_session(output, 'b' * 32, status='suspended', step=50, homed=3, objects=4)   # a person's own saved session

    class Worker(FakeHandle):
        def __init__(self, context, config, identity, options):
            super().__init__(); self.id = identity['id']; self.identity = identity
            self.process = SimpleNamespace(is_alive=lambda: True, start=lambda: None)
    monkeypatch.setattr(server, 'WorkerHandle', Worker)
    monkeypatch.setattr(server, 'admission_resources', lambda *args, **kwargs: None)
    async def idle(*args): await asyncio.sleep(3600)
    monkeypatch.setattr(server, 'pump_worker', idle)

    async def scenario():
        configs = {key: {'id': key, 'label': key, 'config': {'target': 'F', 'seeds': {'env_seed': 1, 'object_seed': n},
                   'episode': {'episode_id': key}}} for n, key in enumerate(('fresh1', 'fresh2'))}
        app = make_app(requests=configs, token=TOKEN, output=output, scene_pool=tmp_path / 'pool.json', max_sessions=6)
        app.on_cleanup.clear(); app.on_startup.clear()
        parked = FakeHandle(); parked.id = 'c' * 32; parked.background_state = 'parked'
        parked.identity = dict(parked.identity, id=parked.id, request_id='r9')
        parked.status = dict(parked.status, background=dict(state='parked', homed=2, objects=4, parked_at=1.))
        done = FakeHandle(); done.id = 'd' * 32; done.background_state = None             # background success: closed
        done.status = dict(done.status, closed=True, background=dict(state='done', homed=4, objects=4))
        app['sessions'] = {parked.id: parked, done.id: done}
        def claim(mode='guided', nickname='Tester'):
            body = {'nickname': nickname, 'mode': mode}
            return server.claim_next(SimpleNamespace(app=app, json=lambda: asyncio.sleep(0, result=body)))
        first = json.loads((await claim()).text)
        assert first['kind'] == 'resume' and first['id'] == saved and first['homed'] == 3     # 3/4 on disk
        assert saved in app['sessions'] and saved not in app['suspended']
        second = json.loads((await claim()).text)
        assert second['kind'] == 'takeover' and second['id'] == parked.id                      # 2/4 in memory
        third = json.loads((await claim(nickname='Other')).text)                               # held for Tester, not for others
        assert third['kind'] == 'scene' and app['pool'].data['entries'][third['request_id']]['state'] == 'reserved'
        app['claim_holds'].clear()
        fourth = json.loads((await claim('unguided')).text)                                    # background scenes are guided
        assert fourth['kind'] == 'scene'
        for h in app['sessions'].values():
            if h.task: h.task.cancel()
    asyncio.run(scenario())


# ---- preloading the next claim ---------------------------------------------
def test_preload_keeps_the_next_claim_loaded_without_taking_a_seat(tmp_path, monkeypatch):
    import collection.scripts.teleop_server as server
    output = tmp_path / 'sessions'
    best, other = 'a' * 32, 'b' * 32
    write_session(output, best, status='suspended', step=900, homed=3, objects=4,
                  background=dict(state='parked', reason='没抓到', homed=3, objects=4, parked_at=5.))
    write_session(output, other, status='suspended', step=300, homed=1, objects=4,
                  background=dict(state='parked', reason='被挡住', homed=1, objects=4, parked_at=2.))

    class Worker(FakeHandle):
        def __init__(self, context, config, identity, options):
            super().__init__(); self.id = identity['id']; self.identity = identity
            self.status = dict(self.status, initializing=True)
            self.process = SimpleNamespace(is_alive=lambda: True, start=lambda: None)
    monkeypatch.setattr(server, 'WorkerHandle', Worker)
    monkeypatch.setattr(server, 'admission_resources', lambda *args, **kwargs: None)
    memory = [100.]
    monkeypatch.setattr(server, 'available_memory_gib', lambda: memory[0])
    async def idle(*args): await asyncio.sleep(3600)
    monkeypatch.setattr(server, 'pump_worker', idle)

    async def scenario():
        app = make_app(requests={}, token=TOKEN, output=output, scene_pool=tmp_path / 'pool.json', max_sessions=1,
                       min_free_ram_gib=20., scene_memory_gib=8., background_reserve_gib=16., preload_claims=1)
        app.on_cleanup.clear(); app.on_startup.clear()
        memory[0] = 40.                                       # below the background's reserve: wait
        assert server.preload_round(app) is None and best in app['suspended']
        memory[0] = 100.
        loading = server.preload_round(app)
        assert loading.id == best and loading.identity['preload'] and not loading.identity['background']
        assert server.preload_round(app) is None              # one load at a time
        assert server.seats_in_use(app) == 0                  # loading for a claim is not a person's seat
        assert server.claim_candidates(app, 'guided')[0]['kind'] == 'loading'
        body = {'nickname': 'Tester', 'mode': 'guided'}
        claim = lambda: server.claim_next(SimpleNamespace(app=app, json=lambda: asyncio.sleep(0, result=body)))
        first = json.loads((await claim()).text)
        assert first['kind'] == 'resume' and first['id'] == best and first['homed'] == 3
        assert not loading.identity['preload'] and server.seats_in_use(app) == 1     # now it is Tester's seat
        # The next one loads ahead too; when ready it is an instant takeover.
        app['sessions'].pop(best)
        ready = server.preload_round(app)
        assert ready.id == other
        ready.status = dict(ready.status, initializing=False, background=dict(state='parked', homed=1, objects=4))
        ready.background_state = 'parked'
        second = json.loads((await claim()).text)
        assert second['kind'] == 'takeover' and second['id'] == other and not ready.identity['preload']
        for h in app['sessions'].values():
            if h.task: h.task.cancel()
    asyncio.run(scenario())


def test_parked_limit_never_sends_the_next_claim_back_to_disk(monkeypatch):
    import collection.scripts.teleop_server as server
    def handle(sid, homed, parked_at):
        h = FakeHandle(); h.id = sid; h.background_state = 'parked'; h.created_at = 0.
        h.status = dict(h.status, background=dict(state='parked', homed=homed, objects=4, parked_at=parked_at)); return h
    sessions = {s: handle(s, homed, at) for s, homed, at in (('next', 3, 1.), ('p1', 1, 10.), ('p2', 1, 5.))}
    options = dict(min_free_ram_gib=20., scene_memory_gib=8., max_background=2, max_parked=1,
                   background_reserve_gib=16., preload_claims=1)
    app = {'options': options, 'sessions': sessions, 'suspended': {}, 'pool': None, 'warm': {},
           'requests': {}, 'preheat_failed': set(), 'claim_holds': {}}
    monkeypatch.setattr(server, 'available_memory_gib', lambda: 100.)
    asyncio.run(server.background_round(app))
    assert [m['type'] for _, m in sessions['p2'].messages] == ['_suspend']     # oldest of the others
    assert not sessions['next'].messages


def test_a_page_that_left_while_loading_does_not_take_the_session_over():
    from collection.scripts.teleop_server import drain_commands
    q = queue.Queue()
    for owner, kind in (('gone', '_acquire'), ('gone', '_release'), ('page', '_acquire'), ('page', 'heartbeat')):
        q.put(dict(owner=owner, message=dict(type=kind)))
    kept = [(p['owner'], p['message']['type']) for p in drain_commands(q, None)]
    assert kept == [('page', '_acquire'), ('page', 'heartbeat')]
    # The holder's own release is always applied.
    q.put(dict(owner='page', message=dict(type='_release')))
    assert [p['owner'] for p in drain_commands(q, 'page')] == ['page']


def test_claim_next_gives_the_holder_back_the_scene_still_loading_for_them(tmp_path, monkeypatch):
    import collection.scripts.teleop_server as server
    output = tmp_path / 'sessions'
    best, other = 'a' * 32, 'b' * 32
    write_session(output, best, status='suspended', step=900, homed=3, objects=4,
                  background=dict(state='parked', homed=3, objects=4, parked_at=5.))
    write_session(output, other, status='suspended', step=300, homed=1, objects=4,
                  background=dict(state='parked', homed=1, objects=4, parked_at=2.))

    class Worker(FakeHandle):
        def __init__(self, context, config, identity, options):
            super().__init__(); self.id = identity['id']; self.identity = identity
            self.status = dict(self.status, initializing=True)
            self.process = SimpleNamespace(is_alive=lambda: True, start=lambda: None)
    monkeypatch.setattr(server, 'WorkerHandle', Worker)
    monkeypatch.setattr(server, 'admission_resources', lambda *args, **kwargs: None)
    async def idle(*args): await asyncio.sleep(3600)
    monkeypatch.setattr(server, 'pump_worker', idle)

    async def scenario():
        app = make_app(requests={}, token=TOKEN, output=output, scene_pool=tmp_path / 'pool.json', max_sessions=4)
        app.on_cleanup.clear(); app.on_startup.clear()
        def claim(nickname):
            body = {'nickname': nickname, 'mode': 'guided'}
            return server.claim_next(SimpleNamespace(app=app, json=lambda: asyncio.sleep(0, result=body)))
        first = json.loads((await claim('Tester')).text)
        assert first['kind'] == 'resume' and first['id'] == best
        again = json.loads((await claim('Tester')).text)      # back in the lobby while it loads
        assert again['id'] == best and again['kind'] == 'resume'
        someone = json.loads((await claim('Other')).text)     # held: another person gets the next one
        assert someone['id'] == other
        for h in app['sessions'].values():
            if h.task: h.task.cancel()
    asyncio.run(scenario())



def test_background_workers_dying_at_start_pause_new_starts_and_leave_scenes_untried(monkeypatch):
    import time as _time
    import collection.scripts.teleop_server as server
    saved = []
    entries = {'r1': dict(state='pending', background_attempts=1), 'r2': dict(state='pending', background_attempts=2)}
    pool = SimpleNamespace(data=dict(entries=entries), save=lambda: saved.append(1))
    app = {'pool': pool}
    def dead(rid, age, failure='Worker exited with code -15; saved evidence retained', background=True):
        h = FakeHandle(); h.id = rid * 16; h.failure = failure; h.created_at = _time.monotonic() - age
        h.identity = dict(request_id=rid, background=background); return h
    server.note_background_start_death(app, dead('r1', 20))
    server.note_background_start_death(app, dead('r2', 30))
    assert 'background_attempts' not in entries['r1'] and entries['r2']['background_attempts'] == 1   # untried again
    assert len(app['background_start_deaths']) == 2 and saved
    server.note_background_start_death(app, dead('r1', 900))                     # ran for a while: a real attempt
    server.note_background_start_death(app, dead('r1', 10, failure=None))       # a clean exit
    server.note_background_start_death(app, dead('r1', 10, background=False))   # a person's session
    assert len(app['background_start_deaths']) == 2
    # two recent deaths: background_round starts nothing although a slot and memory are free
    started = []
    monkeypatch.setattr(server, 'available_memory_gib', lambda: 200.)
    monkeypatch.setattr(server, 'background_pick', lambda app: started.append('pick') or 'r3')
    monkeypatch.setattr(server, 'start_background_session', lambda app, rid: started.append(rid))
    monkeypatch.setattr(server, 'preload_targets', lambda app: set())
    app.update(options=dict(min_free_ram_gib=20., scene_memory_gib=8., max_background=4, max_parked=4,
                            background_reserve_gib=16.), sessions={}, suspended={}, warm={})
    asyncio.run(server.background_round(app))
    assert not started
    app['background_start_deaths'] = [_time.monotonic() - 700., _time.monotonic() - 650.]   # older than the window
    asyncio.run(server.background_round(app))
    assert started == ['pick', 'r3']


def test_user_rss_counts_this_account_including_this_process():
    import os
    from collection.scripts.teleop_server import user_rss_gib
    import psutil
    mine = psutil.Process(os.getpid()).memory_info().rss / 1024**3
    assert user_rss_gib() >= mine > 0


def test_user_budget_holds_background_starts_and_gives_memory_back(monkeypatch):
    import collection.scripts.teleop_server as server
    def handle(state, created, parked_at=0.):
        h = FakeHandle(); h.id = state + str(created); h.background_state = state; h.created_at = created
        h.status = dict(h.status, background=dict(state=state, parked_at=parked_at)); return h
    started = []
    monkeypatch.setattr(server, 'available_memory_gib', lambda: 200.)            # the machine has plenty
    monkeypatch.setattr(server, 'background_pick', lambda app: 'r9')
    monkeypatch.setattr(server, 'start_background_session', lambda app, rid: started.append(rid))
    options = dict(min_free_ram_gib=20., scene_memory_gib=8., max_background=4, max_parked=4,
                   background_reserve_gib=16., user_rss_budget_gib=85.)
    sessions = {'p': handle('parked', 1, 10.), 'q': handle('parked', 2, 5.), 'r': handle('running', 3),
                's': handle('running', 4)}
    app = {'options': options, 'sessions': sessions, 'suspended': {}, 'pool': object(), 'warm': {}}
    used = {'gib': 60.}
    monkeypatch.setattr(server, 'user_rss_gib', lambda: used['gib'])
    asyncio.run(server.background_round(app))
    assert started == ['r9'] and not any(h.messages for h in sessions.values())   # 25 GiB room: starts
    used['gib'] = 75.                                                            # 10 GiB room < 2 scenes: waits
    asyncio.run(server.background_round(app))
    assert started == ['r9'] and not any(h.messages for h in sessions.values())
    used['gib'] = 91.                                       # over budget + slack: the oldest parked is saved
    asyncio.run(server.background_round(app))
    assert [m['type'] for _, m in sessions['q'].messages] == ['_suspend'] and started == ['r9']
    asyncio.run(server.background_round(app))                                    # one per 30 s
    assert not sessions['p'].messages
    for h in ('p', 'q'):
        sessions[h].background_state = None; sessions[h].status['background'] = None
    app['background_yield_at'] = 0.
    asyncio.run(server.background_round(app))                                    # no parked: newest running
    assert [m['type'] for _, m in sessions['s'].messages] == ['_suspend'] and not sessions['r'].messages
    options['user_rss_budget_gib'] = 0.                                          # off: no account limit
    used['gib'] = 500.
    asyncio.run(server.background_round(app))
    assert started == ['r9', 'r9']


def test_user_budget_gives_people_memory_from_the_background_not_preheating(tmp_path, monkeypatch):
    import pytest
    from aiohttp import web
    import collection.scripts.teleop_server as server
    app = make_app(requests={'r': {'id': 'r', 'label': 'room', 'config': {}}}, token=TOKEN, output=tmp_path,
                   min_free_ram_gib=26., scene_memory_gib=8., min_free_gib=0., user_rss_budget_gib=85.)
    monkeypatch.setattr(server, 'available_memory_gib', lambda: 200.)
    used = {'gib': 70.}
    monkeypatch.setattr(server, 'user_rss_gib', lambda: used['gib'])
    server.admission_resources(app)                                              # 15 GiB room: a scene fits
    used['gib'] = 80.
    parked = FakeHandle(); parked.id = 'p' * 32; parked.background_state = 'parked'; parked.created_at = 1.
    parked.status = dict(parked.status, background=dict(state='parked', parked_at=3.))
    app['sessions'][parked.id] = parked
    with pytest.raises(web.HTTPServiceUnavailable) as rejection:                 # preheating never evicts
        server.admission_resources(app, for_person=False)
    assert not parked.messages and '暂时不能再开场景' in rejection.value.text
    with pytest.raises(web.HTTPServiceUnavailable) as rejection:                 # a person: the parked one saves
        server.admission_resources(app)
    assert [m['type'] for _, m in parked.messages] == ['_suspend'] and '请约 30 秒后重试' in rejection.value.text
    with pytest.raises(web.HTTPServiceUnavailable):                              # its save counts: no second one
        server.admission_resources(app)
    assert len(parked.messages) == 1
    server.admission_resources(app, resident=True)                               # already in memory: admitted
