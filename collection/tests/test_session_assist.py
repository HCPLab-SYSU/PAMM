"""Session-level contract of autopilot segments (no simulator)."""
import numpy as np
import pytest

import pamm.assist as assist_module
from pamm.interactive_session import InteractiveSession
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_interactive_session import FakeEnv  # noqa: E402


class KeyboardEnv(FakeEnv):
    def keyboard_action(self, requested):
        return np.asarray(requested, np.float32)


class ScriptedAssist:
    kind = 'grasp'

    def __init__(self, env, params):
        self.steps, self.outcome, self.phase, self.grip = 0, None, 'run', 1.
        self.limit = int(params.get('steps', 3))

    def step(self):
        if self.steps >= self.limit:
            self.outcome = 'grasped'
            return None
        self.steps += 1
        action = np.zeros(12, np.float32)
        action[0] = .1
        action[6] = self.grip
        return action

    def describe(self):
        return dict(kind=self.kind, phase=self.phase, steps=self.steps, outcome=self.outcome, detail={})


@pytest.fixture
def core(tmp_path, monkeypatch):
    monkeypatch.setattr(assist_module, 'create', lambda env, kind, params=None: ScriptedAssist(env, params or {}))
    session = InteractiveSession(KeyboardEnv(), tmp_path, clock=lambda: 100.)
    session.acquire('a')
    return session


def command(core, message_type, **fields):
    return core.command('a', dict(type=message_type, seq=core.last_seq + 1, **fields))


def test_assist_steps_are_recorded_with_source_and_end_paused(core):
    command(core, 'assist', kind='grasp', params=dict(steps=3))
    assert core.paused is False
    for _ in range(3):
        assert core.tick()
    assert core.tick() is False                     # assist finished: no extra physics
    assert core.paused and core.pause_reason == 'assist_done'
    assert core.last_assist['outcome'] == 'grasped'
    assert core.branch.sources == {0: 'assist_grasp', 1: 'assist_grasp', 2: 'assist_grasp'}
    assert core.action[6] == 1.                     # the grasp is kept for manual control
    assert [e['event'] for e in core.audit].count('action') == 3


def test_motion_input_takes_over_but_key_release_does_not(core):
    command(core, 'assist', kind='grasp', params=dict(steps=50))
    assert core.tick()
    command(core, 'input', action=[0.] * 6 + [-1.] + [0.] * 5, control_profile='keyboard_hold_v1')
    assert core.assist is not None                  # same gripper, no motion: ignored
    moving = [.3] + [0.] * 5 + [-1.] + [0.] * 5
    command(core, 'input', action=moving, control_profile='keyboard_hold_v1')
    assert core.assist is None and core.last_assist['outcome'] == 'operator_takeover'
    assert core.tick()
    assert core.branch.sources.get(1) is None       # human step after the takeover


def test_pause_and_seek_interrupt_assist(core):
    command(core, 'assist', kind='grasp', params=dict(steps=50))
    assert core.tick() and core.tick()
    command(core, 'pause')
    assert core.assist is None and core.last_assist['outcome'].startswith('interrupted')
    command(core, 'seek', step=1)
    assert core.step_number == 1
    command(core, 'assist', kind='grasp', params=dict(steps=2))
    assert core.tick()
    assert core.branch_id != 'b0000' and core.branch.sources == {0: 'assist_grasp', 1: 'assist_grasp'}


def test_recommendation_follows_request_and_distance(monkeypatch):
    import types
    import pamm.assist as A
    monkeypatch.setattr(A, 'tucked', lambda env: True)       # arm already in the travel pose
    env = types.SimpleNamespace(_request=('place', 'o1'), _terminated=False, _truncated=False,
                                observer=types.SimpleNamespace(held=None),
                                ctrl=types.SimpleNamespace(obj_pos=lambda body: np.zeros(3)),
                                interaction_context=lambda: {},
                                states={'o1': {'pos': [2., 0., .9]}})
    assert A.recommend(env)['name'] == 'nav'
    env.states['o1']['pos'] = [.6, 0., .9]
    assert A.recommend(env)['name'] == 'grasp'
    env.states['o1']['pos'] = [.78, 0., .9]                 # beyond the grasp limit
    assert A.recommend(env)['name'] == 'nav'
    env.interaction_context = lambda: {'stand': [0., 0.]}   # ...but already at the planned stand
    rec = A.recommend(env)
    assert rec['name'] == 'grasp' and rec['params']['object'] == 'o1'
    assert abs(rec['params']['base_toward'] - (.78 - (A.MAX_REACH - A.CLOSE_IN_MARGIN))) < 1e-6
    env.interaction_context = lambda: {}
    env.states['o1']['pos'] = [.6, 0., .9]
    env.observer.held = 'o1'
    env.env = types.SimpleNamespace(sim=types.SimpleNamespace(data=types.SimpleNamespace(get_site_xpos=lambda site: np.zeros(3))))
    monkeypatch.setattr(A, 'home_hand_target', lambda env, name, **kw: (np.array([3., 0.]), {}))
    assert A.recommend(env)['name'] == 'nav'
    monkeypatch.setattr(A, 'home_hand_target', lambda env, name, **kw: (np.array([.5, 0.]), {}))
    rec = A.recommend(env)
    assert rec['name'] == 'home' and rec['params'] == {'align': 'home'}
    env._request = None
    assert A.recommend(env) is None
    # A stage without a planner target and without an automatic spot: skip it and replan.
    env._request, env.observer.held = ('stage', 'o1'), None
    rec = A.recommend(env)
    assert rec['name'] == 'replan' and rec['kind'] is None and rec['replan'] and '暂存' in rec['label']
    assert A.stage_target(env, 'o1') == (None, None)
    env.interaction_context = lambda: {'stage': {'target': [.5, .1]}}
    assert A.recommend(env)['name'] == 'grasp'


def test_navigation_is_preceded_by_its_own_tuck_step(monkeypatch):
    import types
    import pamm.assist as A
    env = types.SimpleNamespace(_request=('place', 'o1'), _terminated=False, _truncated=False,
                                observer=types.SimpleNamespace(held='o1'),
                                ctrl=types.SimpleNamespace(obj_pos=lambda body: np.zeros(3)),
                                interaction_context=lambda: {}, states={'o1': {'pos': [.6, 0., .9]}},
                                env=types.SimpleNamespace(sim=types.SimpleNamespace(data=types.SimpleNamespace(
                                    get_site_xpos=lambda site: np.zeros(3)))))
    monkeypatch.setattr(A, 'home_hand_target', lambda env, name, **kw: (np.array([3., 0.]), {}))
    monkeypatch.setattr(A, 'tucked', lambda env: False)
    rec = A.recommend(env)
    assert rec['name'] == 'tuck' and rec['kind'] == 'tuck' and rec['key'] == 'u' and '导航' in rec['reason']
    monkeypatch.setattr(A, 'tucked', lambda env: True)
    assert A.recommend(env)['name'] == 'nav'
    monkeypatch.setattr(A, 'tucked', lambda env: False)
    monkeypatch.setattr(A, 'home_hand_target', lambda env, name, **kw: (np.array([.5, 0.]), {}))
    assert A.recommend(env)['name'] == 'home'                 # in reach: no tuck before placing
    env.observer.held = None
    assert A.recommend(env)['name'] == 'grasp'                # nor before a grasp


class KindAssist(ScriptedAssist):
    """Scripted assist whose kind/outcome come from the request."""
    def __init__(self, env, params, kind='nav'):
        super().__init__(env, params)
        self.kind, self.final = kind, params.get('final')

    def step(self):
        request = super().step()
        if request is None and self.final:
            self.outcome = self.final
        return request


def chain_core(tmp_path, monkeypatch, plan):
    """plan: list of recommendations returned one after another (None = no recommendation)."""
    made = []

    def create(env, kind, params=None):
        params = dict(params or {})
        made.append(kind)
        return KindAssist(env, params, kind)
    monkeypatch.setattr(assist_module, 'create', create)
    session = InteractiveSession(KeyboardEnv(), tmp_path, clock=lambda: 100.)
    queue = list(plan)
    session._recommendation = lambda: queue[0] if queue else None
    session.acquire('a')
    return session, queue, made


def test_successful_assist_chains_into_the_recommended_next_one(tmp_path, monkeypatch):
    core, queue, made = chain_core(tmp_path, monkeypatch, [dict(kind='grasp', params=dict(steps=2))])
    command(core, 'assist', kind='nav', params=dict(steps=2))
    assert core.tick() and core.tick()
    assert core.tick() is False                     # nav arrived -> grasp started, no pause in between
    assert core.assist is not None and core.assist.kind == 'grasp' and not core.paused
    queue.clear()
    assert core.tick() and core.tick()
    assert core.tick() is False and core.paused and core.pause_reason == 'assist_done'
    starts = [e for e in core.audit if e['event'] == 'assist_start']
    assert [e.get('chained', False) for e in starts] == [False, True]
    assert made == ['nav', 'grasp']
    assert core.status()['auto_chain'] is True


def test_grasp_tuck_and_drive_chain_as_separate_steps(tmp_path, monkeypatch):
    core, queue, made = chain_core(tmp_path, monkeypatch, [dict(kind='tuck', params=dict(steps=1, final='tucked'))])
    command(core, 'assist', kind='grasp', params=dict(steps=1))
    core.tick(); core.tick()                        # grasped -> tuck chained
    assert made == ['grasp', 'tuck'] and not core.paused
    queue[:] = [dict(kind='nav', params=dict(steps=1))]
    core.tick(); core.tick()                        # tucked -> nav chained
    assert made == ['grasp', 'tuck', 'nav'] and not core.paused
    ends = [e for e in core.audit if e['event'] == 'assist_end']
    assert [e['kind'] for e in ends] == ['grasp', 'tuck'] and ends[-1]['outcome'] == 'tucked'


def test_chain_stops_on_failure_same_kind_or_when_disabled(tmp_path, monkeypatch):
    core, queue, made = chain_core(tmp_path, monkeypatch, [dict(kind='nav', params={})])
    command(core, 'assist', kind='nav', params=dict(steps=1))
    core.tick(); core.tick()
    assert core.paused and made == ['nav']          # nav after nav would loop on the spot
    queue[:] = [dict(kind='place', params={})]
    command(core, 'assist', kind='grasp', params=dict(steps=1, final='missed'))
    core.tick(); core.tick()
    assert core.paused and core.last_assist['outcome'] == 'missed' and made == ['nav', 'grasp']
    command(core, 'auto_chain', enabled=False)
    assert core.auto_chain is False and core.audit[-1]['event'] == 'auto_chain'
    command(core, 'assist', kind='nav', params=dict(steps=1))
    core.tick(); core.tick()
    assert core.paused and made == ['nav', 'grasp', 'nav']


def test_chain_stops_when_the_same_step_comes_back_without_progress(tmp_path, monkeypatch):
    # stage drop that does not count: place -> grasp -> place ... on the same request
    core, queue, made = chain_core(tmp_path, monkeypatch, [dict(kind='place', params=dict(steps=1, align='stage'))])
    core.env._request = ('stage', 'o1')
    command(core, 'assist', kind='grasp', params=dict(steps=1))
    core.tick(); core.tick()                        # grasp done -> place chained
    assert made == ['grasp', 'place'] and not core.paused
    queue[:] = [dict(kind='grasp', params=dict(steps=1))]
    core.tick(); core.tick()                        # place done -> grasp again: same request, same grip
    assert made == ['grasp', 'place'] and core.paused and core.pause_reason == 'chain_repeat'
    assert core.audit[-2]['event'] == 'chain_stopped' or any(e['event'] == 'chain_stopped' for e in core.audit)


class ContextEnv(KeyboardEnv):
    _request = ('place', 'o1')

    def interaction_context(self):
        return {}


def handover_core(tmp_path, monkeypatch, recs):
    made = []

    def create(env, kind, params=None):
        params = dict(params or {})
        made.append(kind)
        return KindAssist(env, params, kind)
    monkeypatch.setattr(assist_module, 'create', create)
    monkeypatch.setattr(assist_module, 'recommend', lambda env: dict(recs[0], name=recs[0]['kind'], label='x', object='o1'))
    session = InteractiveSession(ContextEnv(), tmp_path, clock=lambda: 100.)
    session.acquire('a')
    return session, made


def test_same_step_failing_twice_is_handed_to_the_operator(tmp_path, monkeypatch):
    core, made = handover_core(tmp_path, monkeypatch, [dict(kind='grasp', params=dict(steps=1, final='missed'))])
    command(core, 'assist', kind='grasp', params=dict(steps=1, final='missed'))
    core.tick(); core.tick()
    assert core._recommendation()['kind'] == 'grasp'          # one miss: still offered
    command(core, 'assist', kind='grasp', params=dict(steps=1, final='missed'))
    core.tick(); core.tick()
    rec = core._recommendation()
    assert rec['kind'] is None and rec['name'] == 'manual' and '没抓到' in rec['reason']
    assert any(e['event'] == 'manual_handover' for e in core.audit)
    command(core, 'pause')
    command(core, 'seek', step=1)                             # a rewind is a fresh attempt
    assert core._recommendation()['kind'] == 'grasp'


def test_chain_repeat_hands_the_step_to_the_operator(tmp_path, monkeypatch):
    core, made = handover_core(tmp_path, monkeypatch, [dict(kind='place', params=dict(steps=1, align='stage'))])
    core.env._request = ('stage', 'o1')
    recs = [dict(kind='place', params=dict(steps=1, align='stage'))]
    monkeypatch.setattr(assist_module, 'recommend', lambda env: dict(recs[0], name='x', label='x', object='o1'))
    command(core, 'assist', kind='grasp', params=dict(steps=1))
    core.tick(); core.tick()                                  # grasp -> place chained
    recs[0] = dict(kind='grasp', params=dict(steps=1))
    core.tick(); core.tick()                                  # place -> grasp again: repeat
    assert core.paused and core.pause_reason == 'chain_repeat'
    rec = core._recommendation()
    assert rec['kind'] is None and '没有进展' in rec['reason']


# ---- background driver -------------------------------------------------
from pamm.interactive_session import BACKGROUND_OWNER


class HomeEnv(ContextEnv):
    """Reports object o1 at home after the given step, and success when asked."""
    home_at = None

    def __init__(self):
        super().__init__()
        self.states = {'o1': dict(home=False), 'o2': dict(home=False)}

    def step(self, action):
        result = super().step(action)
        info = {}
        if self.home_at is not None and len(self.actions) == self.home_at:
            self.states['o1']['home'] = True
            info = dict(physical_events=[dict(kind='home', obj='o1', step=len(self.actions))])
        return result[0], result[1], result[2], result[3], info


def bg_core(tmp_path, monkeypatch, recs, env=None):
    def create(env, kind, params=None):
        return KindAssist(env, dict(params or {}), kind)
    monkeypatch.setattr(assist_module, 'create', create)
    monkeypatch.setattr(assist_module, 'recommend',
                        lambda env: dict(recs[0], name=recs[0].get('kind'), label=recs[0].get('label', 'x'), object='o1') if recs else None)
    session = InteractiveSession(env or HomeEnv(), tmp_path, clock=lambda: 100.)
    return session


def drive(core, limit=50):
    """Worker loop stand-in: driver decision, then one tick."""
    for _ in range(limit):
        result = core.background_step()
        if result:
            return result
        core.tick()
    return None


def test_background_drives_until_an_assist_fails_then_parks(tmp_path, monkeypatch):
    recs = [dict(kind='nav', params=dict(steps=2))]
    core = bg_core(tmp_path, monkeypatch, recs)
    core.start_background(by='调度')
    assert core.owner == BACKGROUND_OWNER and core.background['state'] == 'running'
    assert core.background_step() is None and core.assist.kind == 'nav'     # driver started the recommendation
    core.tick(); core.tick()
    recs[0] = dict(kind='grasp', params=dict(steps=1, final='missed'))
    assert drive(core) == 'assist_failed'
    assert core.owner is None and core.background['state'] == 'parked'
    assert '没抓到' in core.background['reason'] and core.paused
    events = [e['event'] for e in core.audit]
    assert 'background_start' in events and events[-1] in ('background_park', 'pause')
    assert core.status()['background']['state'] == 'parked'


def test_background_parks_when_a_person_is_needed(tmp_path, monkeypatch):
    recs = [dict(kind=None, label='手动暂存', reason='规划没有给出暂存落点')]
    core = bg_core(tmp_path, monkeypatch, recs)
    core.start_background()
    assert core.background_step() == 'manual' and '暂存落点' in core.background['reason']


def test_background_success_is_reported_for_saving(tmp_path, monkeypatch):
    recs = [dict(kind='nav', params=dict(steps=5))]
    env = HomeEnv()
    core = bg_core(tmp_path, monkeypatch, recs, env)
    core.start_background()
    core.background_step(); core.tick()
    env._terminated = True
    core.tick()
    assert core.finished and drive(core) == 'success'
    assert core.background['state'] == 'done'
    record = core._control_record(core.step_number)
    assert record['autonomous'] and record['background_used']


def test_anyone_can_take_over_and_a_person_can_hand_back(tmp_path, monkeypatch):
    recs = [dict(kind='nav', params=dict(steps=50))]
    core = bg_core(tmp_path, monkeypatch, recs)
    core.start_background()
    core.background_step(); core.tick()
    assert core.acquire('h', '张三')                          # takes over a running driver
    assert core.owner == 'h' and core.background is None and core.assist is None
    assert core.last_background['taken_over_by'] == '张三'
    assert core.background_step() is None                     # driver no longer acts
    assert core.command('h', dict(type='background', seq=1)) == dict(background=True)
    assert core.owner == BACKGROUND_OWNER and core.background['by'] == '张三'
    record = core._control_record(core.step_number)
    assert not record['autonomous'] and record['human_operators'] == ['张三']


def test_object_home_pauses_once_the_assist_is_done(tmp_path, monkeypatch):
    recs = [dict(kind='place', params=dict(steps=3))]
    env = HomeEnv(); env.home_at = 2
    core = bg_core(tmp_path, monkeypatch, recs, env)
    core.acquire('a')
    command(core, 'home_pause', enabled=True)
    command(core, 'assist', kind='place', params=dict(steps=3))
    for _ in range(3):
        core.tick()                                           # home at step 2, assist keeps withdrawing
    assert core.assist is None or core.assist.steps == 3
    core.tick()
    assert core.paused and core.pause_reason == 'object_home' and core.assist is None
    assert any(e['event'] == 'home_pause' for e in core.audit)


def test_background_state_survives_recovery_as_parked(tmp_path, monkeypatch):
    recs = [dict(kind='nav', params=dict(steps=50))]
    core = bg_core(tmp_path, monkeypatch, recs)
    core.start_background()
    core.background_step(); core.tick(); core.tick()
    core.persist(); core.journal.flush()
    again = InteractiveSession(core.env, tmp_path, session_id=core.id, clock=lambda: 100., recover=True)
    assert again.background['state'] == 'parked' and again.background['code'] == 'suspended'
    assert again.owner is None and again.acquire('h', '李四') and again.last_background['taken_over_by'] == '李四'


# ---- background retries after rewinding ------------------------------------
from pamm.interactive_session import BACKGROUND_REPLANS, BACKGROUND_RETRIES  # noqa: E402


class FlakyAssist(KindAssist):
    """Ends with ``final`` until the retry number reaches ``succeed_on``, then with ``grasped``."""
    def __init__(self, env, params, kind='grasp'):
        super().__init__(env, params, kind)
        if params.get('retry', 0) >= params.get('succeed_on', 1):
            self.final = None


def retry_core(tmp_path, monkeypatch, recs, made):
    def create(env, kind, params=None):
        params = dict(params or {})
        made.append((kind, params.get('retry'), {k: v for k, v in params.items() if k in assist_module.VARIANT_KEYS}))
        return FlakyAssist(env, params, kind)
    monkeypatch.setattr(assist_module, 'create', create)
    monkeypatch.setattr(assist_module, 'recommend',
                        lambda env: dict(recs[0], name=recs[0].get('kind'), label='x', object='o1') if recs else None)
    return InteractiveSession(HomeEnv(), tmp_path, clock=lambda: 100.)


def test_background_rewinds_a_failed_step_and_retries_it_another_way(tmp_path, monkeypatch):
    made = []
    recs = [dict(kind='grasp', params=dict(steps=2, final='missed', succeed_on=2))]
    core = retry_core(tmp_path, monkeypatch, recs, made)
    core.start_background()
    for _ in range(40):
        if (core.last_assist or {}).get('outcome') == 'grasped':
            break
        assert core.background_step() is None
        core.tick()
    assert core.last_assist['outcome'] == 'grasped'
    assert core.step_number == 2 and len(core.branch.actions) == 2   # only the attempt that worked is kept
    retries = [e for e in core.audit if e['event'] == 'background_retry']
    assert [e['attempt'] for e in retries] == [1, 2] and all(e['rewound_to'] == 0 for e in retries)
    assert [m[1] for m in made] == [None, 1, 2]
    assert made[1][2] == assist_module.retry_variants('grasp', 'missed')[0]
    assert made[2][2] == assist_module.retry_variants('grasp', 'missed')[1]
    assert len(core.branches) >= 3 and core.background['state'] == 'running'


def test_background_parks_after_the_variants_are_used_up(tmp_path, monkeypatch):
    made = []
    recs = [dict(kind='grasp', params=dict(steps=1, final='missed', succeed_on=99))]
    core = retry_core(tmp_path, monkeypatch, recs, made)
    core.start_background()
    assert drive(core, 200) == 'assist_failed'
    tries = min(BACKGROUND_RETRIES, len(assist_module.retry_variants('grasp', 'missed')))
    assert len(made) == 1 + tries and '重试 %d 次' % tries in core.background['reason']
    assert core.step_number == 1                                      # parked after the last attempt


def test_retry_counts_survive_recovery(tmp_path, monkeypatch):
    made = []
    recs = [dict(kind='grasp', params=dict(steps=1, final='missed', succeed_on=99))]
    core = retry_core(tmp_path, monkeypatch, recs, made)
    core.start_background()
    core.background_step(); core.tick(); core.tick()                 # first attempt fails
    assert core.background_step() is None                             # retry 1 started
    core.persist()
    again = InteractiveSession(core.env, tmp_path, session_id=core.id, clock=lambda: 100., recover=True)
    assert again._bg_retries == core._bg_retries and again._assist_origin['kind'] == 'grasp'


def test_background_replans_a_stage_without_any_spot(tmp_path, monkeypatch):
    recs = [dict(kind=None, label='跳过这次暂存', reason='找不到暂存落点', replan=True)]
    core = bg_core(tmp_path, monkeypatch, recs)
    core.start_background()
    result = None
    for _ in range(BACKGROUND_REPLANS + 2):
        result = core.background_step()
        if result:
            break
    assert result == 'manual' and core.env.replans == BACKGROUND_REPLANS
    assert sum(e['event'] == 'replan' for e in core.audit) == BACKGROUND_REPLANS


def test_retry_variants_differ_from_the_failed_attempt():
    for kind, outcomes in dict(grasp=('missed', 'blocked', 'arm_limit', 'rejected', 'dropped'),
                               nav=('stuck', 'dropped', 'rejected'), place=('blocked', 'still_held', 'repeat'),
                               tuck=('dropped',)).items():
        for outcome in outcomes:
            variants = assist_module.retry_variants(kind, outcome)
            assert variants and all(v and set(v) <= set(assist_module.VARIANT_KEYS) for v in variants)
            assert len({tuple(sorted((k, str(x)) for k, x in v.items())) for v in variants}) == len(variants)


# ---- AI-agent operators ------------------------------------------------------
def test_an_identified_agent_is_recorded_apart_from_people(tmp_path, monkeypatch):
    core = bg_core(tmp_path, monkeypatch, [dict(kind='nav', params=dict(steps=1))])
    assert core.acquire('c1', 'Claude Opus 5.5')
    reply = core.command('c1', dict(type='identify', seq=0, kind='agent', model='claude-opus-5-5'))
    assert reply['reply'] == 'identified' and core.operator_kind == 'agent'
    core.command('c1', dict(type='step', seq=1, count=2, action=[0.] * 6 + [-1.] + [0.] * 5))
    core.tick(); core.tick()
    sources = [e['source'] for e in core.audit if e['event'] == 'action']
    assert sources == ['agent', 'agent']
    record = core._control_record(core.step_number)
    assert record['agent_operators'] == ['Claude Opus 5.5'] and record['human_operators'] == []
    assert record['autonomous'] is False
    with pytest.raises(ValueError):
        core.command('c1', dict(type='identify', seq=2, kind='robot'))
    # A new controller is a person until it identifies itself.
    core.release('c1')
    assert core.acquire('c2', '王同学') and core.operator_kind == 'human'
    core.command('c2', dict(type='step', seq=0, count=1, action=[0.] * 6 + [-1.] + [0.] * 5))
    core.tick()
    record = core._control_record(core.step_number)
    assert record['human_operators'] == ['王同学'] and record['agent_operators'] == ['Claude Opus 5.5']


def test_agent_moves_count_as_the_agent_s_own_steps(tmp_path, monkeypatch):
    core = bg_core(tmp_path, monkeypatch, [dict(kind='nav', params=dict(steps=1))])
    core.acquire('c1', 'GPT-6')
    core.command('c1', dict(type='identify', seq=0, kind='agent', model='gpt-6'))
    core.command('c1', dict(type='assist', seq=1, kind='move', params=dict(steps=2)))
    core.tick(); core.tick()
    assert [e['source'] for e in core.audit if e['event'] == 'action'] == ['agent', 'agent']


from types import SimpleNamespace  # noqa: E402



class FloorEnv(ContextEnv):
    """o1 is picked up at step 2 and lies on the floor from step 3 on; o2 is home."""
    def __init__(self):
        super().__init__()
        self.states = {'o1': dict(home=False, pos=[1., 0., .9]), 'o2': dict(home=True, pos=[0., 1., .9])}

    def step(self, action):
        result = super().step(action)
        info = {}
        if len(self.actions) == 2:
            info = dict(physical_events=[dict(kind='take', obj='o1', step=2)])
        if len(self.actions) == 3:
            self.states['o1']['pos'] = [1., 0., .05]
        return result[0], result[1], result[2], result[3], info


def test_no_next_step_with_an_object_on_the_floor_regrasps_it(tmp_path, monkeypatch):
    made = []

    def create(env, kind, params=None):
        params = dict(params or {})
        made.append((kind, params.get('retry')))
        return KindAssist(env, params, kind)
    recs = [dict(kind='grasp', params=dict(steps=4, object='o1'))]
    monkeypatch.setattr(assist_module, 'create', create)
    monkeypatch.setattr(assist_module, 'recommend',
                        lambda env: dict(recs[0], name='grasp', label='x', object='o1') if recs else None)
    core = InteractiveSession(FloorEnv(), tmp_path, clock=lambda: 100.)
    core.start_background()
    assert core.background_step() is None and core.assist.kind == 'grasp'
    while core.assist is not None:
        core.tick()
    recs.clear()                                   # the planner has no next step; o1 lies on the floor
    assert core.background_step() is None          # not parked: rewound to the grasp, grasping another way
    rescue = [e for e in core.audit if e['event'] == 'background_floor_rescue']
    retry = [e for e in core.audit if e['event'] == 'background_retry']
    assert rescue and rescue[-1]['obj'] == 'o1' and retry[-1]['cause'] == 'floor' and retry[-1]['rewound_to'] == 0
    assert core.assist.kind == 'grasp' and made[-1] == ('grasp', 1)
    # Out of grasp variants it parks as before, and the park names the driver version.
    for _ in range(200):
        result = core.background_step()
        if result:
            break
        core.tick()
    assert result == 'no_recommendation'


def test_a_new_planner_decision_for_the_same_object_is_not_a_repeat(tmp_path, monkeypatch):
    core = bg_core(tmp_path, monkeypatch, [dict(kind='nav', params=dict(steps=1))])
    core.env.planner = SimpleNamespace(decisions=[dict(decision_id='decision_3')])
    first = core._chain_signature('nav', {})
    core.env.planner.decisions.append(dict(decision_id='decision_4'))          # o1 planned again
    assert core._chain_signature('nav', {}) != first
    assert core._request_key() == "('place', 'o1')#decision_4"


def test_a_boxed_in_robot_gets_a_route_from_a_larger_cleared_pocket():
    calls = []

    class Ctrl:
        def _plan_path_astar(self, origin, goal, clear_k=1):
            calls.append(clear_k)
            return [goal] if clear_k >= 2 else None
    assert assist_module.plan_path(Ctrl(), (0., 0.), (1., 0.)) == [(1., 0.)] and calls == [1, 2]
    calls.clear()

    class Never(Ctrl):
        def _plan_path_astar(self, origin, goal, clear_k=1):
            calls.append(clear_k)
    assert assist_module.plan_path(Never(), (0., 0.), (1., 0.)) is None and calls == [1, 2, 3]


class AskAgainEnv(ContextEnv):
    """The plan ended (request None) while o1 is not home; asking the planner again gives a request."""
    _request = None

    def __init__(self):
        super().__init__()
        self.states = {'o1': dict(home=False, pos=[1., 0., .9])}

    def replan(self):
        self.replans += 1
        self._request = ('place', 'o1')


def test_an_ended_plan_with_objects_not_home_is_asked_again_before_parking(tmp_path, monkeypatch):
    monkeypatch.setattr(assist_module, 'create', lambda env, kind, params=None: KindAssist(env, dict(params or {}), kind))
    monkeypatch.setattr(assist_module, 'recommend', lambda env: dict(kind='nav', params=dict(steps=1), name='nav',
                                                                     label='x', object='o1') if env._request else None)
    core = InteractiveSession(AskAgainEnv(), tmp_path, clock=lambda: 100.)
    core.start_background()
    assert core.background_step() is None and core.env.replans == 1          # asked again instead of parking
    assert core.background_step() is None and core.assist.kind == 'nav'
    assert any(e['event'] == 'replan' for e in core.audit)


def test_an_agent_keeps_control_through_a_short_server_stall(tmp_path, monkeypatch):
    clock = [100.]
    core = bg_core(tmp_path, monkeypatch, [dict(kind='nav', params=dict(steps=1))])
    core.clock = lambda: clock[0]
    assert core.acquire('c1', 'Claude Opus 5.5')
    core.command('c1', dict(type='identify', seq=0, kind='agent', model='claude-opus-5-5'))
    clock[0] += 5.                                            # 5 s without a heartbeat: a person would lose it
    assert not core.expire_lease() and core.owner == 'c1'
    clock[0] += 6.
    assert core.expire_lease() and core.owner is None


def test_a_regrasp_skips_the_grasp_that_dropped_the_object():
    from pamm.assist import attempt_signature, retry_variants
    used = dict(object='o1', point_mode='candidate', candidate_rank=1, gripper=-1.)
    base = dict(object='o1', gripper=-1.)
    merged = [attempt_signature(dict(base, **v)) for v in retry_variants('grasp', 'dropped')]
    assert attempt_signature(used) in merged and len(set(merged)) == len(merged)
    assert attempt_signature(dict(point_mode='candidate')) == attempt_signature(dict(point_mode='candidate', candidate_rank=0))


# ---- G1-D under the service driver: a failed grasp drives to another stand -------------------------------
class StandAssist(KindAssist):
    """A drive reports its stand, a grasp fails until it starts from a stand other than [1, 2]."""
    def __init__(self, env, params, kind):
        super().__init__(env, params, kind)
        self.params = params

    def describe(self):
        row = super().describe()
        if self.kind == "nav":
            row["detail"] = dict(object="o1", stand=[3., 4.] if self.params.get("exclude") else [1., 2.])
        return row


class G1DEnv(HomeEnv):
    robot = "G1DDex1"


def test_g1d_failed_grasp_is_retried_from_another_stand(tmp_path, monkeypatch):
    from pamm.robots import g1d_assist as g1d_assist_module   # the G1-D assists (robot profile)
    made = []

    def create(env, kind, params=None):
        params = dict(params or {})
        made.append((kind, params.get("exclude")))
        return StandAssist(env, params, kind)
    recs = [dict(kind="nav", params=dict(steps=2))]
    monkeypatch.setattr(g1d_assist_module, "create", create)
    monkeypatch.setattr(g1d_assist_module, "recommend",
                        lambda env: dict(recs[0], name=recs[0]["kind"], label="x", object="o1") if recs else None)
    core = InteractiveSession(G1DEnv(), tmp_path, clock=lambda: 100.)
    core.start_background()
    assert core.background_step() is None and core.assist.kind == "nav"
    while core.assist is not None:
        core.tick()
    recs[0] = dict(kind="grasp", params=dict(steps=1, final="missed", object="o1"))
    for _ in range(6):
        if core.background_step() is not None:
            break
        core.tick()
    restand = [e for e in core.audit if e["event"] == "background_restand"]
    assert restand and restand[0]["stands"] == [[1., 2.]]
    assert ("nav", [[1., 2.]]) in made                    # drove again, the first stand excluded


def test_g1d_object_dropped_during_a_put_down_is_grasped_again_differently(tmp_path, monkeypatch):
    from pamm.robots import g1d_assist as g1d_assist_module   # the G1-D assists (robot profile)
    made = []

    def create(env, kind, params=None):
        params = dict(params or {})
        made.append(kind)
        return StandAssist(env, params, kind)
    recs = [dict(kind="grasp", params=dict(steps=2, object="o1"))]
    monkeypatch.setattr(g1d_assist_module, "create", create)
    monkeypatch.setattr(g1d_assist_module, "recommend",
                        lambda env: dict(recs[0], name=recs[0]["kind"], label="x", object="o1") if recs else None)
    core = InteractiveSession(G1DEnv(), tmp_path, clock=lambda: 100.)
    core.start_background()
    assert core.background_step() is None and core.assist.kind == "grasp"
    while core.assist is not None:
        core.tick()
    recs[0] = dict(kind="place", params=dict(steps=1, final="dropped", object="o1"))
    for _ in range(6):
        if core.background_step() is not None:
            break
        core.tick()
    retry = [e for e in core.audit if e["event"] == "background_retry"]
    assert retry and retry[0]["kind"] == "grasp" and retry[0]["cause"] == "drop_escalation"
    assert not [e for e in core.audit if e["event"] == "background_restand"]


def test_g1d_grasp_failing_where_the_robot_already_stood_drives_from_there(tmp_path, monkeypatch):
    from pamm.robots import g1d_assist as g1d_assist_module   # the G1-D assists (robot profile)
    made = []

    def create(env, kind, params=None):
        params = dict(params or {})
        made.append((kind, params.get("exclude"), params.get("object")))
        return StandAssist(env, params, kind)
    recs = [dict(kind="grasp", params=dict(steps=1, final="missed", object="o1"))]
    monkeypatch.setattr(g1d_assist_module, "create", create)
    monkeypatch.setattr(g1d_assist_module, "recommend",
                        lambda env: dict(recs[0], name=recs[0]["kind"], label="x", object="o1") if recs else None)
    monkeypatch.setattr(InteractiveSession, "_base_xy", lambda self: [5., 6.])
    core = InteractiveSession(G1DEnv(), tmp_path, clock=lambda: 100.)
    core.start_background()
    for _ in range(6):
        if core.background_step() is not None:
            break
        core.tick()
    restand = [e for e in core.audit if e["event"] == "background_restand"]
    assert restand and restand[0]["stands"] == [[5., 6.]] and restand[0]["from_here"]
    assert ("nav", [[5., 6.]], "o1") in made


def test_g1d_object_dropped_during_a_tuck_is_grasped_again_by_its_grip(tmp_path, monkeypatch):
    from pamm.robots import g1d_assist as g1d_assist_module   # the G1-D assists (robot profile)
    def create(env, kind, params=None):
        return StandAssist(env, dict(params or {}), kind)
    recs = [dict(kind="grasp", params=dict(steps=2, object="o1"))]
    monkeypatch.setattr(g1d_assist_module, "create", create)
    monkeypatch.setattr(g1d_assist_module, "recommend",
                        lambda env: dict(recs[0], name=recs[0]["kind"], label="x", object="o1") if recs else None)
    env = G1DEnv()
    core = InteractiveSession(env, tmp_path, clock=lambda: 100.)
    core.start_background()
    assert core.background_step() is None and core.assist.kind == "grasp"
    while core.assist is not None:
        core.tick()
    env._g1d_grip = ("o1", "forward_band", [0., 0.])
    recs[0] = dict(kind="tuck", params=dict(steps=1, final="dropped"))      # no object in its parameters or detail
    for _ in range(6):
        if core.background_step() is not None:
            break
        core.tick()
    retry = [e for e in core.audit if e["event"] == "background_retry"]
    assert retry and retry[0]["kind"] == "grasp" and retry[0]["cause"] == "drop_escalation"


def test_g1d_refused_drive_to_an_object_on_the_floor_is_rescued(tmp_path, monkeypatch):
    from pamm.robots import g1d_assist as g1d_assist_module   # the G1-D assists (robot profile)
    from pamm.assist import AssistError

    def create(env, kind, params=None):
        if kind == "nav":
            raise AssistError("请手动驾驶到目标附近的可达站位")
        return StandAssist(env, dict(params or {}), kind)
    recs = [dict(kind="grasp", params=dict(steps=2, object="o1"))]
    monkeypatch.setattr(g1d_assist_module, "create", create)
    monkeypatch.setattr(g1d_assist_module, "recommend",
                        lambda env: dict(recs[0], name=recs[0]["kind"], label="x", object="o1") if recs else None)
    env = G1DEnv()
    core = InteractiveSession(env, tmp_path, clock=lambda: 100.)
    core.start_background()
    assert core.background_step() is None and core.assist.kind == "grasp"
    while core.assist is not None:
        core.tick()
    core.branch.landmarks = [dict(step=1, kind="take", obj="o1")]
    env.states["o1"]["pos"] = [1.0, 2.0, 0.12]                      # it fell to the floor after being taken
    recs[0] = dict(kind="nav", params=dict(object="o1"))
    assert core.background_step() is None                         # rescued instead of parked on the refusal
    assert [e for e in core.audit if e["event"] == "background_floor_rescue"]
    retry = [e for e in core.audit if e["event"] == "background_retry"]
    assert retry and retry[-1]["kind"] == "grasp" and retry[-1]["cause"] == "floor"


def test_a_put_down_at_a_point_starts(tmp_path, monkeypatch):
    core = bg_core(tmp_path, monkeypatch, [dict(kind='nav', params=dict(steps=1))])
    assert core.acquire('c1', 'Claude Opus 5.5')
    core.command('c1', dict(type='assist', seq=0, kind='place', params=dict(align=[3.435, -2.157], steps=2)))
    assert core.assist is not None and core.assist.kind == 'place'
    assert core._chain_signature('place', dict(align=[3.435, -2.157]))[2] == (3.435, -2.157)


class LockedGraspAssist(KindAssist):
    """A grasp that stops at once with the elbow at its straight limit (the arm was locked earlier)."""
    def describe(self):
        row = super().describe()
        if self.kind == 'grasp':
            row['detail'] = dict(elbow_margin_rad=0., phase='open')
        return row


def test_a_grasp_locked_at_its_first_step_rewinds_to_the_tuck(tmp_path, monkeypatch):
    made = []

    def create(env, kind, params=None):
        params = dict(params or {})
        made.append(kind)
        return LockedGraspAssist(env, params, kind)
    recs = [dict(kind='tuck', params=dict(steps=2))]
    monkeypatch.setattr(assist_module, 'create', create)
    monkeypatch.setattr(assist_module, 'recommend',
                        lambda env: dict(recs[0], name=recs[0]['kind'], label='x', object='o1') if recs else None)
    core = InteractiveSession(HomeEnv(), tmp_path, clock=lambda: 100.)
    core.start_background()
    assert core.background_step() is None and core.assist.kind == 'tuck'
    while core.assist is not None:
        core.tick()
    recs[0] = dict(kind='grasp', params=dict(steps=0, final='arm_limit', object='o1'))
    for _ in range(4):
        if core.background_step() is not None:
            break
        core.tick()
    retuck = [e for e in core.audit if e['event'] == 'background_retuck']
    assert retuck and retuck[0]['tuck_step'] == 0
    assert made.count('tuck') >= 2                     # the tuck was done again from where it started


def test_an_object_that_stays_in_the_open_fingers_is_grasped_again(tmp_path, monkeypatch):
    made = []

    def create(env, kind, params=None):
        params = dict(params or {})
        made.append((kind, params.get('retry')))
        return KindAssist(env, params, kind)
    recs = [dict(kind='grasp', params=dict(steps=2, object='o1'))]
    monkeypatch.setattr(assist_module, 'create', create)
    monkeypatch.setattr(assist_module, 'recommend',
                        lambda env: dict(recs[0], name=recs[0]['kind'], label='x', object='o1') if recs else None)
    core = InteractiveSession(HomeEnv(), tmp_path, clock=lambda: 100.)
    core.start_background()
    assert core.background_step() is None and core.assist.kind == 'grasp'
    while core.assist is not None:
        core.tick()
    recs[0] = dict(kind='place', params=dict(steps=1, final='still_held', object='o1'))
    assert core.background_step() is None and core.assist.kind == 'place'
    starts = core.lineage_assist_starts()
    assert [(r['step'], r['kind'], r['object']) for r in starts] == [(0, 'grasp', 'o1'), (2, 'place', 'o1')]
    for _ in range(100):
        if core.background_step() is not None or any(e.get('cause') == 'hang_escalation' for e in core.audit):
            break
        core.tick()
    retry = [e for e in core.audit if e['event'] == 'background_retry']
    assert [e['variant'] for e in retry if e['kind'] == 'place'] == assist_module.retry_variants('place', 'still_held')
    hang = [e for e in retry if e['cause'] == 'hang_escalation']
    assert hang and hang[0]['kind'] == 'grasp' and hang[0]['rewound_to'] == 0 and made[-1][0] == 'grasp'


def test_agents_see_each_background_attempt_once(tmp_path, monkeypatch):
    from pamm.agent_state import _tries
    core = bg_core(tmp_path, monkeypatch, [dict(kind='nav', params=dict(steps=1))])
    for _ in range(2):                                  # a rerun repeats the same variants
        core.record_event('background_retry', kind='place', failed='still_held', variant=dict(open_steps=80))
        core.record_event('background_retry', kind='place', failed='still_held', variant=dict(open_steps=120))
    assert [r['variant'] for r in _tries(core)] == [dict(open_steps=80), dict(open_steps=120)]


class CountingStandAssist(KindAssist):
    """A drive ends at the next stand of a list, by how many stands it was told to exclude."""
    STANDS = [[1., 2.], [3., 4.], [5., 6.], [7., 8.]]

    def __init__(self, env, params, kind):
        super().__init__(env, params, kind)
        self.params = params

    def describe(self):
        row = super().describe()
        if self.kind == "nav":
            row["detail"] = dict(object="o1", stand=self.STANDS[len(self.params.get("exclude") or ())])
        return row


def test_g1d_drive_to_another_stand_is_not_a_repeat(tmp_path, monkeypatch):
    core = bg_core(tmp_path, monkeypatch, [dict(kind="nav", params=dict(steps=1))])
    plain = core._chain_signature("nav", {})
    other = core._chain_signature("nav", dict(exclude=[[1.0, 2.0]]))
    assert plain != other and other == core._chain_signature("nav", dict(exclude=[[1.001, 2.0]]))


def test_g1d_drive_retries_exclude_every_stand_tried(tmp_path, monkeypatch):
    from pamm.robots import g1d_assist as g1d_assist_module   # the G1-D assists (robot profile)
    made = []

    def create(env, kind, params=None):
        params = dict(params or {})
        made.append((kind, params.get("exclude")))
        return CountingStandAssist(env, params, kind)
    monkeypatch.setattr(g1d_assist_module, "create", create)
    monkeypatch.setattr(g1d_assist_module, "recommend",
                        lambda env: dict(kind="nav", params=dict(steps=1), name="nav", label="x", object="o1"))
    core = InteractiveSession(G1DEnv(), tmp_path, clock=lambda: 100.)
    core.start_background()
    assert core.background_step() is None and core.assist.kind == "nav"
    while core.assist is not None:
        core.tick()
    for stand in ([1., 2.], [3., 4.]):
        assert core._background_retry(dict(kind="nav", outcome="stuck", detail=dict(object="o1", stand=stand)), "failed")
        while core.assist is not None:
            core.tick()
    assert made[-1] == ("nav", [[1., 2.], [3., 4.]])           # the stands add up instead of alternating


def test_a_grasp_that_fails_every_variant_is_tried_from_another_stand(tmp_path, monkeypatch):
    made = []

    def create(env, kind, params=None):
        params = dict(params or {})
        made.append((kind, params.get('stand_rank'), params.get('retry')))
        if kind == 'grasp':                        # a tall neighbour blocks every grasp from the planned stand
            final = None if any(k == 'nav' and rank for k, rank, _ in made) else 'missed'
            return KindAssist(env, dict(params, steps=1, final=final), kind)
        return KindAssist(env, dict(params, steps=2), kind)
    recs = [dict(kind='nav', params=dict(object='o1'))]
    monkeypatch.setattr(assist_module, 'create', create)
    monkeypatch.setattr(assist_module, 'recommend',
                        lambda env: dict(recs[0], name=recs[0]['kind'], label='x', object='o1'))
    core = InteractiveSession(HomeEnv(), tmp_path, clock=lambda: 100.)
    core.start_background()
    assert core.background_step() is None and core.assist.kind == 'nav'
    while core.assist is not None:
        core.tick()
    recs[0] = dict(kind='grasp', params=dict(object='o1'))
    for _ in range(300):
        if core.background_step() is not None:
            break
        if (core.last_assist or {}).get('kind') == 'grasp' and core.last_assist.get('outcome') == 'grasped':
            break
        core.tick()
    restand = [e for e in core.audit if e['event'] == 'background_restand']
    assert restand and restand[0]['nav_step'] == 0
    assert ('nav', 1, 1) in made                   # drove to the next searched stand
    assert core.last_assist['kind'] == 'grasp' and core.last_assist['outcome'] == 'grasped'


def test_a_put_down_blocked_from_every_variant_is_tried_from_another_stand(tmp_path, monkeypatch):
    made = []

    def create(env, kind, params=None):
        params = dict(params or {})
        made.append((kind, params.get('stand_rank'), params.get('retry')))
        if kind == 'place':                        # the hand stops short of the spot from the planned stand
            final = None if any(k == 'nav' and rank for k, rank, _ in made) else 'blocked'
            return KindAssist(env, dict(params, steps=1, final=final), kind)
        return KindAssist(env, dict(params, steps=2), kind)
    recs = [dict(kind='nav', params=dict(object='o1'))]
    monkeypatch.setattr(assist_module, 'create', create)
    monkeypatch.setattr(assist_module, 'recommend',
                        lambda env: dict(recs[0], name=recs[0]['kind'], label='x', object='o1'))
    core = InteractiveSession(HomeEnv(), tmp_path, clock=lambda: 100.)
    core.start_background()
    assert core.background_step() is None and core.assist.kind == 'nav'
    while core.assist is not None:
        core.tick()
    recs[0] = dict(kind='place', params=dict(object='o1'))
    for _ in range(300):
        if core.background_step() is not None:
            break
        if (core.last_assist or {}).get('kind') == 'place' and core.last_assist.get('outcome') not in ('blocked', None):
            break
        core.tick()
    restand = [e for e in core.audit if e['event'] == 'background_restand']
    assert restand and restand[0]['kind'] == 'place' and restand[0]['nav_step'] == 0
    assert ('nav', 1, 1) in made
    assert core.last_assist['kind'] == 'place' and core.last_assist['outcome'] != 'blocked'


def test_a_held_object_is_lifted_over_objects_standing_on_the_way_back():
    from types import SimpleNamespace
    from pamm.assist import held_sweep_clearance, SWEEP_MARGIN
    pos = {'o1': (1.0, 0.0, 1.0), 'o2': (0.6, 0.02, 0.93), 'o3': (0.6, 0.6, 0.93)}
    rng = {'o1': (-.05, .05), 'o2': (-.02, .2), 'o3': (-.02, .5)}
    env = SimpleNamespace(states={k: {} for k in pos},
                          ctrl=SimpleNamespace(obj_pos=lambda n: pos[n.replace('_main', '')],
                                               _obj_z_range=lambda n: rng[n.replace('_main', '')]))
    hand, rest = (1.0, 0.0, 1.1), (0.2, 0.0, 1.3)
    # o2 (top 1.13) stands on the way back, o3 (taller) off to the side; the held o1 hangs 0.15 below the hand
    assert abs(held_sweep_clearance(env, 'o1', hand, rest) - (1.13 + 0.15 + SWEEP_MARGIN)) < 1e-9
    assert held_sweep_clearance(env, None, hand, rest) is None



def test_g1d_waist_counts_as_done_when_it_sags_past_a_limit():
    from types import SimpleNamespace
    from pamm.robots import g1d, g1d_assist as G

    def done(target, measured, pitch):
        robot = SimpleNamespace(waist_target=lambda: target, waist=lambda: measured)
        return G.G1DAssist.waist_done(SimpleNamespace(robot=robot), pitch)
    top = g1d.WAIST_PITCH_MAX
    assert done(top, top + 0.032, top) and done(0.0, -0.04, 0.0)      # the servo goes no farther
    assert not done(top, top - 0.04, top) and not done(0.26, 0.30, 0.26)


def test_g1d_reach_keeps_the_planned_world_pose_when_the_waist_sags():
    import math
    from types import SimpleNamespace
    import numpy as np
    from pamm.robots import g1d_assist as G

    def torso(w):                                     # pitched about y at the hip, torso 0.4 m above it
        c, s = math.cos(w), math.sin(w)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        return R, np.array([0., 0., 1.]) + R @ np.array([0., 0., .4])
    live = {'w': .543}
    robot = SimpleNamespace(waist=lambda: live['w'], lift=lambda: .2, torso_at=lambda lift, w: torso(w),
                            torso=lambda: torso(live['w']))
    me = SimpleNamespace(robot=robot)
    p_T, R_T = np.array([.5, -.1, .1]), np.eye(3)
    p, R = G.G1DAssist.planned(me, p_T, R_T, .52)
    Rl, pl = torso(.543)
    Rp, pp = torso(.52)
    assert np.allclose(pl + Rl @ p, pp + Rp @ p_T) and np.allclose(Rl @ R, Rp @ R_T)
    assert np.linalg.norm(p - p_T) > .005             # the sag moved the hand ~1 cm: compensated
    live['w'] = .521
    assert G.G1DAssist.planned(me, p_T, R_T, .52)[0] is p_T


def test_g1d_arm_move_checks_count_a_graze_but_the_static_pose_does_not(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from pamm.robots import g1d_assist as G
    monkeypatch.setattr(G.mujoco, 'mj_fwdPosition', lambda m, d: None)
    robot = SimpleNamespace(m=SimpleNamespace(geom_bodyid=[0, 1]), robot_body=np.array([True, False]),
                            body_names=['finger', 'counter'])
    pd = SimpleNamespace(contact=[SimpleNamespace(dist=-.0004, geom1=0, geom2=1)], ncon=1)
    mask = np.array([True, False])
    assert G.Robot._scene_contacts(robot, pd, mask) == []
    assert G.Robot._scene_contacts(robot, pd, mask, tol=G.PATH_TOL) == [('counter', .0004)]


def test_g1d_nav_reports_a_carried_object_that_fell_on_the_way():
    from types import SimpleNamespace
    import numpy as np
    from pamm.robots import g1d_assist as G
    nav = G.G1DNav.__new__(G.G1DNav)
    nav.phase, nav.detail, nav.outcome, nav._v, nav._w = 'drive', {}, None, 0.0, 0.0
    nav.held_at_start = 'o3'
    nav.env = SimpleNamespace(observer=SimpleNamespace(held=None))
    nav.robot = SimpleNamespace(base=lambda: (np.array([1., 2.]), 0.))
    assert nav._step() is None and nav.outcome == 'dropped' and nav.detail['object'] == 'o3'


def test_g1d_route_clears_a_larger_pocket_when_boxed_in(monkeypatch):
    from pamm.robots import g1d_assist as G
    monkeypatch.setattr(G, 'patch_nav_grid', lambda ctrl, inflate: None)
    calls = []

    class Ctrl:
        def _plan_path_astar(self, start, goal, inflate=None, clear_k=1):
            calls.append((inflate, clear_k))
            return [goal] if clear_k >= 2 else None
    path, inflate = G.route(Ctrl(), (0., 0.), (1., 0.))
    assert path is not None and inflate is None
    assert calls == [(i, 1) for i in G.NAV_INFLATIONS] + [(None, 2)]


def test_g1d_route_takes_the_short_way_when_the_wide_inflation_detours(monkeypatch):
    import numpy as np
    from pamm.robots import g1d_assist as G
    monkeypatch.setattr(G, 'patch_nav_grid', lambda ctrl, inflate: None)
    routes = {G.NAV_INFLATIONS[0]: [(0., 5.), (2., 5.), (2., 0.)],          # 12 m around the island for 2 m
              G.NAV_INFLATIONS[1]: [(1., 0.2), (2., 0.)]}

    class Ctrl:
        def _plan_path_astar(self, start, goal, inflate=None, clear_k=1):
            return routes.get(inflate)
    path, inflate = G.route(Ctrl(), (0., 0.), (2., 0.))
    assert inflate == G.NAV_INFLATIONS[1] and len(path) == 2
    routes[G.NAV_INFLATIONS[0]] = [(1., 0.5), (2., 0.)]                    # not a detour: the widest is kept
    assert G.route(Ctrl(), (0., 0.), (2., 0.))[1] == G.NAV_INFLATIONS[0]


def test_g1d_carries_a_fingertip_steep_grasp_with_gentler_turns():
    from types import SimpleNamespace
    from pamm.robots import g1d_assist as G
    nav = G.G1DNav.__new__(G.G1DNav)
    nav.request = lambda **k: k
    nav.env = SimpleNamespace(observer=SimpleNamespace(held='o3'), _g1d_grip=('o3', 'steep'))
    nav._v = nav._w = 0.0
    for _ in range(200):
        out = nav.drive(0.0, 1.0)
    assert abs(out['w'] - G.PINCH_W) < 1e-9
    nav.env._g1d_grip, nav._w = ('o3', 'forward'), 0.0
    for _ in range(200):
        out = nav.drive(0.0, 1.0)
    assert abs(out['w'] - G.CARRY_W) < 1e-9


def test_g1d_nav_trims_its_stop_when_the_next_plan_fails_by_a_little():
    import math
    from types import SimpleNamespace
    import numpy as np
    from pamm.robots import g1d_assist as G
    nav = G.G1DNav.__new__(G.G1DNav)
    nav.held_at_start, nav.raised = 'o3', False
    pose = {'xy': np.array([1.0, 0.0]), 'yaw': 0.0}
    nav.robot = SimpleNamespace(lift=lambda: .2, waist=lambda: 0., arm_q=lambda: np.zeros(7),
                                body_contacts=lambda base, **k: [('counter_main', .01)] if base[0][0] > 1.015 else [('o3_main', .01)])
    works = lambda xy, yaw: xy[0] < 0.985                                  # 2 cm farther back from the target
    nav.plan_from = lambda robot: (None, 'IK error 0.018 m') if not works(pose['xy'], pose['yaw']) else ({}, None)
    nav.verify = lambda xy, yaw, raised=False: (works(xy, yaw), None)
    xy, yaw = nav._trim(pose['xy'], 0.0)
    assert np.allclose(xy, [0.98, 0.0]) and yaw == 0.0
    pose['xy'] = np.array([0.97, 0.0])
    assert nav._trim(pose['xy'], 0.0) is None                              # works where it stopped
    nav.verify = lambda xy, yaw, raised=False: (abs(yaw - 0.06) < 1e-9 or xy[0] > 1.01, None)   # a turn, never into the counter
    pose['xy'] = np.array([1.0, 0.0])
    xy, yaw = nav._trim(pose['xy'], 0.0)
    assert np.allclose(xy, [1.0, 0.0]) and abs(yaw - 0.06) < 1e-9
    nav.verify = lambda xy, yaw, raised=False: (False, None)
    assert nav._trim(pose['xy'], 0.0) is None


def test_g1d_a_plan_failing_at_an_unverified_stand_goes_to_a_person_at_once():
    from types import SimpleNamespace
    import numpy as np
    from pamm.robots import g1d_assist as G
    robot = SimpleNamespace(base=lambda: (np.array([1.0, 2.0]), 0.0))
    env = SimpleNamespace(observer=SimpleNamespace(held=None))
    env._g1d_nav_arrived = dict(goal=np.array([1.0, 2.0]), held=None, verified=True)
    row = G._retry_or_manual(env, robot, 'o3', '抓', 'out of reach')
    assert row['name'] == 'nav' and row['params']['exclude'] == [[1.0, 2.0]]
    env._g1d_nav_arrived['verified'] = False
    row = G._retry_or_manual(env, robot, 'o3', '抓', 'out of reach')
    assert row['name'] == 'manual' and '没有一个站位' in row['reason']


def test_g1d_stand_search_plans_the_other_side_when_the_best_ranked_stands_all_fail(monkeypatch):
    import math
    from types import SimpleNamespace
    import numpy as np
    from pamm.robots import g1d_assist as G
    monkeypatch.setattr(G, 'reach_possible', lambda robot, xy, yaw, target: 0.0 if np.linalg.norm(np.asarray(xy) - target[:2]) < .6 else None)
    monkeypatch.setattr(G, '_shoulder_offsets', lambda robot: {0.0: np.zeros(3)})
    monkeypatch.setattr(G, 'route', lambda ctrl, a, b: ([b], None))
    robot = SimpleNamespace(base=lambda: (np.array([2., 0.]), 0.), d=SimpleNamespace(xpos={0: np.zeros(3)}), base_body=0,
                            body_contacts=lambda base, **k: [])
    env = SimpleNamespace(ctrl=None)
    planned = []

    def verify(xy, yaw, raised=False):
        planned.append((np.asarray(xy).copy(), yaw))
        return xy[0] < -0.3, 'steep: out of reach'                           # only from the far end
    found = G.find_stand(env, robot, np.array([0., 0., .9]), None, None, .2, verify=verify)
    assert found['verified'] and found['stand'][0] < -0.3
    facing = [p for p, yaw in planned if abs(G._wrap(yaw - math.atan2(-p[1], -p[0]))) < 1e-6]
    assert len(facing) <= G.STAND_VERIFY_MAX + 2
    assert all(p[0] > -0.3 for p in facing[:G.STAND_VERIFY_MAX])
    assert len(planned) - len(facing) <= G.BODY_TURN_PLANS


def test_g1d_ground_under_a_held_object_passes_through_the_robot_and_the_object():
    from types import SimpleNamespace
    import mujoco
    import numpy as np
    from pamm.robots import g1d_assist as G
    m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="counter_main" pos="0 0 0.45"><geom type="box" size="0.3 0.3 0.45"/></body>
      <body name="sink_main" pos="0.6 0 0.3"><geom type="box" size="0.2 0.3 0.3"/></body>
      <body name="o3_main" pos="0 0 1.0"><geom type="box" size="0.03 0.03 0.1"/></body>
      <body name="gripper0_right_hand" pos="0 0 1.2"><geom type="box" size="0.05 0.05 0.02"/></body>
      <body name="wall_cabinet_main" pos="0 0 1.8"><geom type="box" size="0.3 0.2 0.3"/></body>
    </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    env = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=m), data=SimpleNamespace(_data=d))))
    assert abs(G.surface_under(env, [(0.0, 0.0)], skip=('o3_',), z_from=1.3) - 0.9) < 1e-6   # the counter, not o3 / the hand
    assert abs(G.surface_under(env, [(0.0, 0.0)], z_from=1.3) - 1.1) < 1e-6                 # o3's top when not skipped
    assert abs(G.surface_under(env, [(0.0, 0.0)], skip=('o3_',)) - 2.1) < 1e-6              # from 2.5 m: the cabinet top
    assert abs(G.surface_under(env, [(0.6, 0.0)], skip=('o3_',), z_from=1.3) - 0.6) < 1e-6
    assert G.surface_under(env, [(3.0, 3.0)]) == -np.inf
    # carried from over the counter into the sink: the counter top counts
    assert abs(G.path_ground(env, 'o3', (0.0, 0.0), (0.6, 0.0), 0.03, 1.25) - 0.9) < 1e-6
    assert abs(G.path_ground(env, 'o3', (0.6, 0.0), (0.65, 0.0), 0.03, 1.25) - 0.6) < 1e-6
    assert abs(G.surface_under(env, [(0.0, 0.0)], skip=('o3_',), z_from=1.05) - 0.9) < 1e-6
    assert abs(G.surface_under(env, [(0.0, 0.0)], skip=('o3_',), z_from=1.25) - 0.9) < 1e-6


def test_g1d_closing_width_sees_only_the_object_between_the_fingers():
    from types import SimpleNamespace
    import mujoco
    import numpy as np
    from pamm.robots import g1d_assist as G
    m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="o1_main" pos="0 0 1"><geom type="box" size="0.02 0.03 0.05"/></body>
      <body name="o2_main" pos="0 0.2 1"><geom type="box" size="0.02 0.03 0.05"/></body>
      <body name="counter_main" pos="0 0 0.45"><geom type="box" size="0.3 0.3 0.45"/></body>
    </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    env = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=m), data=SimpleNamespace(_data=d))))
    R = np.eye(3)                                         # site y = world y (closing), site z = world z
    w = G.closing_width(env, 'o1', np.array([0.0, 0.0, 1.0]), R)
    assert abs(w - 0.06) < 1e-6                            # o1 is 6 cm across y; o2 and the counter are not seen
    assert G.closing_width(env, 'o1', np.array([0.0, 0.1, 1.0]), R) is None     # the fingers close beside it
    assert G.closing_width(env, 'o2', np.array([0.0, 0.0, 1.0]), R) is None


def test_g1d_home_spot_is_taken_for_the_planned_stand_not_the_live_base(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from pamm import assist as A
    from pamm.robots import g1d_assist as G
    seen = {}

    def home_hand_target(env, name, strict=True, base_xy=None, offset=None):
        seen.update(base=np.asarray(base_xy), offset=np.asarray(offset))
        return np.array([1., 1.]), {}
    monkeypatch.setattr(A, 'home_hand_target', home_hand_target)
    env = SimpleNamespace(specs={'o1': {'home': 'tray'}}, ctrl=SimpleNamespace(obj_pos=lambda body: np.array([5., 5., 1.])))
    monkeypatch.setattr(G, 'home_support', lambda env, name: .9)
    robot = SimpleNamespace(hand=lambda: (np.array([5., 5., 1.1]), np.eye(3)), base=lambda: (np.array([2., 3.]), 0.),
                            held_offset=np.array([.01, -.02]))
    G.place_target(env, 'o1', 'home', robot)
    assert np.allclose(seen['base'], [2., 3.]) and np.allclose(seen['offset'], [.01, -.02])


def test_g1d_a_grip_that_dropped_its_object_is_not_planned_again():
    from types import SimpleNamespace
    from pamm.robots import g1d_assist as G
    env = SimpleNamespace(_g1d_grip=('o3', 'steep', [1.0, 2.0]))
    G.note_drop(env, 'o3')
    assert G.dropped_before(env, 'o3', 'steep', [1.01, 2.0])
    assert not G.dropped_before(env, 'o3', 'forward', [1.0, 2.0])
    assert not G.dropped_before(env, 'o3', 'steep', [1.1, 2.0]) and not G.dropped_before(env, 'o1', 'steep', [1.0, 2.0])


def test_the_no_progress_budget_scales_with_control_rate_and_the_g1d_base():
    from types import SimpleNamespace
    from pamm import interactive_session as S

    def budget(robot, hz):
        return S.InteractiveSession._stall_steps(SimpleNamespace(env=SimpleNamespace(robot=robot,
                                                                                     env=SimpleNamespace(control_freq=hz))))
    assert budget('PandaOmron', 20) == S.BACKGROUND_STALL_STEPS
    assert budget('G1DDex1', 30) == int(S.BACKGROUND_STALL_STEPS * 1.5 * 1.5)
def test_a_stand_touching_furniture_is_routed_to_from_just_behind_it():
    from types import SimpleNamespace
    import numpy as np
    from pamm.assist import NavAssist

    class Planner:                                    # furniture up to x = 0.07; the stand at x = 0 touches it
        goal = np.array([0., 0.])
        last_plan_failure = dict(reason='endpoint_disconnected', start_connected=True, goal_connected=False)

        def exact_clear(self, xy):
            return xy[0] >= .07

        def plan(self):
            return [np.array([1., 0.]), self.goal.copy()] if self.exact_clear(self.goal) else None
    planner = Planner()
    nav = SimpleNamespace(goal=np.array([0., 0.]), facing=np.array([-.6, 0.]), params={}, detail={})
    route = NavAssist._route_behind(nav, planner)
    assert np.allclose(route[-2], [.08, 0.]) and np.allclose(route[-1], [0., 0.])
    assert nav.detail['route_behind_m'] == .08 and np.allclose(planner.goal, [0., 0.])
    planner.exact_clear = lambda xy: xy[1] >= .11      # clear only off to the side: found on a wider ring
    route = NavAssist._route_behind(nav, planner)
    assert route[-2][1] >= .11 and np.linalg.norm(route[-2]) <= .1201
    planner.exact_clear = lambda xy: False             # nothing clear within the limit: no route
    assert NavAssist._route_behind(nav, planner) is None


def test_a_staged_route_turns_at_the_turning_point_then_drives_the_second_leg():
    from types import SimpleNamespace
    import numpy as np
    from pamm.assist import NavAssist
    nav = NavAssist.__new__(NavAssist)
    nav.phase, nav.path, nav.index, nav.params, nav.detail = 'drive', [np.array([1., 0.])], 0, {}, {}
    nav._stage = dict(route=[np.array([1., 1.])], heading=1.57)
    nav._locked_heading, nav._final_locked = 0., True
    nav.base_pose = lambda: (np.array([.97, 0.]), 0.)
    calls = []
    nav.enter = lambda phase: calls.append(phase)
    original = NavAssist._step

    def step(self):                                   # the first call switches legs, the re-entry is stubbed
        if not calls:
            calls.append('first')
            return original(self)
        return 'next'
    nav._step = lambda: step(nav)
    assert step(nav) == 'next'
    assert np.allclose(nav.path[0], [1., 1.]) and nav._locked_heading == 1.57 and nav._stage is None


def test_a_drive_pressed_short_after_routing_behind_its_stand_settles_there():
    from types import SimpleNamespace
    import numpy as np
    from pamm.assist import NavAssist
    nav = NavAssist.__new__(NavAssist)
    nav.phase, nav.path, nav.index, nav.params = 'drive', [np.array([.3, 0.])], 0, {}
    nav.detail, nav._stage, nav._replans = {'route_behind_m': .28}, None, 0
    nav.base_pose = lambda: (np.zeros(2), 0.)
    nav._desired_heading = lambda position, remaining, yaw: (None, False)
    nav.stalled = lambda value, window, minimum: True
    phases = []
    original = NavAssist._step

    def enter(phase):
        phases.append(phase)
        nav.phase = phase
    nav.enter = enter
    nav._step = lambda: 'faced' if phases else original(nav)
    assert original(nav) == 'faced' and phases == ['face'] and nav.detail['settled_short_m'] == .3
    nav.phase, nav.detail, phases[:] = 'drive', {}, []      # without a route behind the stand: 0.3 m is a stall
    nav.drive = lambda *a, **k: 'drive'
    nav._last_base = np.zeros(2)
    original(nav)
    assert phases == ['backoff']


def test_a_grasp_under_a_wall_cabinet_is_refused_for_a_person():
    import numpy as np
    from types import SimpleNamespace
    from pamm import assist as A
    import mujoco
    xml = '''<mujoco><worldbody>
      <body name="o1_main" pos="0 0 1"><geom type="box" size=".03 .03 .14"/></body>
      <body name="robot0_link6" pos="0 0 1.25"><geom type="sphere" size=".02"/></body>
      <body name="cab_bottom" pos="0 0 1.36"><geom type="box" size=".3 .3 .01"/></body>
    </worldbody></mujoco>'''
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    env = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=m),
                                                                  data=SimpleNamespace(_data=d))))
    room = A.headroom(env, 'o1', np.array([0., 0., 1.14]))
    assert abs(room - (1.35 - 1.14)) < .01 and room < A.HEADROOM_MIN     # the robot's link is passed through
    m.body('cab_bottom').pos[2] = 1.6
    mujoco.mj_forward(m, d)
    assert A.headroom(env, 'o1', np.array([0., 0., 1.14])) > A.HEADROOM_MIN


def _ray_env(xml, states=None):
    from types import SimpleNamespace
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=m), data=SimpleNamespace(_data=d))),
                           states=states or {})


def test_g1d_finger_landing_sees_the_rim_beside_a_handle():
    import numpy as np
    from pamm.robots import g1d_assist as G
    env = _ray_env("""<mujoco><worldbody>
      <body name="o1_main" pos="0 0 1">
        <geom type="box" size="0.03 0.0075 0.01"/>
        <geom type="box" pos="0 0.065 0.02" size="0.04 0.035 0.05"/>
      </body>
      <body name="o2_main" pos="0.5 0 1"><geom type="box" size="0.03 0.0075 0.01"/></body>
      <body name="counter_main" pos="0 0 0.45"><geom type="box" size="1 1 0.45"/></body>
    </worldbody></mujoco>""")
    R = np.diag([1.0, -1.0, -1.0])      # closing along world y, the fingertips (site +z, the approach) pointing down
    # a measuring cup held by its handle: a finger's tip (0.972) comes down on the cup's rim (1.07) beside the handle
    assert abs(G.finger_landing(env, 'o1', np.array([0.0, 0.0, 1.0]), R, 0.1) - 0.098) < 1e-6
    # a bare handle: both fingers pass beside it; the counter under them is not the object
    assert G.finger_landing(env, 'o2', np.array([0.5, 0.0, 1.0]), R, 0.1) == -np.inf


def test_g1d_narrow_section_prefers_a_handle_to_a_wide_head():
    import numpy as np
    from pamm.robots import g1d_assist as G
    head = [(x, y, z) for x in np.linspace(-0.03, 0.03, 13) for y in np.linspace(-0.03, 0.03, 13) for z in (0.9, 0.95)]
    handle = [(x, y, z) for x in np.linspace(0.035, 0.17, 28) for y in np.linspace(-0.0105, 0.0105, 4) for z in (0.9, 0.92)]
    pts = np.array(head + handle)
    _, _, xy, width = G.narrow_section(pts, np.zeros(2))
    assert width > 0.055 and abs(xy[0]) < 0.02          # nearest the centre: across the brush head
    _, _, xy, width = G.narrow_section(pts, np.zeros(2), prefer_narrow=True)
    assert width < 0.025 and xy[0] > 0.03               # across the handle


def test_g1d_drop_spot_with_a_fallen_neighbour_is_taken():
    import numpy as np
    from pamm.robots import g1d_assist as G
    env = _ray_env("""<mujoco><worldbody>
      <body name="counter_main" pos="0 0 0.45"><geom type="box" size="1 1 0.45"/></body>
      <body name="o1_main" pos="0.5 0 0.92"><geom type="box" size="0.1 0.03 0.02"/></body>
      <body name="o3_main" pos="-2 0 1.3"><geom type="box" size="0.04 0.04 0.08"/></body>
    </worldbody></mujoco>""", states={'o1': {}, 'o3': {}})
    footprint = np.array([(x, y) for x in (-0.06, 0.0, 0.06) for y in (-0.06, 0.0, 0.06)])
    rise, floor = G.drop_blocked(env, 'o3', (0.5, 0.0), footprint, 1.25)
    assert abs(floor - 0.9) < 1e-6 and abs(rise - 0.04) < 1e-6     # a spray bottle lying where the pitcher comes down
    rise, _ = G.drop_blocked(env, 'o3', (0.65, 0.0), footprint, 1.25)
    assert abs(rise - 0.04) < 1e-6                                 # its end under the footprint's edge
    rise, floor = G.drop_blocked(env, 'o3', (-0.4, 0.0), footprint, 1.25)
    assert abs(rise) < 1e-6 and abs(floor - 0.9) < 1e-6            # a free counter


def test_observer_support_across_a_flush_stovetop_is_the_one_under_the_centre():
    from types import SimpleNamespace
    import numpy as np
    from pamm.interactive_observer import resolve_support

    def box(x0, x1, y0, y1, z):
        pts = np.array([(x, y, zz) for x in (x0, x1) for y in (y0, y1) for zz in (z - 0.05, z)])
        return SimpleNamespace(get_ext_sites=lambda all_points=True, relative=False: pts)
    env = SimpleNamespace(fixtures={'counter_1': box(0, 2, 0, 0.6, 0.92), 'stovetop': box(0.8, 1.4, 0.05, 0.55, 0.919)})
    owners = {'fixture:counter_1', 'fixture:stovetop'}
    heights = {'fixture:counter_1': [0.920, 0.920], 'fixture:stovetop': [0.919]}
    # A peeler spanning the counter and stovetop rests on the fixture under its centre.
    assert resolve_support(env, owners, heights, (0.75, 0.3)) == 'fixture:counter_1'
    assert resolve_support(env, owners, heights, (1.0, 0.3)) == 'fixture:stovetop'
    assert resolve_support(env, {'fixture:counter_1'}, heights, (5.0, 5.0)) == 'fixture:counter_1'
    # not flush, or partly on another object: undecided as before
    assert resolve_support(env, owners, {'fixture:counter_1': [0.92], 'fixture:stovetop': [0.97]}, (1.0, 0.3)) is None
    assert resolve_support(env, {'fixture:counter_1', 'object:o2'},
                           {'fixture:counter_1': [0.92], 'object:o2': [0.95]}, (0.75, 0.3)) is None
    assert resolve_support(env, set(), {}, (0.0, 0.0)) is None


def test_g1d_stand_search_turns_the_body_when_facing_the_target_plans_nothing(monkeypatch):
    import math
    from types import SimpleNamespace
    import numpy as np
    from pamm.robots import g1d_assist as G
    monkeypatch.setattr(G, 'reach_possible', lambda robot, xy, yaw, target: 0.0 if np.linalg.norm(np.asarray(xy) - target[:2]) < .6 else None)
    monkeypatch.setattr(G, '_shoulder_offsets', lambda robot: {0.0: np.zeros(3)})
    monkeypatch.setattr(G, 'route', lambda ctrl, a, b: ([b], None))
    robot = SimpleNamespace(base=lambda: (np.array([2., 0.]), 0.), d=SimpleNamespace(xpos={0: np.zeros(3)}), base_body=0,
                            body_contacts=lambda base, **k: [], side='right')
    target = np.array([0., 0., .9])
    seen = []

    def verify(xy, yaw, raised=False):
        facing = math.atan2(target[1] - xy[1], target[0] - xy[0])
        body = G._wrap(yaw - facing)
        seen.append(body)
        return body > 0.2, 'steep: out of reach'           # only with the right shoulder brought forward (turned left)
    found = G.find_stand(SimpleNamespace(ctrl=None), robot, target, None, None, .2, verify=verify)
    assert found['verified'] and found['body_turn'] > 0.2
    assert abs(G._wrap(found['yaw'] - math.atan2(-found['stand'][1], -found['stand'][0])) - found['body_turn']) < 1e-6
    assert abs(seen[0]) < 1e-9 and seen[1] > 0.2           # facing first, then the same stand turned
    robot.side = 'left'
    found = G.find_stand(SimpleNamespace(ctrl=None), robot, target, None, None, .2, verify=lambda xy, yaw, raised=False: (
        G._wrap(yaw - math.atan2(-xy[1], -xy[0])) < -0.2, 'out of reach'))
    assert found['verified'] and found['body_turn'] < -0.2   # the left arm turns the other way
