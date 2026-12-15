"""Manage operator control, checkpoints and recording branches."""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import json
import math
import os
from pathlib import Path
import time
import uuid

import numpy as np

from .collection_schedule import atomic_manifest
from .interactive_journal import Journal, Snapshot
from .robots import profile as robot_profile

PROTOCOL = "mm-human-session/1"
# Assist outcomes after which the recommended next assist may start by itself.
CHAIN_OUTCOMES = ("arrived", "grasped", "released", "tucked")
# Assist outcomes that count as "automation could not do this step". The same
# step failing twice is handed to the operator (the recommendation turns manual).
FAILED_OUTCOMES = {"base_jump": "底盘异常跳变", "missed": "没抓到", "blocked": "被挡住", "stuck": "卡住", "dropped": "中途掉落",
                   "timeout": "超时", "arm_limit": "手臂到了极限", "still_held": "没能松开", "rejected": "规划不出"}
ASSIST_LABELS = {"nav": "导航到站位", "grasp": "抓取物品", "place": "放下", "tuck": "收回行驶姿态", "move": "精细移动"}
MANUAL_AFTER_FAILURES = 2
STORAGE_PAUSE_WRITES, STORAGE_RESUME_WRITES = 512, 128
STORAGE_PAUSE_MIB, STORAGE_RESUME_MIB = 128, 32      # below the journal's 256 MiB hard cap
# Built-in background driver: it holds the lease under this owner, runs the
# recommended assists until the episode succeeds or needs a person, then parks
# (releases control, keeps the scene) for a human to take over.
BACKGROUND_OWNER = "__background__"
BACKGROUND_OPERATOR = "后台托管"
BACKGROUND_STALL_STEPS = 5000        # no home/stage progress for this long: park
BACKGROUND_MAX_RESTARTS = 5          # assists interrupted (memory, slow loop) in a row
BACKGROUND_RETRIES = 4
G1D_REGRASPS = 2                     # G1-D: grasps again after a drop, per object (another grip each time)
BACKGROUND_REPLANS = 6               # stages skipped (no spot at all) per session before parking
FLOOR_Z = .30                        # m: an object centre this low lies on the floor (out of the arm's reach)

AGENT_LEASE_TIMEOUT = 10.             # s without a heartbeat before an AI agent's control lease expires
LOCKED_TUCK_ERROR = .10               # m: a tuck that ended this far from the travel pose left the arm locked


# Collection difficulty is indexed by the number of objects in the request.
DIFFICULTY = {4: ('easy', '简单'), 5: ('normal', '普通'), 6: ('hard', '困难')}


def difficulty_record(manifest):
    """Difficulty label of an exported episode from its recorded request (or its object list)."""
    n = (manifest.get('request') or {}).get('n_tidy') or len(manifest.get('semantic_objects') or {}) or None
    level = DIFFICULTY.get(n)
    return dict(schema='mm-difficulty/1', n_objects=n, level=level[0] if level else None,
                label=level[1] if level else None)


def action_channels(raw):
    """Keep the environment's native ordering (including GR1's mode slot)."""
    low, high = list(raw["low"]), list(raw["high"])
    neutral = list(raw.get("neutral", [0.] * len(low)))
    channels = [dict(index=i, name=f"action_{i}", label=f"原生通道 {i}",
                     min=float(lo), max=float(hi), neutral=float(neutral[i]),
                     group="native", positive_keys=[], negative_keys=[], scale=.3)
                for i, (lo, hi) in enumerate(zip(low, high))]
    mappings = {
        "right": [("x", "机械臂前后", "w", "s"), ("y", "机械臂左右", "a", "d"),
                  ("z", "机械臂上下", "q", "e"), ("roll", "翻滚", "z", "x"),
                  ("pitch", "俯仰", "ArrowUp", "ArrowDown"), ("yaw", "偏航", "ArrowLeft", "ArrowRight")],
        "base": [("forward", "底盘前后", "w", "s"), ("lateral", "底盘左右", "a", "d"),
                 ("yaw", "底盘转向", "q", "e")],
        "torso": [("lift", "躯干升降", "r", "f")],
        "base_yaw": [("yaw", "底盘转向", "q", "e")],          # G1-D: base split around the arm selector
        "waist": [("pitch", "弯腰（前倾／直立）", "o", "l")],    # G1-D: waist pitch speed (H is an assist key)
    }
    for name, span in raw.get("splits", {}).items():
        start, stop = map(int, span)
        if not 0 <= start <= stop <= len(channels):
            raise ValueError("Native action split outside action bounds")
        group = "arm" if name == "right" else "gripper" if "gripper" in name else "base" if name.startswith("base") else name
        for offset, index in enumerate(range(start, stop)):
            channel = channels[index]
            channel.update(name=f"{name}_{offset}", label=f"{name} {offset}", group=group)
            if name in mappings and offset < len(mappings[name]):
                axis, label, positive, negative = mappings[name][offset]
                channel.update(name=f"{name}_{axis}", label=label,
                               positive_keys=[positive], negative_keys=[negative],
                               scale=.35 if name == "right" else .5)
            elif group == "gripper":
                channel.update(label="夹爪（正闭合／负张开）", scale=1.)
            elif group == "arm_select":
                channel.update(label="当前手臂（负：右臂／正：左臂）", scale=1.)
    mode_index = raw.get("mode_index", raw.get("control_mode_index"))
    if mode_index is None:
        for name in ("base_mode", "control_mode", "mode"):
            if name in raw.get("splits", {}):
                mode_index = int(raw["splits"][name][0]); break
    if mode_index is not None:
        channels[int(mode_index)].update(name="control_mode", label="目标参照（正：维持期望目标；非正：当前实测姿态增量）",
                                        group="control_mode", scale=1.)
    return {**raw, "channels": channels, "dimension": len(channels)}


def public_guidance(guidance, mode):
    if mode == "guided":
        return {key: value for key, value in guidance.items() if key != 'scores'}
    objects = [{key: item[key] for key in ("name", "display_name", "asset", "group", "home", "position", "is_home")
                if key in item} for item in guidance.get("objects", [])]
    source_map = guidance.get("map", {})
    location_map = {key: copy.deepcopy(source_map[key]) for key in ("robot", "fixtures", "bounds")
                    if key in source_map}
    location_map["objects"] = objects
    return dict(target_preference=guidance.get("target_preference", guidance.get("target")),
                step=guidance.get("step"), objects=objects, map=location_map,
                instruction="按目标偏好完成全部物品归位。此模式不显示规划与评分提示。")


@dataclass
class Branch:
    id: str
    parent: str | None = None
    root_step: int = 0
    actions: list = field(default_factory=list)
    checkpoints: dict = field(default_factory=dict)
    landmarks: list = field(default_factory=list)
    sealed: bool = False
    contact_responses: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)

    _PER_STEP = ('contact_responses', 'sources')

    def __getstate__(self):
        state = {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
        frozen = self.__dict__.get('_frozen')
        if self.sealed:
            key = (len(self.actions), len(self.checkpoints))
            if frozen is None or frozen.state.get('key') != key:
                frozen = Snapshot(dict(key=key, actions=_pack_actions(self.actions), checkpoints=dict(self.checkpoints),
                                       **{k: _runs(getattr(self, k, {})) for k in self._PER_STEP}))
                self.__dict__['_frozen'] = frozen
            state['actions'] = frozen
            state['checkpoints'] = None
            for name in self._PER_STEP:
                state[name] = None
        else:
            state['actions'] = _pack_actions(self.actions)
            for key in self._PER_STEP:
                state[key] = _runs(getattr(self, key, {}))
        state['_packed'] = 2
        return state

    def __setstate__(self, state):
        state = dict(state)
        if state.pop('_packed', None) == 2:
            packed = state['actions']
            if isinstance(packed, Snapshot):
                # The journal fills external objects only after the outer
                # unpickle returns: expand in materialize() (called by recover).
                self.__dict__['_frozen'] = packed
                state['actions'] = None
            else:
                state['actions'] = _unpack_actions(packed)
                for key in self._PER_STEP:
                    state[key] = _unruns(state[key])
        self.__dict__.update(state)


def materialize(branch):
    """Expand a sealed branch loaded from the journal (see Branch.__setstate__)."""
    frozen = branch.__dict__.get('_frozen')
    if branch.actions is None and frozen is not None:
        data = frozen.state
        branch.actions = _unpack_actions(data['actions'])
        branch.checkpoints = dict(data['checkpoints'])
        for key in Branch._PER_STEP:
            setattr(branch, key, _unruns(data[key]))
    return branch


def _pack_actions(actions):
    return np.stack(actions).astype(np.float32) if len(actions) else np.zeros((0, 12), np.float32)


def _unpack_actions(array):
    return [row.copy() for row in np.asarray(array, np.float32)]


def _runs(mapping):
    """{step: value} -> [[start, stop, value], ...] over consecutive equal values."""
    runs = []
    for step in sorted(mapping):
        value = mapping[step]
        if runs and runs[-1][1] == step and runs[-1][2] == value:
            runs[-1][1] = step + 1
        else:
            runs.append([step, step + 1, value])
    return runs


def _unruns(runs):
    return {step: value for start, stop, value in (runs or []) for step in range(start, stop)}


def base_jump_report(trajectory_path, limit):
    """Report base displacements above the per-step limit or a read error."""
    try:
        with np.load(trajectory_path, allow_pickle=False) as data:
            xy = np.asarray(data['state'][:, 8:10], float)
    except (OSError, KeyError, ValueError) as exc:
        return dict(checked=False, error=repr(exc)[:200])
    moved = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    over = np.nonzero(moved > limit)[0]
    if not len(over):
        return None
    return dict(checked=True, steps_over=int(len(over)), first_step=int(over[0]), last_step=int(over[-1]),
                max_step_m=round(float(moved.max()), 3), limit_m=limit)


class InteractiveSession:
    """Single-owner simulation clock, lease, input validation, and TAS history."""
    def __init__(self, env, output_root, *, session_id=None, nickname="operator",
                 mode="guided", checkpoint_interval=20, heartbeat_timeout=2., clock=time.monotonic,
                 nas_root=None, max_branches=64, recover=False, async_journal=False):
        if mode not in ("guided", "unguided"):
            raise ValueError("mode must be guided or unguided")
        self.env, self.clock, self.mode = env, clock, mode
        self.id = session_id or uuid.uuid4().hex
        self.nickname = nickname
        self.directory = Path(output_root) / self.id
        self.directory.mkdir(parents=True, exist_ok=recover)
        self.journal = Journal(self.directory, async_io=async_journal)
        self.interval = int(checkpoint_interval)
        if self.interval < 1:
            raise ValueError("checkpoint interval must be positive")
        self.max_branches = int(max_branches)
        self.heartbeat_timeout = heartbeat_timeout
        self.nas_root = nas_root
        self.metadata = action_channels(env.action_metadata())
        self.neutral = np.asarray(self.metadata["neutral"], dtype=np.float32)
        self.action = self.neutral.copy()
        self.control_profile = 'native'
        self.low, self.high = np.asarray(self.metadata["low"]), np.asarray(self.metadata["high"])
        self.gripper = [row["index"] for row in self.metadata["channels"] if row["group"] == "gripper"]
        branch = Branch("b0000", checkpoints={0: Snapshot(env.checkpoint())})
        self.branches = {branch.id: branch}
        self.branch_id, self.step_number = branch.id, 0
        self.owner = None
        self.status_revision = 0
        self.operator = nickname
        self.operator_kind, self.operator_model = 'human', None
        self.last_seq = -1
        self.last_heartbeat = self.clock()
        self.paused, self.speed, self.pending_steps = True, 1., 0
        self.finished = False
        self.audit = []
        self.export_count = 0
        self.closed = False
        self.abandoned = False
        self.view = dict(enabled=True, side='left', zoom=1., frozen=False, target=None)
        self._closing_start = None
        self._last_phase = None
        self.assist = None
        self.last_assist = None
        # Guided sessions start the recommended next assist as soon as one
        # succeeds; the operator stops the chain with Space / Esc / any key.
        self.auto_chain = mode == 'guided'
        self._chain_seen = set()
        self._assist_failures, self._manual_steps = {}, {}
        self.background = self.last_background = None
        # Where the running/last assist started (step, branch, kind, params): the rewind point of a retry.
        self._assist_origin = None
        self._bg_retries = {}
        # The operator page asks to pause after each object reaches home and
        # offers to hand the rest to the background (command home_pause).
        self.pause_on_home = False
        self._home_pause = None
        self._progress_events = 0
        self.disposition_path = self.directory / 'disposition.json'
        if recover:
            self.recover()
            return
        self.record_event("created", mode=mode, attachment="disabled", operator=nickname,
                          provenance="planner_guided_editable" if mode == "guided" else "unprompted_editable")
        self._save_disposition()
        self.persist()

    def _save_disposition(self):
        atomic_manifest(self.disposition_path, dict(schema='mm-human-disposition/1',
            session_id=self.id, abandoned=self.abandoned, updated_at=time.time(),
            status='abandoned' if self.abandoned else 'active'))

    @property
    def branch(self):
        return self.branches[self.branch_id]

    def record_event(self, event, **data):
        row = dict(event=event, wall_time=time.time(), branch_id=self.branch_id,
                   step=self.step_number, **data)
        self.audit.append(row)
        self.journal.append_event(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        return row

    def expire_lease(self):
        if self.owner == BACKGROUND_OWNER:
            return False                    # the driver is its own controller
        timeout = self.heartbeat_timeout
        if getattr(self, 'operator_kind', 'human') == 'agent':
            timeout = max(timeout, AGENT_LEASE_TIMEOUT)
        if self.owner is not None and self.clock() - self.last_heartbeat > timeout:
            self.pause("heartbeat_timeout")
            self.record_event("lease_expired", operator=self.operator)
            self.owner = None
            self.persist()
            return True
        return False

    def acquire(self, owner, operator=None, *, takeover=False):
        self.expire_lease()
        operator = str(operator or self.nickname).strip()[:80]
        background = getattr(self, 'background', None)
        if background and background.get('state') in ('running', 'parked'):
            # Any operator may take a background session over, running or parked.
            if self.owner == BACKGROUND_OWNER:
                self.end_assist('operator_takeover')
                self.owner = None
            self.last_background = dict(background, taken_over_by=operator, taken_over_step=self.step_number)
            self.background = None
            self.record_event('background_takeover', operator=operator, code=background.get('code'),
                              state=background.get('state'))
        if self.owner is not None and self.owner != owner:
            if not takeover or operator != self.operator:
                return False
            self.pause("controller_handoff")
            self.record_event("lease_handoff", operator=operator)
        self.owner = owner
        self.operator = operator
        self.operator_kind, self.operator_model = 'human', None
        self.last_seq = -1
        self.last_heartbeat = self.clock()
        self.pause("controller_connected")
        self.record_event("lease_acquired", operator=self.operator)
        return True

    def release(self, owner):
        if self.owner != owner:
            return
        self.pause("controller_disconnected")
        self.record_event("lease_released", operator=self.operator)
        self.owner = None
        self.persist()

    def end_assist(self, outcome=None):
        """Close the running assist segment and keep its gripper command."""
        assist = getattr(self, 'assist', None)
        if assist is None:
            return None
        self.assist = None
        if outcome is not None and assist.outcome is None:
            assist.outcome = outcome
        self.action = self.neutral.copy()
        self.action[self.gripper] = assist.grip
        self.control_profile = 'keyboard_hold_v1'
        self.last_assist = assist.describe()
        self.record_event('assist_end', **self.last_assist)
        self._note_outcome(getattr(self, '_assist_signature', None), self.last_assist.get('kind'),
                           self.last_assist.get('outcome'))
        return self.last_assist

    def _note_outcome(self, signature, kind, outcome, reason=None):
        """Count failures per step; the second failure hands the step to the operator."""
        if signature is None:
            return
        failures = getattr(self, '_assist_failures', {})
        self._assist_failures = failures
        if outcome in CHAIN_OUTCOMES:
            failures.pop(signature, None)
            return
        if outcome not in FAILED_OUTCOMES:
            return
        failures[signature] = failures.get(signature, 0) + 1
        if failures[signature] >= MANUAL_AFTER_FAILURES:
            why = FAILED_OUTCOMES[outcome] + ('：' + reason if reason else '')
            self._hand_over(signature, '托管「%s」在这一步已连续 %d 次没成功（%s），请您手动完成这一步；做完后会继续给推荐'
                            % (ASSIST_LABELS.get(kind, kind), failures[signature], why))

    def _hand_over(self, signature, reason):
        manual = getattr(self, '_manual_steps', {})
        self._manual_steps = manual
        if signature not in manual:
            manual[signature] = reason
            self.record_event('manual_handover', reason=reason, kind=signature[1], align=signature[2])

    def _reset_handover(self):
        self._chain_seen = set()
        self._assist_failures, self._manual_steps = {}, {}

    def _decision_tag(self):
        """Identify the planner decision that produced the current request."""
        decisions = getattr(getattr(self.env, 'planner', None), 'decisions', None) or []
        return (decisions[-1] or {}).get('decision_id') if decisions else None

    def _request_key(self):
        return '%r#%s' % (getattr(self.env, '_request', None), self._decision_tag())

    def _chain_signature(self, kind, params):
        observer = getattr(self.env, 'observer', None)
        align = (params or {}).get('align')
        if isinstance(align, (list, tuple)):
            align = tuple(round(float(v), 3) for v in align)  # a put-down point [x, y] (agents): hashable
        key = (self._request_key(), kind, align, getattr(observer, 'held', None))
        exclude = tuple(sorted(tuple(round(float(v), 2) for v in list(e)[:2]) for e in (params or {}).get('exclude') or ()))
        return key + (exclude,) if exclude else key

    def _chain_next(self, done):
        """Start the recommended assist after a successful one. A failed
        assist, a rejected plan, or a recommendation of the same kind again
        (it would loop on the same spot) pauses for the operator instead.
        Returns 'repeat' when the recommendation was already run for the same
        request and grip without the object reaching home or the staging point
        (e.g. a stage drop that does not count, then grasp again)."""
        if not getattr(self, 'auto_chain', False) or self.mode != 'guided' or self.finished or not done:
            return False
        if done.get('outcome') not in CHAIN_OUTCOMES:
            return False
        rec = self._recommendation()
        if not rec or not rec.get('kind') or rec['kind'] == done.get('kind'):
            return False
        seen = getattr(self, '_chain_seen', set())
        signature = self._chain_signature(rec['kind'], rec.get('params'))
        if signature in seen:
            self.record_event('chain_stopped', reason='repeat', kind=rec['kind'], params=rec.get('params') or {})
            self._hand_over(signature, '同一步托管刚做过一次但没有进展（例如放下后没算作暂存或归位），请您手动完成这一步；做完后会继续给推荐')
            return 'repeat'
        try:
            self.start_assist(rec['kind'], rec.get('params'), chained=True)
        except ValueError:
            return False
        return True

    def start_assist(self, kind, params=None, chained=False, driver=None):
        from .assist import AssistError
        if self.finished:
            raise ValueError('Episode terminated; seek an earlier step to continue')
        if not hasattr(self.env, 'keyboard_action'):
            raise ValueError('Environment does not support assisted control')
        self.end_assist('replaced')
        params = dict(params or {})
        if self.gripper:
            params.setdefault('gripper', float(self.action[self.gripper][0]))
        signature = self._chain_signature(kind, params)
        try:
            self.assist = self._robot().assists().create(self.env, kind, params)
        except AssistError as exc:
            self.last_assist = dict(kind=kind, outcome='rejected', detail=dict(reason=str(exc)), steps=0)
            self.record_event('assist_rejected', kind=kind, reason=str(exc))
            self._note_outcome(signature, kind, 'rejected', str(exc))
            raise ValueError(str(exc)) from exc
        self._assist_signature = signature
        self._assist_origin = dict(step=self.step_number, branch=self.branch_id, kind=kind, params=dict(params),
                                   request=self._request_key())
        if not chained:
            self._chain_seen = set()
        self._chain_seen = getattr(self, '_chain_seen', set()) | {self._chain_signature(kind, params)}
        self.paused, self.pending_steps = False, 0
        extra = dict(chained=True) if chained else {}
        if driver:
            extra['driver'] = driver
        self.record_event('assist_start', kind=kind, params=params, plan=self.assist.describe(), **extra)

    # ---- built-in background driver ---------------------------------------
    def _homed(self):
        """Objects at home. While an object settles its home flag is briefly
        unknown (None); the last physical event of this branch then decides."""
        states = getattr(self.env, 'states', None) or {}
        last = {}
        for row in getattr(self.branch, 'landmarks', []) if self.branches else []:
            if row.get('physical') and row.get('obj') and row['step'] <= self.step_number:
                last[row['obj']] = row['kind']
        count = 0
        for name, state in states.items():
            home = state.get('home')
            count += bool(home) if home is not None else last.get(name) == 'home'
        return count, len(states)

    def _succeeded(self):
        return bool(getattr(self.env, '_terminated', False))

    def start_background(self, by=None):
        """Hand control to the built-in driver (a human hand-off or the scheduler)."""
        if self.mode != 'guided':
            raise ValueError('无引导模式不能交给后台')
        if self.closed:
            raise ValueError('会话已结束')
        if self.finished and not self._succeeded():
            raise ValueError('本条已停止（没有全部归位），请先回退再交给后台')
        self.end_assist('handed_to_background')
        previous = self.operator
        homed, total = self._homed()
        self.background = dict(state='running', by=str(by or previous)[:80], since_step=self.step_number,
                               progress_step=self.step_number, progress_events=self._progress_events,
                               homed=homed, objects=total, started_at=time.time(), restarts=0)
        self.last_assist = None
        self._chain_seen = set()
        self.owner, self.operator = BACKGROUND_OWNER, BACKGROUND_OPERATOR
        self.last_seq, self.last_heartbeat = -1, self.clock()
        self.paused, self.pending_steps = True, 0
        self.pause_reason = 'background_start'
        self._home_pause = None
        self.record_event('background_start', by=self.background['by'], previous_operator=previous, homed=homed)
        self.persist()

    def background_step(self, resources_ok=True):
        """One decision of the driver, called by the worker before each tick.
        Returns None while it keeps driving, 'success' when the episode is done
        (the worker saves it), or the code of the reason it parked."""
        bg = getattr(self, 'background', None)
        if not bg or bg.get('state') != 'running' or self.closed:
            return None
        self.last_heartbeat = self.clock()
        if self._progress_events != bg['progress_events']:
            bg.update(progress_events=self._progress_events, progress_step=self.step_number)
        if self.finished:
            if self._succeeded():
                homed, total = self._homed()
                bg.update(state='done', homed=homed, objects=total, done_step=self.step_number)
                self.last_background = dict(bg)
                self.record_event('background_done', homed=homed)
                return 'success'
            return self._park('stopped', '本条在第 %d 步停止（%s），需要人回退处理'
                              % (self.step_number, getattr(self.env, 'end_reason', None) or '环境结束'))
        if self.assist is not None or not self.paused or self.pending_steps:
            return None
        if getattr(self, '_storage_wait', False):
            io = self.journal.io_status()
            if io['pending_writes'] < STORAGE_RESUME_WRITES and io['pending_bytes'] < STORAGE_RESUME_MIB * 1024**2:
                self._storage_wait = False
        if not resources_ok or getattr(self, '_storage_wait', False):
            return None
        last = self.last_assist or {}
        outcome = str(last.get('outcome'))
        if self.pause_reason == 'chain_repeat':
            # A put-down that did not count as staged/home: put it down another way.
            if self._background_retry(dict(last, outcome='repeat'), 'repeat'):
                return None
            rec = self._recommendation() or {}
            return self._park('repeat', (rec.get('reason') or '同一步托管重复但没有进展') + self._retry_note(last))
        if outcome in FAILED_OUTCOMES:
            if (outcome == 'rejected' and last.get('kind') == 'nav' and self._robot().drive_refuses_floor_objects
                    and getattr(getattr(self.env, 'observer', None), 'held', None) is None):
                rec = self._recommendation() or {}
                if rec.get('object') and self._floor_rescue(rec):
                    return None
            if self._background_retry(last, 'failed'):
                return None
            reason = (last.get('detail') or {}).get('reason')
            return self._park('assist_failed', '托管「%s」没有成功（%s%s）%s' % (
                ASSIST_LABELS.get(last.get('kind'), last.get('kind')), FAILED_OUTCOMES[outcome],
                '：' + reason if reason and outcome == 'rejected' else '', self._retry_note(last)))
        rec = self._recommendation()
        if rec is None:
            if self._floor_rescue_any():
                return None
            states = getattr(self.env, 'states', None) or {}
            if (getattr(self.env, '_request', None) is None and any(not s.get('home') for s in states.values())
                    and self._background_replan(dict(reason='没有下一步推荐，但还有物品没归位'))):
                return None
            return self._park('no_recommendation', '没有可执行的下一步推荐')
        if not rec.get('kind') and rec.get('replan') and self._background_replan(rec):
            return None
        if not rec.get('kind'):
            return self._park('manual', '%s：%s' % (rec.get('label') or '需要人处理', rec.get('reason') or ''))
        if self.step_number - bg['progress_step'] > self._stall_steps():
            return self._park('no_progress', '后台已经 %d 步没有新的归位或暂存' % (self.step_number - bg['progress_step']))
        if (rec.get('kind') == 'grasp' or (rec.get('kind') == 'nav' and self._robot().drive_refuses_floor_objects
                                           and getattr(getattr(self.env, 'observer', None), 'held', None) is None)) \
                and self._floor_rescue(rec):
            return None
        interrupted = outcome.startswith('interrupted')
        if interrupted:
            bg['restarts'] = bg.get('restarts', 0) + 1
            if bg['restarts'] > BACKGROUND_MAX_RESTARTS:
                return self._park('interrupted', '托管连续被打断（%s）' % outcome.split(':', 1)[-1])
        else:
            bg['restarts'] = 0
        if not interrupted and self._chain_signature(rec['kind'], rec.get('params')) in self._chain_seen:
            if self._background_retry(dict(last, outcome='repeat'), 'repeat'):
                return None
            return self._park('repeat', '同一步托管刚做过一次但没有进展（例如放下后没算作暂存或归位）' + self._retry_note(last))
        try:
            self.start_assist(rec['kind'], rec.get('params'), chained=True, driver='background')
        except ValueError as exc:
            failed = dict(kind=rec['kind'], outcome='rejected', detail=dict(reason=str(exc)))
            self._assist_origin = dict(step=self.step_number, branch=self.branch_id, kind=rec['kind'],
                                       params=dict(rec.get('params') or {}),
                                       request=self._request_key())
            if self._background_retry(failed, 'rejected'):
                return None
            return self._park('assist_failed', '托管「%s」规划不出：%s%s' % (
                ASSIST_LABELS.get(rec['kind'], rec['kind']), exc, self._retry_note(failed)))
        return None

    def _lineage_start(self, before, kind, obj=None):
        """The latest 'assist_start' of ``kind`` (for ``obj``) on the current branch's history before step ``before``."""
        # A branch shares its parent's history up to and including its root step; an assist started right at
        # a rewind point is journaled on the parent (the fork happens at the next step), latest entry wins.
        limits, branch, limit = {}, self.branch, self.step_number
        while branch is not None:
            limits[branch.id] = limit
            limit = branch.root_step
            branch = self.branches.get(branch.parent) if branch.parent else None
        for event in reversed(self.audit):
            if (event.get('event') == 'assist_start' and kind in (None, event.get('kind'))
                    and event.get('branch_id') in limits and event.get('step', 0) <= limits[event['branch_id']]
                    and event.get('step', 0) < before
                    and (obj is None or (event.get('params') or {}).get('object') in (obj, None))):
                return event
        return None

    def _restand_other(self, failed, origin, grasp_key):
        """Retry the grasp from an alternative stance after exhausting the current stance's variants."""
        kind = failed.get('kind') or 'grasp'
        obj = (failed.get('detail') or {}).get('object') or (origin.get('params') or {}).get('object')
        start = self._lineage_start(int(origin['step']) + 1, 'nav')
        if start is None or not obj:
            return False
        saved = self._assist_origin
        self._assist_origin = dict(step=int(start['step']), branch=start['branch_id'], kind='nav',
                                   params={k: v for k, v in (start.get('params') or {}).items()
                                           if k not in ('retry', 'stand_rank', 'max_replans', 'heading', 'settle_radius')},
                                   request='restand:%s' % obj)
        self.record_event('background_restand', obj=obj, failed=failed.get('outcome'), kind=kind,
                          nav_step=int(start['step']))
        if not self._background_retry(dict(kind='nav', outcome='restand', detail=dict(object=obj)), 'restand'):
            self._assist_origin = saved
            return False
        self._bg_retries.pop(grasp_key, None)           # its variants again from the new stand
        self._chain_seen = {sig for sig in getattr(self, '_chain_seen', set()) if sig[1] != kind}
        return True

    def lineage_assist_starts(self, n=8):
        """Return the last n assist starts on this branch, including step, kind, object and driver."""
        limits, branch, limit = {}, self.branch, self.step_number
        while branch is not None:
            limits[branch.id] = limit
            limit = branch.root_step
            branch = self.branches.get(branch.parent) if branch.parent else None
        rows = {}
        for event in self.audit:
            if (event.get('event') == 'assist_start' and event.get('branch_id') in limits
                    and event.get('step', 0) <= limits[event['branch_id']]):
                detail = (event.get('plan') or {}).get('detail') or {}
                rows[event.get('step', 0)] = dict(step=event.get('step', 0), kind=event.get('kind'),
                                                  object=(event.get('params') or {}).get('object') or detail.get('object'),
                                                  driver=event.get('driver'))
        return [rows[k] for k in sorted(rows)][-n:]

    def _regrasp(self, obj, before, cause):
        """Rewind to the grasp that picked ``obj`` up and grasp it differently (it fell later)."""
        from .assist import GRASP_CHOICE_KEYS
        start = self._lineage_start(before, 'grasp', obj)
        if start is None:
            return False
        used = {k: v for k, v in (start.get('params') or {}).items() if k != 'retry'}
        self._assist_origin = dict(step=int(start['step']), branch=start['branch_id'], kind='grasp',
                                   params={k: v for k, v in used.items() if k not in GRASP_CHOICE_KEYS},
                                   request='regrasp:%s' % obj)
        if self._robot().regrasp_replans_grip and self._regrasp_from_stand(obj, cause):
            return True
        return self._background_retry(dict(kind='grasp', outcome='dropped', tried=[used]), cause)

    def _regrasp_from_stand(self, obj, cause):
        """Replan the G1-D grip from the current base stance."""
        counts = self._g1d_regrasps = getattr(self, '_g1d_regrasps', {})
        if counts.get(obj, 0) >= G1D_REGRASPS or len(self.branches) >= self.max_branches - 1:
            return False
        counts[obj] = counts.get(obj, 0) + 1
        origin = dict(self._assist_origin)
        try:
            self.seek(int(origin['step']), origin['branch'])
            self.record_event('background_retry', kind='grasp', attempt=counts[obj], failed='dropped', cause=cause,
                              rewound_to=int(origin['step']), variant=dict(regrasp=counts[obj]))
            self.start_assist('grasp', dict(origin['params'], retry=counts[obj]), chained=True, driver='background')
        except ValueError as exc:
            self.record_event('background_retry_rejected', kind='grasp', attempt=counts[obj], reason=str(exc)[:200])
            self._assist_origin = origin
            return False
        self._assist_origin.update(params=dict(origin['params']), request=origin['request'])
        return True

    def _lineage_stands(self, obj):
        """Stands that drives for ``obj`` ended at on the current branch history (G1-D nav detail 'stand')."""
        limits, branch, limit = {}, self.branch, self.step_number
        while branch is not None:
            limits[branch.id] = limit
            limit = branch.root_step
            branch = self.branches.get(branch.parent) if branch.parent else None
        stands = []
        for event in self.audit:
            detail = event.get('detail') or {}
            if (event.get('event') == 'assist_end' and event.get('kind') == 'nav' and detail.get('object') == obj
                    and detail.get('stand') is not None and event.get('branch_id') in limits
                    and event.get('step', 0) <= limits[event['branch_id']] and detail['stand'] not in stands):
                stands.append(detail['stand'])
        return stands

    def _restand(self, failed, origin):
        """Rewind and navigate to another stand for a new grasp or placement plan."""
        obj = (failed.get('detail') or {}).get('object') or (origin.get('params') or {}).get('object')
        start = self._lineage_start(int(origin['step']) + 1, 'nav')
        stands = self._lineage_stands(obj) if obj else []
        if obj and not stands:
            here = self._base_xy()
            self._assist_origin = dict(step=self.step_number, branch=self.branch_id, kind='nav', params=dict(object=obj),
                                       request='restand:%s' % obj)
            self.record_event('background_restand', obj=obj, failed=failed.get('outcome'), kind=failed.get('kind'),
                              stands=[here], from_here=True)
            return self._background_retry(dict(kind='nav', outcome='restand', detail=dict(stands=[here], object=obj)),
                                          'restand')
        if start is None or not stands:
            return False
        self._assist_origin = dict(step=int(start['step']), branch=start['branch_id'], kind='nav',
                                   params={k: v for k, v in (start.get('params') or {}).items()
                                           if k not in ('retry', 'exclude', 'stand_try')},
                                   request='restand:%s' % obj)
        self.record_event('background_restand', obj=obj, failed=failed.get('outcome'), kind=failed.get('kind'),
                          stands=stands)
        return self._background_retry(dict(kind='nav', outcome='restand', detail=dict(stands=stands, object=obj)),
                                      'restand')

    def _robot(self):
        return robot_profile.of(self.env)

    def _base_xy(self):
        return self._robot().base_xy(self.env)

    def _assist_end_after(self, start):
        """The assist_end that closed the assist begun by audit event ``start`` (same kind, at or after its step)."""
        seen = False
        for event in self.audit:
            if event is start:
                seen = True
                continue
            if seen and event.get('event') == 'assist_end' and event.get('kind') == start.get('kind'):
                return event
            if seen and event.get('event') == 'assist_start':
                return None
        return None

    def _retuck(self, origin):
        """Retract the arm before retrying a grasp at the elbow limit."""
        start = self._lineage_start(int(origin['step']) + 1, 'tuck')
        if start is None:
            return False
        while True:
            end = self._assist_end_after(start)
            if end is None or float((end.get('detail') or {}).get('travel_pose_error_m') or 0.) < LOCKED_TUCK_ERROR:
                break
            earlier = self._lineage_start(int(start['step']), 'tuck')
            if earlier is None:
                break
            end_earlier = self._assist_end_after(earlier)
            if end_earlier is None or float((end_earlier.get('detail') or {}).get('travel_pose_error_m') or 0.) < LOCKED_TUCK_ERROR:
                break
            start = earlier
        key_origin = dict(step=int(start['step']), branch=start['branch_id'], kind='tuck',
                          params={k: v for k, v in (start.get('params') or {}).items() if k != 'retry'},
                          request='retuck:%s' % start['step'])
        if getattr(self, '_bg_retries', {}).get(self._retry_key(key_origin), 0):
            return False
        self._assist_origin = key_origin
        self.record_event('background_retuck', tuck_step=start['step'])
        return self._background_retry(dict(kind='tuck', outcome='locked'), 'retuck')

    def _floor_rescue(self, rec):
        """Restore a previous assist boundary to recover a target that fell to the floor."""
        name = rec.get('object') or (rec.get('params') or {}).get('object')
        position = ((getattr(self.env, 'states', None) or {}).get(name) or {}).get('pos')
        if position is None or float(position[2]) > FLOOR_Z:
            return False
        takes = [r for r in getattr(self.branch, 'landmarks', []) if r.get('kind') == 'take' and r.get('obj') == name
                 and r['step'] <= self.step_number]
        if not takes:
            return False
        self.record_event('background_floor_rescue', obj=name, z=float(position[2]), take_step=takes[-1]['step'])
        return self._regrasp(name, takes[-1]['step'] + 1, 'floor')

    def _floor_rescue_any(self):
        """Look for a fallen target when the planner has no next action."""
        for name, state in sorted((getattr(self.env, 'states', None) or {}).items()):
            if not state.get('home') and self._floor_rescue(dict(object=name)):
                return True
        return False

    def _background_replan(self, rec):
        """Ask the planner for another action when a staging target is unavailable."""
        count = getattr(self, '_bg_replans', 0)
        if count >= BACKGROUND_REPLANS or not hasattr(self.env, 'replan'):
            return False
        self._bg_replans = count + 1
        self._fork_if_needed()
        self.env.replan()
        self.branch.checkpoints[self.step_number] = Snapshot(self.env.checkpoint())
        self.record_event('replan', reason=('background: ' + str(rec.get('reason') or ''))[:200])
        return True

    def _retry_key(self, origin):
        return '%s|%s|%s' % (origin.get('request'), origin.get('kind'), (origin.get('params') or {}).get('align'))

    def _retry_note(self, failed):
        origin = getattr(self, '_assist_origin', None) or {}
        count = getattr(self, '_bg_retries', {}).get(self._retry_key(origin), 0) if origin.get('kind') == failed.get('kind') else 0
        return '（后台已回退并换方式重试 %d 次）' % count if count else ''

    def _background_retry(self, failed, cause):
        """Rewind to the start of the failed assist and try its next parameter set."""
        origin = getattr(self, '_assist_origin', None)
        kind = failed.get('kind')
        if not origin or origin.get('kind') != kind:
            return False
        from .assist import attempt_signature
        robot = self._robot()
        retries = self._bg_retries = getattr(self, '_bg_retries', {})
        key = self._retry_key(origin)
        detail = failed.get('detail') or {}
        if kind == 'nav' and robot.plans_bound_to_stand:
            seen = self._bg_stands = getattr(self, '_bg_stands', {})
            stands = seen.setdefault(key, [])
            for stand in list(detail.get('stands') or []) + ([detail['stand']] if detail.get('stand') is not None else []):
                if list(stand) not in stands:
                    stands.append(list(stand))
            failed = dict(failed, detail=dict(detail, stands=[list(x) for x in stands]))
        if (kind == 'grasp' and failed.get('outcome') == 'arm_limit' and cause not in ('retuck', 'restand')
                and (failed.get('steps') or 0) <= 2 and float(detail.get('elbow_margin_rad', 1.)) < .02
                and self._retuck(origin)):
            return True
        variants = robot.assists().retry_variants(kind, str(failed.get('outcome')), failed.get('detail') or {})
        base = {k: v for k, v in (origin.get('params') or {}).items() if k != 'retry'}
        tried = {attempt_signature(base)} | {attempt_signature(t) for t in failed.get('tried') or ()}
        tried |= {attempt_signature(dict(base, **v)) for v in variants[:retries.get(key, 0)]}
        while True:
            count = retries.get(key, 0)
            if count >= min(BACKGROUND_RETRIES, len(variants)) or len(self.branches) >= self.max_branches - 1:
                obj = (failed.get('detail') or {}).get('object')
                obj = obj or robot.dropped_object(self.env, origin)
                if (failed.get('outcome') == 'dropped' and (kind in ('nav', 'tuck') or (kind == 'place' and robot.regrasp_after_put_down_drop))
                        and obj and cause != 'drop_escalation' and len(self.branches) < self.max_branches - 1):
                    done = self._regrasp(obj, int(origin['step']) + 1, 'drop_escalation')
                    if done or kind != 'place':
                        return done
                if (kind in ('grasp', 'place') and cause != 'restand' and len(self.branches) < self.max_branches - 1
                        and robot.plans_bound_to_stand):
                    return self._restand(failed, origin)
                obj = obj or (origin.get('params') or {}).get('object') or getattr(
                    getattr(self.env, 'observer', None), 'held', None)
                if (failed.get('outcome') == 'still_held' and kind == 'place' and obj and cause != 'hang_escalation'
                        and len(self.branches) < self.max_branches - 1):
                    return self._regrasp(obj, int(origin['step']) + 1, 'hang_escalation')
                if (kind in ('grasp', 'place') and failed.get('outcome') in ('missed', 'blocked') and cause not in ('restand',)
                        and robot.restand_other_after_missed
                        and len(self.branches) < self.max_branches - 1 and self._restand_other(failed, origin, key)):
                    return True
                return False
            retries[key] = count + 1
            variant = variants[count]
            params = dict(base, **variant, retry=count + 1)
            if attempt_signature(params) in tried:
                self.record_event('background_retry_skipped', kind=kind, attempt=count + 1, variant=variant)
                continue
            tried.add(attempt_signature(params))
            step, branch = int(origin['step']), origin.get('branch') or self.branch_id
            if step != self.step_number or branch != self.branch_id:
                try:
                    self.seek(step, branch)
                except ValueError as exc:
                    self.record_event('background_retry_rejected', kind=kind, attempt=count + 1,
                                      reason='seek: ' + str(exc)[:200])
                    return False
            try:
                self.record_event('background_retry', kind=kind, attempt=count + 1, failed=failed.get('outcome'),
                                  cause=cause, rewound_to=step, variant=variant)
                self.start_assist(kind, params, chained=True, driver='background')
                # start_assist recorded the rewound start as the origin; keep the identity of the step being
                # retried (its base parameters and retry key), so the next failure counts against the same budget.
                self._assist_origin.update(params=dict(origin.get('params') or {}), request=origin.get('request'))
                return True
            except ValueError as exc:
                self.record_event('background_retry_rejected', kind=kind, attempt=count + 1, reason=str(exc)[:200])
                failed = dict(failed, outcome='rejected', detail=dict(reason=str(exc)))
                origin = dict(origin, step=self.step_number, branch=self.branch_id)
                self._assist_origin = origin

    def _stall_steps(self):
        """Scale the stall budget by the control rate and the robot's driving speed."""
        hz = float(getattr(getattr(self.env, 'env', None), 'control_freq', 20) or 20)
        return int(BACKGROUND_STALL_STEPS * max(1.0, hz / 20.0) * robot_profile.of(self.env).stall_factor)

    def _park(self, code, reason):
        """Stop driving and wait for a person: release control, keep the scene."""
        bg = self.background
        self.end_assist('background_parked')
        homed, total = self._homed()
        origin = getattr(self, '_assist_origin', None) or {}
        bg.update(state='parked', code=code, reason=str(reason)[:300], parked_step=self.step_number,
                  parked_at=time.time(), homed=homed, objects=total,
                  failed_step_started_at=origin.get('step'))
        self.last_background = dict(bg)
        self.owner = None
        self.pause('background_parked')
        self.record_event('background_park', code=code, reason=bg['reason'], homed=homed)
        self.persist()
        return code

    def pause(self, reason="user"):
        self.pause_reason = reason
        if getattr(self, 'assist', None) is not None and reason != 'assist_done':
            self.end_assist('episode_end' if reason == 'environment_terminated' else 'interrupted:' + str(reason))
        was_active = not self.paused or self.pending_steps
        self.paused, self.pending_steps = True, 0
        held = self.action[self.gripper].copy()
        self.action = self.neutral.copy()
        self.action[self.gripper] = held
        if was_active or reason != "user":
            self.record_event("pause", reason=reason)

    def _validate_action(self, action):
        value = np.asarray(action, dtype=np.float32)
        if value.shape != self.neutral.shape or not np.all(np.isfinite(value)):
            raise ValueError("Action must be a finite vector of the native dimension")
        if np.any(value < self.low) or np.any(value > self.high):
            raise ValueError("Native action outside declared bounds")
        return value.copy()

    def _input_profile(self, message):
        profile = message.get('control_profile', 'native')
        if profile not in ('native', 'keyboard_hold_v1'):
            raise ValueError('Unknown human control profile')
        if profile != 'native' and not hasattr(self.env, 'keyboard_action'):
            raise ValueError('Environment does not support keyboard hold')
        return profile

    def keys_action(self, keys, mode="arm", scale=1.):
        if mode not in ("arm", "base"):
            raise ValueError("Unknown keyboard mode")
        if not isinstance(keys, list) or len(keys) > 32 or not all(isinstance(k, str) for k in keys):
            raise ValueError("Invalid key set")
        scale = float(scale)
        if not math.isfinite(scale) or not 0 < scale <= 1:
            raise ValueError("Keyboard scale must be in (0,1]")
        down = set(keys)
        value = self.neutral.copy()
        value[self.gripper] = self.action[self.gripper]
        for channel in self.metadata["channels"]:
            i, group = channel["index"], channel["group"]
            if group == "control_mode":
                value[i] = min(1., channel["max"]) if mode == "base" else max(-1., channel["min"])
            elif group in (mode, "torso"):
                sign = int(bool(down.intersection(channel["positive_keys"]))) - int(bool(down.intersection(channel["negative_keys"])))
                value[i] = np.clip(sign * channel["scale"] * scale, channel["min"], channel["max"])
        return self._validate_action(value)

    def command(self, owner, message):
        if self.closed:
            raise RuntimeError("Session is closed")
        self.expire_lease()
        if self.owner != owner:
            raise PermissionError("This connection does not own the control lease")
        kind = message.get("type")
        if kind == "heartbeat":
            self.last_heartbeat = self.clock()
            return None
        seq = message.get("seq")
        if not isinstance(seq, int) or isinstance(seq, bool) or seq <= self.last_seq:
            raise ValueError("Stale or missing command sequence")
        self.last_seq, self.last_heartbeat = seq, self.clock()
        if kind == "input":
            profile = self._input_profile(message)
            requested = self._validate_action(message["action"]) if "action" in message else self.keys_action(
                message.get("keys", []), message.get("mode", "arm"), message.get("scale", 1.))
            if self.assist is not None:
                # Any real motion input takes over; a bare key release does not.
                moving = np.delete(requested - self.neutral, self.gripper + [len(requested) - 1])
                if not (message.get("keys") or ("action" in message and (np.any(np.abs(moving) > 1e-6) or
                        np.any(requested[self.gripper] != self.action[self.gripper])))):
                    return None
                self.end_assist('operator_takeover')
                if "action" not in message:
                    requested[self.gripper] = self.action[self.gripper]
            self.action = requested
            self.control_profile = profile
        elif kind == "gripper":
            # Server-held gripper command: clients that send key sets never
            # overwrite a grasp made by an assist with a stale local value.
            self.end_assist('operator_takeover')
            self.action[self.gripper] = 1. if message.get("close") else -1.
        elif kind == "assist":
            self.start_assist(str(message.get("kind")), message.get("params"))
        elif kind == "background":
            self.start_background(by=self.operator)
            return dict(background=True)
        elif kind == "identify":
            who = str(message.get('kind', 'human'))
            if who not in ('human', 'agent'):
                raise ValueError('Unknown operator kind')
            self.operator_kind = who
            self.operator_model = str(message.get('model') or '')[:80] or None
            self.record_event('operator_identity', operator=self.operator, kind=who, model=self.operator_model)
            return dict(reply='identified', operator=self.operator, kind=who, model=self.operator_model)
        elif kind == "agent_state":
            from .agent_state import agent_state
            return dict(reply='agent_state', state=agent_state(self, candidates=message.get('candidates') is True))
        elif kind == "home_pause":
            self.pause_on_home = message.get("enabled") is True and self.mode == "guided"
        elif kind == "auto_chain":
            enabled = message.get("enabled") is True and self.mode == "guided"
            if enabled != self.auto_chain:
                self.auto_chain = enabled
                self.record_event("auto_chain", enabled=enabled)
        elif kind == "assist_cancel":
            if self.end_assist('operator_cancel') is not None:
                self.pause('assist_cancelled')
        elif kind == "pause":
            self.pause(str(message.get("reason", "user"))[:80])
        elif kind == "resume":
            speed = float(message.get("speed", 1.))
            if not math.isfinite(speed) or not .05 <= speed <= 1:
                raise ValueError("Playback speed must be between 0.05 and 1")
            if self.finished:
                raise ValueError("Episode terminated; seek an earlier step to continue")
            self.speed, self.paused, self.pending_steps = speed, False, 0
            self.record_event("resume", speed=speed)
        elif kind == "step":
            profile = self._input_profile(message)
            if not self.paused or self.pending_steps:
                raise ValueError("TAS stepping requires paused simulation with no pending steps")
            count = message.get("count", 1)
            if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 200:
                raise ValueError("TAS count must be an integer from 1 to 200")
            if self.finished:
                raise ValueError("Episode terminated")
            if "action" in message:
                self.action = self._validate_action(message["action"])
            self.control_profile = profile
            self.pending_steps = count
            self.record_event("tas_steps", count=count)
        elif kind == "seek":
            self.seek(message.get("step"), message.get("branch_id"))
        elif kind == "replan":
            if self.mode == "unguided":
                raise PermissionError("Planner requests are disabled in unguided mode")
            if not self.paused:
                raise ValueError("Pause before replanning")
            self._fork_if_needed()
            self.env.replan()
            # Planner changes are part of exact branch history at this boundary.
            self.branch.checkpoints[self.step_number] = Snapshot(self.env.checkpoint())
            self.record_event("replan", reason=str(message.get("reason", "user"))[:200])
        elif kind == 'view':
            from .interactive_camera import validate_view
            self.view = validate_view(message.get('view', {}), self.view,
                                      set(getattr(self.env, 'specs', {})))
        elif kind == 'checkpoint':
            self._checkpoint()
            self._landmark('manual', label='手动检查点')
            self.record_event('checkpoint')
            self.persist()
        elif kind == "close":
            return dict(closed=True, exports=self.close())
        elif kind == "export":
            self.pause("export")
            result = self.export(message.get("branch_id"))
            self.persist()
            return result
        elif kind == "abandon":
            self.pause('operator_abandon')
            self.abandoned = True
            self._save_disposition()
            self.record_event("abandon", reason=str(message.get("reason", "operator_abandon"))[:200])
            self.persist()
            return None
        else:
            raise ValueError("Unknown control command")
        if kind in ("pause", "seek", "replan"):
            self.persist()
        return None

    def _fork_if_needed(self):
        branch = self.branch
        if self.step_number == len(branch.actions) and not branch.sealed:
            return
        if len(self.branches) >= self.max_branches:
            self.pause("branch_limit")
            raise ValueError("Branch budget reached; export or open a new session")
        branch.sealed = True
        new_id = f"b{len(self.branches):04d}"
        child = Branch(new_id, parent=branch.id, root_step=self.step_number,
                       actions=list(branch.actions[:self.step_number]),
                       sources={i:p for i,p in getattr(branch, 'sources', {}).items() if i < self.step_number},
                       contact_responses={i:p for i,p in getattr(branch, 'contact_responses', {}).items() if i < self.step_number},
                       checkpoints={i: state for i, state in branch.checkpoints.items() if i <= self.step_number},
                       landmarks=[copy.deepcopy(row) for row in getattr(branch, 'landmarks', []) if row['step'] <= self.step_number])
        child.checkpoints[self.step_number] = Snapshot(self.env.checkpoint())
        self.branches[new_id] = child
        self.branch_id = new_id
        self.record_event("fork", parent=branch.id, retained_parent_steps=len(branch.actions))

    def _checkpoint(self):
        if self.step_number not in self.branch.checkpoints:
            self.branch.checkpoints[self.step_number] = Snapshot(self.env.checkpoint())
        return self.branch.checkpoints[self.step_number]

    def _landmark(self, kind, obj=None, *, step=None, label=None):
        from .asset_semantics import display_name
        step = self.step_number if step is None else step
        spec = getattr(self.env, 'specs', {}).get(obj, {})
        name = display_name(spec.get('asset_variant'), spec.get('asset')) if spec else obj
        labels = dict(grasp_ready='进入抓取阶段（提示）', pregrasp='合爪前', take='确认抓起',
                      stage='稳定暂存', home='稳定归位', putdown='稳定放回（未归位）', stopped='异常停止', manual='手动检查点')
        row = dict(step=step, kind=kind, obj=obj, display_name=name,
                   label=label or labels.get(kind, kind), physical=kind in ('take', 'stage', 'home', 'putdown'))
        if not hasattr(self.branch, 'landmarks'):
            self.branch.landmarks = []
        if not any((r['step'], r['kind'], r.get('obj')) == (step, kind, obj) for r in self.branch.landmarks):
            self.branch.landmarks.append(row)
            self.branch.landmarks.sort(key=lambda r: r['step'])

    def _before_landmarks(self, action):
        context = self.env.interaction_context() if hasattr(self.env, 'interaction_context') else {}
        phase = (context.get('phase'), context.get('target'))
        if phase[0] == 'grasp' and phase != self._last_phase:
            self._checkpoint()
            self._landmark('grasp_ready', phase[1])
        self._last_phase = phase
        closing = bool(self.gripper and np.all(action[self.gripper] >= 0))
        if closing and self._closing_start is None:
            # One retained boundary per continuous close attempt, not per frame.
            self._closing_start = (self.step_number, self._checkpoint())
        elif not closing:
            self._closing_start = None

    def _after_landmarks(self, info):
        for event in info.get('physical_events', []):
            if event.get('step') != self.step_number or event.get('kind') not in ('take', 'stage', 'home', 'putdown'):
                continue
            if event['kind'] in ('stage', 'home'):
                self._reset_handover()          # progress: the same assists may run again
                self._progress_events = getattr(self, '_progress_events', 0) + 1
            if (event['kind'] == 'home' and getattr(self, 'pause_on_home', False)
                    and self.owner not in (None, BACKGROUND_OWNER)):
                self._home_pause = event.get('obj')
            self._checkpoint()
            self._landmark(event['kind'], event.get('obj'))
            if event['kind'] == 'take' and self._closing_start is not None:
                step, checkpoint = self._closing_start
                self.branch.checkpoints[step] = checkpoint
                self._landmark('pregrasp', event.get('obj'), step=step)
        if self.finished and info.get('truncated'):
            self._checkpoint()
            self._landmark('stopped', label='异常停止：' + str(info.get('end_reason') or '未知'))

    def _native_step(self, action, *, require_execution=False, contact_response='strict',
                     source='human'):
        """Count physical control boundaries, not successful Python returns."""
        before = getattr(self.env, 'steps', None)
        self.env.control_source = source
        if hasattr(self.env, 'set_contact_response'):
            self.env.set_contact_response(contact_response)
        result = self.env.step(action)
        after = getattr(self.env, 'steps', None)
        info_step = result[4].get('step') if isinstance(result[4], dict) else None
        if after is not None and info_step is not None and after != info_step:
            raise RuntimeError('Environment counter and step result disagree')
        if after is None:
            after = info_step
        if before is not None and after is not None and (int(before) != before or int(after) != after):
            raise RuntimeError('Environment step counters must be integer control boundaries')
        delta = int(after - before) if before is not None and after is not None else 1
        if delta not in (0, 1):
            raise RuntimeError(f'Native step advanced {delta} control boundaries')
        if delta == 0 and (require_execution or not (result[2] or result[3])):
            raise RuntimeError('Recorded action was not executed during reconstruction' if require_execution
                               else 'Environment returned without executing or stopping')
        return result, delta

    def _restore(self, branch, target):
        self._last_base_xy = None                    # the next step moves from the restored pose: no jump to measure
        base = max(i for i in branch.checkpoints if i <= target)
        live, was_finished = self.env.checkpoint(), self.finished
        try:
            self.env.restore(branch.checkpoints[base].state)
            for i, action in enumerate(branch.actions[base:target], base):
                self._native_step(action.copy(), require_execution=True,
                    contact_response=getattr(branch, 'contact_responses', {}).get(i, 'strict'),
                    source=getattr(branch, 'sources', {}).get(i, 'human'))
            self.finished = bool(getattr(self.env, "_terminated", getattr(self.env, "terminated", False)) or getattr(self.env, "_truncated", getattr(self.env, "truncated", False)))
        except Exception:
            self.env.restore(live)
            self.finished = was_finished
            raise

    def seek(self, target, branch_id=None):
        if not self.paused or self.pending_steps:
            raise ValueError("Pause and finish queued TAS steps before seeking")
        branch = self.branches.get(branch_id or self.branch_id)
        if branch is None or not isinstance(target, int) or isinstance(target, bool) or not 0 <= target <= len(branch.actions):
            raise ValueError("Unknown branch or out-of-range step")
        self._restore(branch, target)
        self.end_assist('interrupted:seek')
        self._reset_handover()              # a rewind is a fresh attempt at the step
        self.branch_id, self.step_number = branch.id, target
        self._closing_start = None
        self._last_phase = None
        self.action = self.neutral.copy()
        if target:
            self.action[self.gripper] = branch.actions[target-1][self.gripper]
            if self.gripper and np.all(self.action[self.gripper] >= 0):
                start = target
                while start and np.all(branch.actions[start-1][self.gripper] >= 0):
                    start -= 1
                if start in branch.checkpoints:
                    self._closing_start = (start, branch.checkpoints[start])
        self.record_event("seek", restored_step=target, reconstructed_steps=target-max(i for i in branch.checkpoints if i <= target))

    def tick(self):
        """Called only by the worker clock; at most one actual control step."""
        self.journal.check()
        if self.closed:
            return False
        self.expire_lease()
        if self.owner is None:
            return False
        if (self.paused and self.pending_steps == 0) or self.finished:
            return False
        io = self.journal.io_status()
        waiting = getattr(self, '_storage_wait', False)
        writes, mib = (STORAGE_RESUME_WRITES, STORAGE_RESUME_MIB) if waiting else (STORAGE_PAUSE_WRITES, STORAGE_PAUSE_MIB)
        if io['pending_writes'] >= writes or io['pending_bytes'] >= mib * 1024**2:
            if not waiting:
                self._storage_wait_start = (self.clock(), io['pending_writes'], io['pending_bytes'])
            self._storage_wait = True
            held = self.action[self.gripper].copy()
            self.action = self.neutral.copy()
            self.action[self.gripper] = held
            return False
        if waiting:
            since, writes, size = getattr(self, '_storage_wait_start', (self.clock(), 0, 0))
            self.record_event('storage_wait', seconds=round(self.clock() - since, 2), pending_writes=writes,
                              pending_mib=round(size / 1024**2, 1))
        self._storage_wait = False
        if getattr(self.env, "steps", self.step_number) != self.step_number:
            raise RuntimeError("Environment advanced outside the authoritative session clock")
        source = 'agent' if getattr(self, 'operator_kind', 'human') == 'agent' else 'human'
        if self.assist is not None:
            requested = self.assist.step()
            if requested is None:
                if getattr(self, '_home_pause', None) and not self.finished:
                    self.end_assist()
                    self._pause_after_home()
                    return False
                chained = self._chain_next(self.end_assist())
                if chained is True:
                    return False
                self.pause('chain_repeat' if chained == 'repeat' else 'assist_done')
                self.persist()
                return False
            self._fork_if_needed()
            action = self._validate_action(self.env.keyboard_action(requested))
            # A numeric fine motion is the operator's own control, like keys: 'agent' / 'human'.
            source = source if self.assist.kind == 'move' else 'assist_' + self.assist.kind
        else:
            self._fork_if_needed()
            action = self.action.copy()
            if self.control_profile != 'native':
                action = self._validate_action(self.env.keyboard_action(action))
        self._before_landmarks(action)
        if getattr(self, '_last_base_xy', None) is None and self._robot().base_jump_m is not None and getattr(self.env, 'env', None) is not None:
            self._last_base_xy = np.asarray(self._base_xy(), float)   # the first step after a restore is measured too
        policy = getattr(self.env, 'human_contact_response', 'strict')
        result, executed = self._native_step(action, contact_response=policy,
                                             source=source)
        if not executed:
            self.finished = True
            self.branch.checkpoints[self.step_number] = Snapshot(self.env.checkpoint())
            self.record_event("attempted_not_executed", action=action.tolist(),
                              terminated=bool(result[2]), truncated=bool(result[3]),
                              reason=result[4].get("end_reason") if isinstance(result[4],dict) else None)
            self.pause("environment_stopped_before_action")
            self._landmark('stopped', label='执行前停止：' + str(result[4].get('end_reason') or '未知'))
            self.persist()
            return False
        if not hasattr(self.branch, 'contact_responses'):
            self.branch.contact_responses = {}
        self.branch.contact_responses[self.step_number] = policy
        if not hasattr(self.branch, 'sources'):
            self.branch.sources = {}
        if source != 'human':
            self.branch.sources[self.step_number] = source
        self.branch.actions.append(action)
        self.step_number += 1
        self.record_event("action", action=action.tolist(), control_profile=self.control_profile, source=source,
                          requested_action=self.action.tolist(), contact_response=policy)
        self.finished = bool(result[2] or result[3])
        self._after_landmarks(result[4])
        jump = self._base_jump_check()
        if jump is not None:
            return self._abort_base_jump(jump)
        if self.step_number % self.interval == 0 or self.finished:
            self._checkpoint()
        if self.pending_steps:
            self.pending_steps -= 1
        if self.step_number % self.interval == 0:
            self.persist()
        if self.finished:
            self._home_pause = None
            self.pause("environment_terminated")
            self.record_event("physical_terminal", terminated=bool(result[2]), truncated=bool(result[3]))
        elif getattr(self, '_home_pause', None) and self.assist is None:
            self._pause_after_home()        # manual placement: pause right away
        return True

    def _base_jump_check(self):
        '''The base moved farther in the step just taken than it can drive: {moved_m, from_xy, to_xy}, else None.'''
        limit = self._robot().base_jump_m
        if limit is None or getattr(self.env, 'env', None) is None:      # no live simulation (stub in a test)
            return None
        xy = np.asarray(self._base_xy(), float)
        last, self._last_base_xy = getattr(self, '_last_base_xy', None), xy
        if last is None or float(np.linalg.norm(xy - last)) <= limit:
            return None
        return dict(moved_m=round(float(np.linalg.norm(xy - last)), 4), from_xy=last.tolist(), to_xy=xy.tolist())

    def _abort_base_jump(self, jump):
        '''Stop what was running. The background rewinds and retries by itself (a failed outcome); for an operator go back
        to the nearest earlier state where the robot is not pressed into the scene or itself (one that is would throw it again).'''
        step = self.step_number
        driver = (getattr(self, 'background', None) or {}).get('state') == 'running'
        if self.assist is not None:
            self.end_assist('base_jump')
        else:
            self.last_assist = dict(kind='manual', outcome='base_jump', steps=0, detail={})
        self.record_event('base_jump', jump_step=step, driver='background' if driver else 'operator', **jump)
        self.pending_steps = 0
        self.pause('base_jump')
        detail = self.last_assist.setdefault('detail', {})
        detail.update(base_jump=jump, jump_step=step)
        if driver:
            detail['reason'] = '底盘单步移动 %.3f m，超过能行驶的距离：这一步作废' % jump['moved_m']
            return True
        target, tried = self._rewind_clear_of_contact(step)
        detail.update(rewound_to=target, contact_m=tried, reason=(
            '底盘单步移动 %.3f m（机器人有部件压在一起或压进家具，被弹开），这一步作废，已回退到第 %s 步；请换一种做法'
            % (jump['moved_m'], target)))
        self.persist()
        return True

    BASE_JUMP_CLEAR_M = 0.008                        # robot penetration (scene or self) below this is an ordinary contact

    def _rewind_clear_of_contact(self, step):
        '''Seek back to the nearest state at most this deep in contact: 1, 3 or 10 s back, or the start of an earlier assist.'''
        candidates = {step - 31, step - 91, step - 301} | {row['step'] for row in self.lineage_assist_starts(12)}
        tried, branch = {}, self.branch_id
        target = None
        for target in sorted((c for c in candidates if 0 <= c < step), reverse=True)[:8]:
            self.seek(target, branch)
            depth = float(self._robot().deepest_contact(self.env) or 0.)
            tried[target] = round(depth, 4)
            if depth < self.BASE_JUMP_CLEAR_M:
                break
        return target, tried

    def _pause_after_home(self):
        """An object reached home: stop so the page can offer the background."""
        name = self._home_pause
        self._home_pause = None
        self.pause('object_home')
        self.record_event('home_pause', obj=name)
        self.persist()

    def status(self):
        self.status_revision += 1
        return dict(schema=PROTOCOL, session_id=self.id, nickname=self.nickname,
                    status_revision=self.status_revision,
                    operator=self.operator, mode=self.mode, step=self.step_number,
                    sim_time=self.step_number / float(getattr(getattr(self.env, 'env', None), 'control_freq', 20.)),
                    paused=self.paused, speed=self.speed,
                    pause_reason=getattr(self, 'pause_reason', None) if self.paused else None,
                    busy=bool(getattr(self, '_storage_wait', False) and not self.paused),
                    busy_reason='storage_backlog' if getattr(self, '_storage_wait', False) and not self.paused else None,
                    pending_steps=self.pending_steps, finished=self.finished,
                    branch_id=self.branch_id,
                    branches=[dict(id=b.id, parent=b.parent, root_step=b.root_step,
                                   steps=len(b.actions), sealed=b.sealed,
                                   landmarks=getattr(b, 'landmarks', [])) for b in self.branches.values()],
                    view=self.view,
                    action_metadata=self.metadata, action=self.action.tolist(),
                    operator_feedback=self.env.operator_feedback() if hasattr(self.env, 'operator_feedback') else {},
                    control_profile=self.control_profile,
                    auto_chain=getattr(self, 'auto_chain', False),
                    pause_on_home=getattr(self, 'pause_on_home', False),
                    background=getattr(self, 'background', None),
                    last_background=getattr(self, 'last_background', None),
                    homed=self._homed()[0], objects=self._homed()[1],
                    assist=self.assist.describe() if self.assist is not None else None,
                    assist_recommendation=self._recommendation(),
                    last_assist=self.last_assist,
                    recording_io=self.journal.io_status(),
                    control_connected=self.owner is not None, owner=self.owner,
                    abandoned=self.abandoned,
                    guidance=public_guidance(self.env.guidance(), self.mode))

    def _recommendation(self):
        if self.assist is not None or self.finished or self.mode != 'guided' or not hasattr(self.env, 'interaction_context'):
            return None
        try:
            rec = self._robot().assists().recommend(self.env)
        except Exception:
            return None
        if rec and rec.get('kind'):
            reason = getattr(self, '_manual_steps', {}).get(self._chain_signature(rec['kind'], rec.get('params')))
            if reason:
                return dict(name='manual', kind=None, params={}, key=None, label='请手动完成这一步',
                            reason=reason, object=rec.get('object'), handed_over=rec.get('name'))
        return rec

    def export(self, branch_id=None):
        """Export the selected branch."""
        self.journal.flush()
        branch = self.branches.get(branch_id or self.branch_id)
        if branch is None:
            raise ValueError("Unknown branch")
        target = self.step_number if branch_id is None else len(branch.actions)
        if target == 0:
            raise ValueError("No transitions to export")
        self.export_count += 1
        job_id = f"{self.id}_{branch.id}_{target:06d}_{self.export_count:03d}"
        destination = self.directory / "exports" / job_id
        destination.parent.mkdir(parents=True, exist_ok=True)
        live = self.env.checkpoint()
        was_finished = self.finished
        try:
            self._restore(branch, target)
            artifact = self.env.export(destination)
        finally:
            self.env.restore(live)
            self.finished = was_finished
        source = dict(schema=PROTOCOL, session_id=self.id, branch_id=branch.id,
                      parent_branch=branch.parent, root_step=branch.root_step, exported_steps=target,
                      mode=self.mode, provenance="planner_guided_editable" if self.mode == "guided" else "unprompted_editable",
                      source="human", attachment="disabled", operator=self.operator,
                      simulation_hz=int(round(float(getattr(getattr(self.env, 'env', None), 'control_freq', 20.)))),
                      pause_events_excluded=True, edits=self.audit,
                      abandoned=self.abandoned,
                      landmarks=[r for r in getattr(branch, 'landmarks', []) if r['step'] <= target],
                      **self._control_record(target),
                      disposition_path=str(self.disposition_path.resolve()),
                      branches=[dict(id=b.id,parent=b.parent,root_step=b.root_step,steps=len(b.actions)) for b in self.branches.values()])
        atomic_manifest(destination / "human_source.json", source)
        manifest_path = destination / "manifest.json"
        if manifest_path.exists():
            recorder_manifest = json.loads(manifest_path.read_text())
            atomic_manifest(destination / "recorder_manifest.json", recorder_manifest)
        else:
            recorder_manifest = artifact
        manifest = dict(recorder_manifest, job_id=job_id, status="abandoned" if self.abandoned else "completed",
                        session_schema=PROTOCOL, human_source=source, difficulty=difficulty_record(recorder_manifest),
                        task_success=recorder_manifest.get("success", recorder_manifest.get("task_success")),
                        archive_status="local_only" if not self.abandoned else "abandoned",
                        greedy_score_status="skipped" if self.abandoned else "pending_offline",
                        preference_score_status="skipped" if self.abandoned else "pending_offline",
                        greedy_score_job_id=job_id)
        limit = self._robot().base_jump_m
        if limit is not None:
            report = base_jump_report(destination / 'trajectory.npz', limit)
            if report is not None:
                manifest.update(base_jump=report, excluded_from_training=dict(reason='base_jump', detail=report))
                self.record_event('export_base_jump', job_id=job_id, **report)
        atomic_manifest(manifest_path, manifest)
        if self.nas_root and not self.abandoned:
            from .nas_archive import stage
            try:
                manifest["archive"] = stage(destination, self.nas_root, "human_interactive")
            except Exception as exc:
                manifest["archive"] = dict(status="error", error=str(exc), local_retained=True)
            atomic_manifest(self.directory / f"{job_id}_archive.json", manifest["archive"])
        self.record_event("export", job_id=job_id, branch=branch.id, exported_steps=target)
        return dict(**manifest, directory=str(destination))

    def _control_record(self, target):
        """Who controlled the session when: background driver and human operators.
        autonomous=True means no person ever held control of this session."""
        kinds = ('lease_acquired', 'background_start', 'background_park', 'background_takeover', 'background_done',
                 'operator_identity')
        rows = [dict(step=r['step'], event=r['event'], who=r.get('operator') or r.get('by'),
                     **({'kind': r.get('kind'), 'model': r.get('model')} if r['event'] == 'operator_identity' else {}))
                for r in self.audit if r['event'] in kinds and r['step'] <= target]
        agents = sorted({r['who'] for r in rows if r['event'] == 'operator_identity' and r.get('kind') == 'agent'
                         and r['who']})
        humans = sorted({r['who'] for r in rows if r['event'] in ('lease_acquired', 'background_takeover')
                         and r['who'] and r['who'] != BACKGROUND_OPERATOR} - set(agents))
        # autonomous: neither a person nor an AI agent ever held control (the built-in driver only).
        return dict(control_segments=rows, human_operators=humans, agent_operators=agents,
                    autonomous=not humans and not agents,
                    background_used=any(r['event'] == 'background_start' for r in rows))

    def persist(self):
        # Snapshots/history nodes become immutable object-store references.
        current = self._checkpoint()
        self.journal.save(dict(schema=PROTOCOL, id=self.id, mode=self.mode, nickname=self.nickname,
            branches=self.branches, branch_id=self.branch_id, step=self.step_number,
            current=current, audit_count=len(self.audit), audit=None,
            export_count=self.export_count, action=self.action, finished=self.finished,
            abandoned=self.abandoned, view=self.view, closing_start=self._closing_start,
            last_phase=self._last_phase, background=getattr(self, 'background', None),
            last_background=getattr(self, 'last_background', None),
            progress_events=getattr(self, '_progress_events', 0),
            bg_retries=getattr(self, '_bg_retries', {}), assist_origin=getattr(self, '_assist_origin', None),
            bg_replans=getattr(self, '_bg_replans', 0)))

    def recover(self):
        saved = self.journal.load()
        if saved.get('schema') != PROTOCOL or saved['id'] != self.id or saved['mode'] != self.mode:
            raise ValueError('Checkpoint identity or mode mismatch')
        self.branches, self.branch_id = saved['branches'], saved['branch_id']
        for branch in self.branches.values():
            materialize(branch)
        self.step_number = saved['step']
        if saved.get('audit') is not None:
            self.audit = saved['audit']
        else:
            with (self.directory / 'events.jsonl').open() as stream:
                prefix = [line for _, line in zip(range(saved['audit_count']), stream)]
            self.audit = [json.loads(line) for line in prefix if line.strip()]
        self.export_count, self.finished = saved['export_count'], saved['finished']
        self.abandoned = saved.get('abandoned', False)
        self.view = saved.get('view', self.view)
        self._closing_start = saved.get('closing_start')
        self._last_phase = saved.get('last_phase')
        self.background, self.last_background = saved.get('background'), saved.get('last_background')
        self._progress_events = saved.get('progress_events', 0)
        self._bg_retries = dict(saved.get('bg_retries') or {})
        self._assist_origin = saved.get('assist_origin')
        self._bg_replans = int(saved.get('bg_replans') or 0)
        if self.background and self.background.get('state') == 'running':
            # A driver that was running when its worker stopped is parked; the
            # scheduler resumes it, or a person takes it over.
            self.background.update(state='parked', code='suspended', parked_step=self.step_number,
                                   reason='后台运行被暂停（服务器重启或让出资源），可以接管，或等后台继续')
            self.last_background = dict(self.background)
        if self.disposition_path.exists():
            self.abandoned |= json.loads(self.disposition_path.read_text()).get('abandoned') is True
        self.env.restore(saved['current'].state)
        # A successful physics step is journaled before its next checkpoint.
        # Replay the committed event tail.
        self.journal.flush()
        lines = (self.directory / 'events.jsonl').read_text().splitlines()
        start, set_aside = saved['audit_count'], None
        for offset, line in enumerate(lines[start:]):
            if not line.strip():
                continue
            event = json.loads(line)
            if event['event'] == 'action':
                if event['branch_id'] != self.branch_id or event['step'] != self.step_number + 1:
                    raise ValueError('Non-contiguous journal tail requires manual review')
                action = self._validate_action(event['action'])
                self._before_landmarks(action)
                policy = event.get('contact_response', 'strict')
                result, _ = self._native_step(action, require_execution=True, contact_response=policy,
                    source=event.get('source', 'human'))
                if event.get('source', 'human') != 'human':
                    if not hasattr(self.branch, 'sources'):
                        self.branch.sources = {}
                    self.branch.sources[self.step_number] = event['source']
                if not hasattr(self.branch, 'contact_responses'):
                    self.branch.contact_responses = {}
                self.branch.contact_responses[self.step_number] = policy
                self.branch.actions.append(action)
                self.step_number += 1
                self.finished = bool(result[2] or result[3])
                self._after_landmarks(result[4])
                if self.step_number % self.interval == 0:
                    self.branch.checkpoints[self.step_number] = Snapshot(self.env.checkpoint())
            elif event['event'] in ('fork', 'seek', 'replan'):
                set_aside = lines[start + offset:]
                lines = lines[:start + offset]
                break
            self.audit.append(event)
        if set_aside is not None:
            (self.directory / f'events.uncommitted-{int(time.time())}.jsonl').write_text('\n'.join(set_aside) + '\n')
            rewrite = self.directory / 'events.jsonl.rewrite'
            rewrite.write_text(''.join(line + '\n' for line in lines))
            os.replace(rewrite, self.directory / 'events.jsonl')
        self.action = self.neutral.copy()
        if self.step_number:
            self.action[self.gripper] = self.branch.actions[self.step_number-1][self.gripper]
        self.owner = None
        self.paused, self.pending_steps = True, 0
        self.record_event('recovered', reconstructed_tail_steps=self.step_number-saved['step'],
                          **({'uncommitted_set_aside': len(set_aside)} if set_aside else {}))
        self._save_disposition()
        self.persist()

    def _exported(self, branch_id, steps):
        return any(e.get('event') == 'export' and e.get('branch') == branch_id and e.get('exported_steps') == steps
                   for e in self.audit)

    def _reached_all_home(self, branch):
        names = set(getattr(self.env, 'specs', {}) or ())
        homed = {r.get('obj') for r in getattr(branch, 'landmarks', []) if r.get('kind') == 'home'}
        return bool(names) and names <= homed

    def close_plan(self):
        """Branches exported at close: the operator's current branch (whole
        length) plus any other branch that reached all-home. Discarded
        branches stay in the journal as actions + checkpoints and are listed
        in branches.json for deterministic offline reconstruction; exporting
        all of them made closing take up to 19 minutes."""
        plan = []
        if self.branch.actions:
            plan.append(self.branch_id)
        plan += [b.id for b in self.branches.values()
                 if b.id != self.branch_id and b.actions and self._reached_all_home(b)]
        return [bid for bid in plan if not self._exported(bid, len(self.branches[bid].actions))]

    def write_branch_index(self):
        exported = {}
        for row in self.audit:
            if row.get('event') == 'export':
                exported.setdefault(row.get('branch'), []).append(dict(job_id=row.get('job_id'),
                                                                      steps=row.get('exported_steps')))
        rows, actions = [], {}
        for b in self.branches.values():
            sources = {}
            for value in getattr(b, 'sources', {}).values():
                sources[value] = sources.get(value, 0) + 1
            rows.append(dict(id=b.id, parent=b.parent, root_step=b.root_step, steps=len(b.actions),
                             sealed=b.sealed, current=b.id == self.branch_id,
                             reached_all_home=self._reached_all_home(b),
                             assisted_steps=sources, checkpoint_steps=sorted(b.checkpoints),
                             landmarks=getattr(b, 'landmarks', []), exports=exported.get(b.id, [])))
            if b.actions:
                actions[b.id] = np.stack(b.actions).astype(np.float32)
        if actions:
            with (self.directory / 'branch_actions.tmp').open('wb') as stream:
                np.savez(stream, **actions)
            os.replace(self.directory / 'branch_actions.tmp', self.directory / 'branch_actions.npz')
        atomic_manifest(self.directory / 'branches.json', dict(
            schema='mm-human-branches/1', session_id=self.id, current_branch=self.branch_id,
            abandoned=self.abandoned, branches=rows, actions='branch_actions.npz',
            journal='checkpoint.pkl + objects/ (snapshots every %d steps)' % self.interval,
            rebuild='restore the nearest checkpoint, then replay the recorded native actions'))

    def close(self):
        if self.closed:
            return
        self.pause("server_shutdown")
        exports = [self.export(bid) for bid in self.close_plan()]
        self.write_branch_index()
        self.record_event("closed", exported=[e.get('job_id') for e in exports])
        self.journal.close()
        self.closed = True
        self.env.close()
        return exports
