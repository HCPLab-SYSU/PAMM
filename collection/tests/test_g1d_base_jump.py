"""The G1-D base jump guard (11-10): a step the drive cannot have made is stopped and undone, and caught again at saving."""
from types import SimpleNamespace

import numpy as np
import pytest

from pamm.interactive_session import FAILED_OUTCOMES, InteractiveSession as Session, base_jump_report


def session(xy, limit=0.03, deep=(), background=None, step=1000):
    me = Session.__new__(Session)
    pose = {"xy": list(xy)}
    me._robot = lambda: SimpleNamespace(base_jump_m=limit, deepest_contact=lambda env: next(deep_iter))
    deep_iter = iter(deep)
    me._base_xy = lambda: pose["xy"]
    me.env, me.assist, me.background, me.step_number = SimpleNamespace(env=object()), None, background, step
    me.branch_id, me.pending_steps, me.last_assist, me.events, me.paused = "b0", 0, None, [], False
    me.record_event = lambda name, **fields: me.events.append((name, fields))
    me.persist = lambda: None
    me.lineage_assist_starts = lambda n=8: [dict(step=step - 200), dict(step=step - 50)]
    me.seeks = []
    def seek(target, branch=None):
        me.seeks.append(target)
    me.seek = seek
    def pause(reason="user"):
        me.paused = True
        me.pause_reason = reason
    me.pause = pause
    return me, pose


def test_only_a_step_past_the_limit_counts_and_the_first_is_never_one():
    me, pose = session([1.0, 0.0])
    assert me._base_jump_check() is None
    pose["xy"] = [1.006, 0.0]
    assert me._base_jump_check() is None
    pose["xy"] = [1.206, 0.0]
    jump = me._base_jump_check()
    assert jump["moved_m"] == 0.2 and jump["from_xy"] == [1.006, 0.0] and jump["to_xy"] == [1.206, 0.0]


def test_robots_without_the_guard_are_not_measured():
    me, pose = session([1.0, 0.0], limit=None)
    assert me._base_jump_check() is None
    pose["xy"] = [9.0, 0.0]
    assert me._base_jump_check() is None


def test_an_operator_is_sent_back_to_the_nearest_state_clear_of_the_furniture():
    me, _ = session([1.0, 0.0], deep=[0.02, 0.019, 0.002])
    ended = []
    me.assist = SimpleNamespace()
    def end(outcome):
        ended.append(outcome)
        me.assist, me.last_assist = None, dict(kind="move", outcome=outcome, detail={})
    me.end_assist = end
    assert me._abort_base_jump(dict(moved_m=0.2, from_xy=[0, 0], to_xy=[0.2, 0])) is True
    assert ended == ["base_jump"] and "base_jump" in FAILED_OUTCOMES and me.pause_reason == "base_jump"
    assert me.seeks == [969, 950, 909]                  # 1 s back, the last assist, 3 s back; the last one is clear
    assert me.last_assist["detail"]["rewound_to"] == 909 and "作废" in me.last_assist["detail"]["reason"]
    assert me.events[0][0] == "base_jump"


def test_the_background_driver_does_its_own_rewind():
    me, _ = session([1.0, 0.0], background=dict(state="running"))
    me._abort_base_jump(dict(moved_m=0.2, from_xy=[0, 0], to_xy=[0.2, 0]))
    assert me.seeks == [] and me.last_assist["outcome"] == "base_jump" and "作废" in me.last_assist["detail"]["reason"]


def test_manual_keys_are_guarded_too():
    me, _ = session([1.0, 0.0], deep=[0.001])
    me._abort_base_jump(dict(moved_m=0.2, from_xy=[0, 0], to_xy=[0.2, 0]))
    assert me.last_assist["kind"] == "manual" and me.seeks == [969]


def test_saving_flags_a_trajectory_with_a_jump_and_passes_a_clean_one(tmp_path):
    clean = np.zeros((100, 38), np.float32)
    clean[:, 8] = np.arange(100) * 0.0065
    np.savez(tmp_path / "clean.npz", state=clean)
    jumped = clean.copy()
    jumped[50:, 9] += 1.0
    np.savez(tmp_path / "jump.npz", state=jumped)
    assert base_jump_report(tmp_path / "clean.npz", 0.03) is None
    report = base_jump_report(tmp_path / "jump.npz", 0.03)
    assert report["checked"] is True and report["first_step"] == 49 and report["steps_over"] == 1 and report["max_step_m"] == 1.0
    assert base_jump_report(tmp_path / "missing.npz", 0.03)["checked"] is False
