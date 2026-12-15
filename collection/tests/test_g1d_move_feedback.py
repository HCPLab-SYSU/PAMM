"""G1-D agent feedback (11-09): a fine move says when it fell short and why; the state gives fingertips and object offsets;
the memory refusal says how much is used and when to retry."""
import math
from types import SimpleNamespace

import numpy as np
import pytest


def _move(parts, hand_at, goal=None, q=None):
    from pamm.robots import g1d_assist as G
    me = G.G1DMove.__new__(G.G1DMove)
    q = np.zeros(7) if q is None else np.asarray(q, float)
    arm = dict(lo=np.full(7, -2.0), hi=np.full(7, 2.0))
    me.robot = SimpleNamespace(hand=lambda: (np.asarray(hand_at, float), np.eye(3)), side="right",
                               st=SimpleNamespace(arm={"right": arm}, q_ik={"right": q}))
    me.parts, me.k, me.results, me.detail, me.outcome, me.phase = parts, 0, [], {}, None, parts[0][0]
    me._hand_goal = None if goal is None else np.asarray(goal, float)
    return me


def test_a_hand_move_ending_more_than_1cm_short_is_blocked_with_the_distance_left():
    me = _move([("hand", None)], [0.479, 0.0, 1.0], goal=[0.50, 0.0, 1.0])
    me._done(left_m=0.005, left_rad=0.0, remaining_m=0.005, clamped=False)
    assert me.outcome == "blocked" and me.detail["clamped"] is True
    assert me.detail["remaining_m"] == pytest.approx(0.021)
    assert me.detail["results"][0]["clamped"] is True and "reason" in me.detail


def test_a_hand_move_within_1cm_is_moved_and_reports_the_distance_left():
    me = _move([("hand", None)], [0.496, 0.0, 1.0], goal=[0.50, 0.0, 1.0])
    me._done(left_m=0.004, left_rad=0.0, remaining_m=0.004, clamped=False)
    assert me.outcome == "moved" and me.detail["clamped"] is False
    assert me.detail["remaining_m"] == pytest.approx(0.004)


def test_a_rotation_stopped_by_a_joint_limit_is_blocked_and_names_the_joint():
    from pamm.robots import g1d
    q = np.zeros(7)
    wrist = g1d.ARM_JOINTS.index("wrist_pitch")
    q[wrist] = 2.0 - 0.01                                 # 0.6 deg from its upper limit
    me = _move([("rotate", None)], [0.4, 0.0, 1.0], q=q)
    me._blocked(left_m=0.002, left_rad=0.4, remaining_m=0.002, clamped=True)
    assert me.outcome == "blocked" and me.detail["clamped"] is True
    assert me.detail["limit_joints"] == [dict(joint="wrist_pitch", margin_deg=0.6)]
    assert "wrist_pitch" in me.detail["reason"] and "极限" in me.detail["reason"]
    assert me.detail["remaining_rad"] == 0.4


def test_a_stop_without_a_joint_limit_gives_the_other_reason():
    me = _move([("hand", None)], [0.4, 0.0, 1.0], goal=[0.5, 0.0, 1.0])
    me._blocked(left_m=0.1, left_rad=0.0, remaining_m=0.1, clamped=True)
    assert me.detail["limit_joints"] == [] and "挡住" in me.detail["reason"]


def test_a_lift_stall_keeps_its_old_result():
    me = _move([("lift", None)], [0.4, 0.0, 1.0])
    me._blocked(lift=0.2, left_m=0.05)
    assert me.outcome == "blocked" and "reason" not in me.detail and "clamped" not in me.detail


def test_object_offsets_are_in_the_base_frame():
    from pamm.agent_state import g1d_object_offsets
    row = g1d_object_offsets([1.0, 2.5, 1.0], [1.0, 2.0], math.radians(90), [1.0, 2.3, 1.0])
    assert row == dict(base_forward_m=0.5, base_left_m=0.0, to_fingertip_m=0.2)
    row = g1d_object_offsets([1.0, 1.7, 1.0], [1.0, 2.0], 0.0, [1.0, 2.0, 1.0])
    assert row["base_forward_m"] == 0.0 and row["base_left_m"] == -0.3


def test_the_g1d_state_has_the_fingertips_and_the_finger_gap(monkeypatch):
    from pamm import agent_state as A
    from pamm.robots import g1d, g1d_assist as G
    R = np.eye(3)[:, [1, 2, 0]]                            # the fingers point along world x
    robot = SimpleNamespace(base=lambda: (np.array([0.0, 0.0]), 0.0), hand=lambda: (np.array([0.4, 0.0, 1.0]), R),
                            lift=lambda: 0.2, waist=lambda: 0.0, gap=lambda: 0.05, side="right")
    monkeypatch.setattr(G, "get_robot", lambda env: robot)
    monkeypatch.setattr(G, "tucked", lambda env: False)
    state = A.g1d_robot_state(SimpleNamespace(observer=SimpleNamespace(held=None)))
    assert state["fingertip_xyz"] == [round(0.4 + G.FINGER_TIP_Z[-1], 3), 0.0, 1.0]
    assert state["finger_gap_m"] == 0.05 and np.allclose(state["_tip"], [0.4 + G.FINGER_TIP_Z[-1], 0.0, 1.0])


def test_the_memory_refusal_says_the_use_the_limit_and_when_to_retry():
    from collection.scripts.teleop_server import user_budget_message
    text = user_budget_message(81.34, 85.0, 8.0, saved=False)
    assert "81.3 GiB" in text and "85 GiB" in text and "8 GiB" in text and "5 分钟" in text
    assert "30 秒" in user_budget_message(81.34, 85.0, 8.0, saved=True)
