from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pamm.furniture_guard import install
from pamm.behavior_evidence import collect


def monitored_contact(held=False, robot=False):
    contact = SimpleNamespace(geom1=2 if robot else 0, geom2=1, dist=-.0001,
                              frame=np.array([0., 0., -1.]))
    model = SimpleNamespace(ngeom=3, geom_id2name=lambda g: ['o0_g', 'drawer_bottom', 'robot0_arm'][g],
                            jnt_dofadr=[0])
    data = SimpleNamespace(contact=[contact], ncon=1, qpos=np.zeros(1), qvel=np.zeros(1), time=0.)
    sim = SimpleNamespace(model=model, data=data, step=lambda: None, step2=lambda: None)
    env = SimpleNamespace(sim=sim, step=lambda action: sim.step2())
    ctrl = SimpleNamespace(env=env, _sticky_body='o0_main' if held else None,
        _placement_context=dict(body='o0_main', fixture='drawer'), _motion_stack=['place'],
        obj_pos=lambda _: np.zeros(3), bb0=0, bb1=3)
    with patch.dict('os.environ', {'PAMM_COLLISION_NAV': '1'}), patch(
            'pamm.furniture_guard.joint_geometry',
            return_value=({0: dict(name='drawer_slide', address=0, kind=2)}, {1: 0})):
        install(ctrl)
    env.step(np.zeros(3))
    return ctrl, data


def test_detached_bottom_impact_is_pending_then_clears_below_unchanged_limit():
    ctrl, data = monitored_contact()
    with patch('pamm.release_verify.gripper_contacts', return_value=0), patch(
            'pamm.release_verify.support_evidence', return_value=False):
        data.qpos[0], data.qvel[0] = .008, .05
        ctrl.env.step(np.zeros(3))
        assert ctrl._furniture_watch['latch'] is None
        assert collect(ctrl, {})['rejected']
        data.qpos[0] = .0017
        ctrl.env.step(np.zeros(3))
        assert not ctrl._furniture_watch['settling']
        assert not collect(ctrl, {})['rejected']


def test_detached_but_stable_displacement_still_stops_at_two_millimetres():
    ctrl, data = monitored_contact()
    with patch('pamm.release_verify.gripper_contacts', return_value=0), patch(
            'pamm.release_verify.support_evidence', return_value=True):
        data.qpos[0] = .0021
        ctrl.env.step(np.zeros(3))
        assert ctrl._furniture_watch['latch'] is None
        data.time = .6
        ctrl.env.step(np.zeros(3))
    assert ctrl._furniture_watch['latch'] is not None


def test_held_object_and_robot_displacement_are_never_deferred():
    for held, robot in [(True, False), (False, True)]:
        ctrl, data = monitored_contact(held, robot)
        data.qpos[0], data.qvel[0] = .0021, .2
        ctrl.env.step(np.zeros(3))
        assert ctrl._furniture_watch['latch'] is not None


def test_unconfirmed_settling_cannot_start_navigation():
    from pamm.furniture_guard import FurnitureDisturbance
    import pytest
    ctrl, data = monitored_contact()
    with patch('pamm.release_verify.gripper_contacts', return_value=0), patch(
            'pamm.release_verify.support_evidence', return_value=False):
        data.qpos[0], data.qvel[0] = .003, .1
        ctrl.env.step(np.zeros(3))
        with pytest.raises(FurnitureDisturbance, match='released_support_not_settled'):
            ctrl.env.step(np.ones(3))


def test_review_policy_accepts_small_detached_settling_without_editing_physics():
    ctrl,data=monitored_contact()
    with patch.dict('os.environ',{'PAMM_PASSIVE_SUPPORT_POLICY':'bounded_review'}), patch(
            'pamm.release_verify.gripper_contacts',return_value=0), patch(
            'pamm.release_verify.support_evidence',return_value=True):
        data.qpos[0]=.0035
        ctrl.env.step(np.zeros(3))
        assert ctrl._furniture_watch['latch'] is None
        data.time=.6
        ctrl.env.step(np.zeros(3))
        assert data.qpos[0]==.0035
        assert not ctrl._furniture_watch['settling']
        assert ctrl._furniture_watch['passive_offsets']['0']==.0035
        assert not collect(ctrl,{})['rejected']
        data.contact[0].geom1=2
        data.qpos[0]=.0056
        ctrl.env.step(np.zeros(3))
        assert ctrl._furniture_watch['latch'] is not None


def test_review_policy_retains_held_collision_and_large_passive_limits():
    for held,robot,displacement in [(True,False,.0021),(False,True,.0021),(False,False,.011)]:
        ctrl,data=monitored_contact(held=held,robot=robot)
        with patch.dict('os.environ',{'PAMM_PASSIVE_SUPPORT_POLICY':'bounded_review'}), patch(
                'pamm.release_verify.gripper_contacts',return_value=0), patch(
                'pamm.release_verify.support_evidence',return_value=True):
            data.qpos[0]=displacement
            ctrl.env.step(np.zeros(3))
            assert ctrl._furniture_watch['latch'] is not None


def test_review_policy_rejects_unsettled_or_excess_residual_motion():
    for stable,displacement,elapsed in [(False,.003,2.6),(True,.006,.6)]:
        ctrl,data=monitored_contact()
        with patch.dict('os.environ',{'PAMM_PASSIVE_SUPPORT_POLICY':'bounded_review'}), patch(
                'pamm.release_verify.gripper_contacts',return_value=0), patch(
                'pamm.release_verify.support_evidence',return_value=stable):
            data.qpos[0]=displacement
            ctrl.env.step(np.zeros(3))
            data.time=elapsed
            ctrl.env.step(np.zeros(3))
            assert ctrl._furniture_watch['latch'] is not None


def test_review_policy_offsets_cannot_accumulate_beyond_original_residual_limit():
    ctrl, data = monitored_contact()
    with patch.dict('os.environ', {'PAMM_PASSIVE_SUPPORT_POLICY': 'bounded_review'}), patch(
            'pamm.release_verify.gripper_contacts', return_value=0), patch(
            'pamm.release_verify.support_evidence', return_value=True):
        for displacement, elapsed in [(.0035, 0.), (.0035, .6), (.006, .7), (.006, 1.3)]:
            data.qpos[0], data.time = displacement, elapsed
            ctrl.env.step(np.zeros(3))
        assert ctrl._furniture_watch['latch'] is not None


def test_approved_policy_and_archived_diagnostic_alias_have_identical_behavior():
    states = []
    for policy in ('bounded_support', 'bounded_review'):
        ctrl, data = monitored_contact()
        with patch.dict('os.environ', {'PAMM_PASSIVE_SUPPORT_POLICY': policy}), patch(
                'pamm.release_verify.gripper_contacts', return_value=0), patch(
                'pamm.release_verify.support_evidence', return_value=True):
            data.qpos[0] = .004
            ctrl.env.step(np.zeros(3))
            data.time = .6
            ctrl.env.step(np.zeros(3))
            states.append((ctrl._furniture_watch['latch'], ctrl._furniture_watch['passive_offsets']))
    assert states == [(None, {'0': .004}), (None, {'0': .004})]


def test_human_advisory_allows_withdrawal_preserves_detection():
    ctrl, data = monitored_contact(held=True)
    data.qpos[0] = .0021
    ctrl.env.step(np.zeros(3))
    assert ctrl._furniture_watch['latch']
    ctrl._human_contact_response = 'annotate_v2'
    ctrl.env.step(np.ones(3))
    assert ctrl._furniture_watch['latch']
    assert collect(ctrl, {})['rejected']
    data.qpos[0] = .001
    ctrl.env.step(np.zeros(3))
    assert ctrl._furniture_watch['latch'] is None
    assert ctrl._furniture_watch['last_advisory']
    assert data.qpos[0] == .001
