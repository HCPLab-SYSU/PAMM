"""Regression cases from rejected layouts and stacked drawer objects."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from pamm import home_status


def contact(lower, upper):
    return SimpleNamespace(geom1=lower, geom2=upper, frame=[0., 0., 1.], dist=0.)


def fixture_scene(contacts, *, inside=('o0', 'o1', 'o2'), held=None):
    names = ['o0_g0', 'o1_g0', 'o2_g0', 'drawer_floor', 'gripper0_pad']
    bodies = {f'o{i}_main': i for i in range(3)}
    model = SimpleNamespace(ngeom=len(names), geom_id2name=names.__getitem__,
                            body_name2id=bodies.__getitem__, body_jntadr=np.arange(3),
                            jnt_dofadr=np.arange(3) * 6)
    data = SimpleNamespace(contact=contacts, ncon=len(contacts), qvel=np.zeros(18))
    ctrl = SimpleNamespace(_sticky_body=held)
    env = SimpleNamespace(sim=SimpleNamespace(model=model, data=data),
                          objects={f'o{i}': object() for i in range(3)}, inside=set(inside),
                          _mm_controller=ctrl)
    return env, SimpleNamespace(name='drawer'), ctrl


def verdict(env, fixture, ctrl):
    with patch('pamm.motion_primitives._obj_in_container_geometry',
               side_effect=lambda env, name, fixture: name in env.inside):
        return home_status.evaluate_home(env, 'o0', fixture, 'drawer', ctrl)


def test_grounded_two_level_stack_counts_as_home():
    env, fixture, ctrl = fixture_scene([contact(3, 2), contact(2, 1), contact(1, 0)])
    assert verdict(env, fixture, ctrl)


def test_floating_stack_is_not_home_even_at_zero_velocity():
    env, fixture, ctrl = fixture_scene([contact(1, 0)])
    assert not verdict(env, fixture, ctrl)


@pytest.mark.parametrize('held', [None, 'o1_main'])
def test_stack_supported_by_the_gripper_is_not_home(held):
    contacts = [contact(3, 1), contact(1, 0)]
    if held is None:
        contacts.append(contact(4, 1))
    env, fixture, ctrl = fixture_scene(contacts, held=held)
    assert not verdict(env, fixture, ctrl)


def test_support_outside_this_container_is_not_home():
    env, fixture, ctrl = fixture_scene([contact(3, 1), contact(1, 0)], inside=('o0',))
    assert not verdict(env, fixture, ctrl)


def test_moving_support_is_not_home():
    env, fixture, ctrl = fixture_scene([contact(3, 1), contact(1, 0)])
    env.sim.data.qvel[6] = .2
    assert not verdict(env, fixture, ctrl)


def test_cyclic_contacts_without_fixture_support_are_not_home():
    env, fixture, ctrl = fixture_scene([contact(1, 0), contact(0, 1)])
    assert not verdict(env, fixture, ctrl)


def test_geometry_not_contacts_remains_cached_for_drawers():
    env = SimpleNamespace(sim=SimpleNamespace(model=object(), data=SimpleNamespace(qpos=np.zeros(1))),
                          objects={'o0': None, 'o1': None, 'c_tray': None}, _mm_region_cache_enabled=True)
    poses = {'o0_main': 0, 'o1_main': 0, 'c_tray_main': 0}
    calls = []
    def calc():
        calls.append(1)
        return True
    with patch('pamm.furniture_guard.joint_geometry', return_value=({}, {})), \
         patch('pamm.interactive_fastpath.pose_signature', side_effect=lambda _, body: poses[body]):
        assert home_status._region(env, 'o0', 'drawer', calc)
        poses['o1_main'] = 1
        assert home_status._region(env, 'o0', 'drawer', calc)
    assert len(calls) == 1


def test_tray_result_refreshes_when_a_neighbour_moves():
    env = SimpleNamespace(sim=SimpleNamespace(model=object(), data=SimpleNamespace(qpos=np.zeros(1))),
                          objects={'o0': None, 'o1': None, 'c_tray': None}, _mm_region_cache_enabled=True)
    poses = {'o0_main': 0, 'o1_main': 0, 'c_tray_main': 0}
    with patch('pamm.furniture_guard.joint_geometry', return_value=({}, {})), \
         patch('pamm.interactive_fastpath.pose_signature', side_effect=lambda _, body: poses[body]), \
         patch('pamm.geometry_query.object_contacts', return_value=[]):
        assert home_status._region(env, 'o0', 'c_tray', lambda: False) is False
        poses['o1_main'] = 1
        assert home_status._region(env, 'o0', 'c_tray', lambda: True) is True


def test_tray_result_refreshes_when_contact_changes_without_pose_change():
    env = SimpleNamespace(sim=SimpleNamespace(model=object(), data=SimpleNamespace(qpos=np.zeros(1))),
                          objects={'o0': None, 'c_tray': None}, _mm_region_cache_enabled=True)
    contacts = [contact(3, 0)]
    with patch('pamm.furniture_guard.joint_geometry', return_value=({}, {})), \
         patch('pamm.interactive_fastpath.pose_signature', return_value=0), \
         patch('pamm.geometry_query.object_contacts', side_effect=lambda *_: contacts):
        assert home_status._region(env, 'o0', 'c_tray', lambda: True) is True
        contacts.clear()
        assert home_status._region(env, 'o0', 'c_tray', lambda: False) is False
