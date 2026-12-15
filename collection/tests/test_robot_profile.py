import inspect
from types import SimpleNamespace

import pytest

from pamm.robots import profile


def test_every_robot_has_a_profile_with_the_same_interface():
    names = [n for n, v in vars(profile.RobotProfile).items() if not n.startswith('_')]
    for p in profile.PROFILES.values():
        assert p.name and p.action_dim and p.assist_module
        for n in names:
            assert hasattr(p, n), (p.name, n)
    assert profile.of(SimpleNamespace()) is profile.PROFILES['PandaOmron']        # no robot attribute: the Franka
    assert profile.of(SimpleNamespace(robot='G1DDex1')).name == 'G1DDex1'
    with pytest.raises(ValueError, match='Unknown PAMM_ROBOT'):
        profile.get('UR5')


def test_both_assist_modules_offer_the_same_entry_points():
    signatures = {}
    for p in profile.PROFILES.values():
        module = p.assists()
        signatures[p.name] = {n: list(inspect.signature(getattr(module, n)).parameters)
                              for n in ('create', 'recommend', 'retry_variants')}
        assert set(module.KINDS) == {'nav', 'grasp', 'place', 'tuck', 'move'}
    assert signatures['PandaOmron'] == signatures['G1DDex1']


def test_g1d_profile_keeps_the_background_recovery_it_had():
    g, f = profile.PROFILES['G1DDex1'], profile.PROFILES['PandaOmron']
    assert (g.plans_bound_to_stand, g.regrasp_replans_grip, g.regrasp_after_put_down_drop,
            g.drive_refuses_floor_objects, g.restand_other_after_missed) == (True, True, True, True, False)
    assert (f.plans_bound_to_stand, f.regrasp_replans_grip, f.regrasp_after_put_down_drop,
            f.drive_refuses_floor_objects, f.restand_other_after_missed) == (False, False, False, False, True)
    assert (g.stall_factor, f.stall_factor) == (1.5, 1.0)
    origin = dict(params=dict(object='o2'))
    assert g.dropped_object(SimpleNamespace(_g1d_grip=('o3', None)), {}) == 'o3'
    assert g.dropped_object(SimpleNamespace(), origin) == 'o2'
    assert f.dropped_object(SimpleNamespace(_g1d_grip=('o3', None)), origin) is None
