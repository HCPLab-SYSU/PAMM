"""Interactive admission must not depend on a scripted physical grasp."""
import os
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from pamm.scene_placement import geometric_admission
from pamm.grasp_constraint import add_slots


def test_geometry_accepts_safe_route_without_ever_stepping_or_claiming_grasp():
    ctrl = SimpleNamespace(obj_pos=lambda _: np.array([0., 0., 1.]))
    with patch('pamm.navigation_cost.approach_options') as planner:
        planner.return_value = (None, [np.array([.5, 0.])])
        result = geometric_admission(ctrl, 'o0_main', [[.5, 0.]])
    assert result['ok'] is True
    assert result['physical_grasp_verified'] is None
    assert result['admission_profile'] == 'interactive'
    assert not hasattr(ctrl, 'env')  # A dynamic execution call could not succeed.


def test_geometry_still_rejects_far_stands_and_blocked_routes():
    ctrl = SimpleNamespace(obj_pos=lambda _: np.array([0., 0., 1.]))
    with patch('pamm.navigation_cost.approach_options') as planner:
        planner.return_value = (None, None)
        result = geometric_admission(ctrl, 'o0_main', [[.8, 0.], [.5, 0.]])
    assert not result['ok']
    assert result['attempts'][0]['reason'] == 'grasp_stand_distance'
    assert result['attempts'][1]['reason'] == 'no_geometric_base_route'
    assert planner.call_count == 1


def test_disabled_assist_does_not_even_compile_attachment_slots():
    root = ET.fromstring('<mujoco><worldbody/></mujoco>')
    with patch.dict(os.environ, PAMM_GRASP_ATTACHMENT='weld', PAMM_GRASP_ASSIST='0'):
        add_slots(SimpleNamespace(root=root), {'o0': SimpleNamespace(root_body='o0_main')})
    assert root.find('equality') is None


def test_assisted_model_still_receives_its_inactive_slot():
    root = ET.fromstring('<mujoco><worldbody><body name="hand">'
                        '<site name="gripper0_right_grip_site"/></body></worldbody></mujoco>')
    with patch.dict(os.environ, PAMM_GRASP_ATTACHMENT='weld', PAMM_GRASP_ASSIST='1'):
        add_slots(SimpleNamespace(root=root), {'o0': SimpleNamespace(root_body='o0_main')})
    constraint = root.find('equality/weld')
    assert constraint is not None
    assert constraint.get('active') == 'false'
