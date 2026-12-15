import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET
import numpy as np


@unittest.skipUnless(os.environ.get('PAMM_RUN_SIM_TESTS') == '1', 'requires MuJoCo runtime')
class PhysicalGraspTest(unittest.TestCase):
    def setUp(self):
        import mujoco
        from robosuite.utils.binding_utils import MjSim
        from pamm.grasp_constraint import add_slots
        self.mj = mujoco
        root = ET.fromstring('<mujoco><option timestep="0.002"/><worldbody>'
            '<body name="hand" mocap="true" pos="0 0 1"><geom size=".01" contype="0" conaffinity="0"/>'
            '<site name="gripper0_right_grip_site"/></body>'
            '<body name="o0_main" pos=".025 0 .92" quat=".965925826 0 .258819045 0">'
            '<freejoint/><geom size=".02" mass=".2"/></body></worldbody></mujoco>')
        with patch.dict(os.environ, PAMM_GRASP_ASSIST='1', PAMM_GRASP_ATTACHMENT='weld'):
            add_slots(SimpleNamespace(root=root), {'o0': SimpleNamespace(root_body='o0_main')})
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        self.sim = MjSim(self.model)
        self.sim.forward()
        self.env = SimpleNamespace(sim=self.sim, robots=[])
        self.ctrl = SimpleNamespace(env=self.env, on_step=None, _sticky_body='o0_main')

    def test_capture_never_snaps_and_weld_carries_rotation_until_release(self):
        from pamm.grasp_constraint import capture, release
        before_qpos, before_qvel = self.sim.data.qpos.copy(), self.sim.data.qvel.copy()
        saved = capture(self.sim, 'o0_main')
        np.testing.assert_array_equal(self.sim.data.qpos, before_qpos)
        np.testing.assert_array_equal(self.sim.data.qvel, before_qvel)
        self.sim.data.mocap_pos[0] += [.04, .02, .03]
        for _ in range(200):
            self.mj.mj_step(self.model, self.sim.data._data)
        self.sim.forward()
        np.testing.assert_allclose(self.sim.data.qpos[:3]-self.sim.data.mocap_pos[0],
                                   saved['relative_position'], atol=.002)
        np.testing.assert_allclose(self.sim.data.qpos[3:7], saved['relative_quaternion'], atol=.001)
        release(self.sim)
        height = self.sim.data.qpos[2]
        for _ in range(50):
            self.mj.mj_step(self.model, self.sim.data._data)
        self.assertLess(self.sim.data.qpos[2], height-.02)

    def test_preview_restores_runtime_parameters_and_activation(self):
        from pamm.grasp_constraint import capture, checkpoint, release
        from pamm.sim_state import preview_motion
        capture(self.sim, 'o0_main')
        before = checkpoint(self.sim)
        with preview_motion(self.ctrl):
            release(self.sim)
            self.model.eq_data[0, 3] += .1
            for _ in range(10):
                self.mj.mj_step(self.model, self.sim.data._data)
        self.assertEqual(checkpoint(self.sim), before)

    def test_checkpoint_restores_constraint_before_continuous_physics(self):
        from pamm.grasp_constraint import capture, release, checkpoint
        from pamm.replay_state import snapshot, restore_physics, restore_controller
        capture(self.sim, 'o0_main')
        start = snapshot(self.ctrl)
        expected_attachment = checkpoint(self.sim)
        for _ in range(100):
            self.mj.mj_step(self.model, self.sim.data._data)
        expected = self.sim.data.qpos.copy()
        release(self.sim)
        self.model.eq_data[0, 3] += .3
        restore_physics(self.env, start)
        restore_controller(self.ctrl, start)
        self.assertEqual(checkpoint(self.sim), expected_attachment)
        for _ in range(100):
            self.mj.mj_step(self.model, self.sim.data._data)
        np.testing.assert_array_equal(self.sim.data.qpos, expected)

    def test_rest_reference_does_not_change_live_solver_state(self):
        from robosuite.utils.binding_utils import MjSim
        from pamm.motion_primitives import ArmController
        from pamm.replay_state import snapshot
        model = self.mj.MjModel.from_xml_string('<mujoco><worldbody>'
            '<body name="mobilebase0_base" pos="1 2 .1"><body name="arm" pos="0 0 1">'
            '<joint axis="0 1 0"/><geom size=".1" mass="1"/>'
            '<site name="gripper0_right_grip_site" pos=".2 0 0"/>'
            '</body></body></worldbody></mujoco>')
        sim = MjSim(model)
        sim.data.qpos[0] = .7
        sim.data.qacc_warmstart[0] = 12.34
        ctrl = SimpleNamespace(env=SimpleNamespace(sim=sim,robots=[]), arm_adr=[0],
                               arm_q0=[0.],torso_adr=None)
        before = snapshot(ctrl)['state']
        ArmController._calibrate_rest_pose(ctrl)
        np.testing.assert_array_equal(snapshot(ctrl)['state'],before)
        np.testing.assert_allclose(ctrl._rest_eef_base,[.2,0,1.1],atol=1e-14)
        np.testing.assert_allclose(ctrl._rest_R_base,np.eye(3),atol=1e-14)
