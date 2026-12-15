import os
import unittest
import numpy as np


@unittest.skipUnless(os.environ.get('PAMM_RUN_SIM_TESTS')=='1','requires MuJoCo runtime')
class ObservationViewTest(unittest.TestCase):
    def test_fresh_pose_does_not_change_live_state_or_stale_caches(self):
        import mujoco
        from robosuite.utils.binding_utils import MjSim
        from pamm.observation_view import ObservationView
        model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="falling" pos="0 0 1">'
            '<freejoint/><geom type="sphere" size=".03" mass="1"/></body></worldbody></mujoco>')
        sim=MjSim(model)
        mujoco.mj_forward(model,sim.data._data)
        for _ in range(10):
            mujoco.mj_step(model,sim.data._data)
        spec=mujoco.mjtState.mjSTATE_INTEGRATION
        before=np.empty(mujoco.mj_stateSize(model,spec))
        mujoco.mj_getState(model,sim.data._data,before,spec)
        stale=sim.data.body_xpos.copy()
        self.assertNotEqual(float(stale[1,2]),float(sim.data.qpos[2]))
        view=ObservationView(sim)
        try:
            fresh=view.refresh(sim)
            self.assertAlmostEqual(float(fresh.body_xpos[1,2]),float(sim.data.qpos[2]),places=14)
            after=np.empty_like(before)
            mujoco.mj_getState(model,sim.data._data,after,spec)
            np.testing.assert_array_equal(after,before)
            np.testing.assert_array_equal(sim.data.body_xpos,stale)
            # Identical next dynamics with and without the observation read.
            reference=mujoco.MjData(model)
            mujoco.mj_setState(model,reference,before,spec)
            mujoco.mj_step(model,reference)
            mujoco.mj_step(model,sim.data._data)
            np.testing.assert_array_equal(reference.qpos,sim.data.qpos)
            np.testing.assert_array_equal(reference.qvel,sim.data.qvel)
        finally:
            view.close()

    def test_top_view_spans_exactly_the_requested_bounds(self):
        import mujoco
        from robosuite.utils.binding_utils import MjSim
        from pamm.observation_view import ObservationView
        # Two bright posts (visual group 1, the one the view shows) at known x/y.
        model=mujoco.MjModel.from_xml_string('<mujoco><visual><headlight ambient="1 1 1"/></visual><worldbody>'
            '<geom type="box" size=".05 .05 .05" pos="-1.5 1 0" rgba="1 1 1 1" group="1"/>'
            '<geom type="box" size=".05 .05 .05" pos="1 -1.5 0" rgba="1 1 1 1" group="1"/>'
            '</worldbody></mujoco>')
        sim=MjSim(model)
        mujoco.mj_forward(model,sim.data._data)
        view=ObservationView(sim)
        try:
            view.refresh(sim)
            size, bounds = 100, (-2., -2., 2., 2.)
            image=view.render_top(size,bounds).max(axis=2)
            ys,xs=np.nonzero(image>128)
            # Page mapping: x right, north (+y) up, bounds edge to edge.
            for wx,wy in ((-1.5,1.),(1.,-1.5)):
                px,py=(wx-bounds[0])/(bounds[2]-bounds[0])*size,(bounds[3]-wy)/(bounds[3]-bounds[1])*size
                near=(abs(xs-px)<3)&(abs(ys-py)<3)
                self.assertTrue(near.any(),f'post at {(wx,wy)} not drawn near pixel {(px,py)}')
            self.assertLess(xs.max()-xs.min(),size*.70)
            self.assertGreater(xs.max()-xs.min(),size*.55)
        finally:
            view.close()
