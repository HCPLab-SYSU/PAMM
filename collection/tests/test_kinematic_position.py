import numpy as np
import pytest


def test_stale_world_cache_and_offset_yaw_are_read_without_live_mutation():
    mujoco = pytest.importorskip('mujoco')
    from pamm.kinematic_position import BodyPosition
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="mobilebase0_base" pos="2 3 0">
        <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
        <joint type="hinge" axis="0 0 1" pos="0.2 0.1 0"/>
        <geom size="0.1" mass="1"/>
      </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    stale = data.xpos.copy()
    data.qpos[:] = [0.3, -0.2, np.pi/2]
    data.qacc_warmstart[:] = [1., 2., 3.]
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    before = np.empty(mujoco.mj_stateSize(model, spec))
    after = before.copy()
    mujoco.mj_getState(model, data, before, spec)
    position = BodyPosition(model)(data)
    mujoco.mj_getState(model, data, after, spec)
    np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(stale, data.xpos)
    # Translation plus rotation about the explicitly offset yaw pivot.
    np.testing.assert_allclose(position, [2.6, 2.7], atol=1e-12)
