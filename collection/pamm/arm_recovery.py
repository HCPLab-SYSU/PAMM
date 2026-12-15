"""Bounded Cartesian recovery along reachable joint-space waypoints."""
from __future__ import annotations
import numpy as np


def contact_depth(ctrl):
    m, d = ctrl.env.sim.model, ctrl.env.sim.data
    depth = 0.0
    for c in d.contact[:int(d.ncon)]:
        a, b = m.geom_id2name(c.geom1) or "", m.geom_id2name(c.geom2) or ""
        if a.startswith(("robot0_", "gripper0_")) or b.startswith(("robot0_", "gripper0_")):
            # Normal contact between the two open gripper fingers is irrelevant.
            if a.startswith("gripper0_") and b.startswith("gripper0_"):
                continue
            depth = min(depth, float(c.dist))
    return depth


def recover_arm(ctrl, max_steps=360, joint_step=0.20):
    """Use joint-space waypoints to recover from an extended elbow."""
    if ctrl.gripper_holding_anything() or ctrl._sticky_body is not None:
        return False
    import mujoco
    from scipy.spatial.transform import Rotation
    model = ctrl.env.sim.model._model
    fk = mujoco.MjData(model)
    sid = ctrl.env.sim.model.site_name2id("gripper0_right_grip_site")
    initial_depth = contact_depth(ctrl)
    old_yaw = ctrl._hold_yaw
    ctrl._hold_yaw = None
    try:
        for step in range(max_steps):
            q = np.array([ctrl.env.sim.data.qpos[a] for a in ctrl.arm_adr])
            error = ctrl.arm_q0 - q
            if np.max(np.abs(error)) < 0.10:
                print("    [reset-recovery] joint waypoints converged steps=%d" % step, flush=True)
                return True
            if contact_depth(ctrl) < min(-0.005, initial_depth - 0.003):
                print("    [reset-recovery] stopped: contact deepened", flush=True)
                return False
            fk.qpos[:] = ctrl.env.sim.data.qpos
            fk.qpos[ctrl.arm_adr] = q + np.clip(error, -joint_step, joint_step)
            mujoco.mj_forward(model, fk)
            position = fk.site_xpos[sid].copy()
            target_R = fk.site_xmat[sid].reshape(3, 3).copy()
            current_R = np.array(ctrl.env.sim.data.get_site_xmat(
                "gripper0_right_grip_site")).reshape(3, 3)
            rotation = Rotation.from_matrix(target_R @ current_R.T).as_rotvec()
            base_R = ctrl._base_R()
            action = np.zeros(ctrl.dim)
            action[ctrl.a0:ctrl.a0 + 3] = np.clip(ctrl.gain * (base_R.T @ (position - ctrl.eef())), -1, 1)
            action[ctrl.a0 + 3:ctrl.a0 + 6] = np.clip(2 * (base_R.T @ rotation), -1, 1)
            action[ctrl.g0:ctrl.g1] = -1
            ctrl.env.step(action)
            ctrl._post_step_sticky()
            if ctrl.on_step is not None:
                ctrl.on_step(action)
        print("    [reset-recovery] exhausted: max joint error=%.3f" % np.max(np.abs(error)), flush=True)
        return False
    finally:
        ctrl._hold_yaw = old_yaw
