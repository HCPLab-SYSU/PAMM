"""Transactional motion previews used before a recorded rollout starts."""
from contextlib import contextmanager
from copy import deepcopy
import random
import numpy as np


def _plain(value):
    if value is None or isinstance(value, (str, bytes, int, float, bool, np.generic, np.ndarray)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_plain(v) for v in value)
    if isinstance(value, dict):
        return all(_plain(k) and _plain(v) for k, v in value.items())
    return False


# Keep navigation grids keyed by door state and inflation across live planning previews.
_KEPT_CACHES = ("_nav_grid_cache", "_nav_soft_cache")


@contextmanager
def preview_motion(ctrl):
    """Restore physics, controller goals, gripper commands and episode clocks.

    Restoring only qpos/qvel leaves time, warm starts, controller goals and
    initialization caches from the preview in the following recording.
    """
    env, sim = ctrl.env, ctrl.env.sim
    state = deepcopy(sim.get_state())
    from .grasp_constraint import checkpoint, restore
    attachment = checkpoint(sim)
    extra = {name: np.array(getattr(sim.data, name), copy=True)
             for name in ("ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat", "userdata")
             if hasattr(sim.data, name)}
    external = ("env", "on_step", "_live_planner")
    ctrl_state = {k: deepcopy(v) for k, v in vars(ctrl).items() if k not in external}
    # navigation_task also owns these containers in its suspended stack frame.
    # Replacing them would lose later real distance and retain speculative rows.
    navigation_refs = {k:getattr(ctrl,k) for k in ('_navigation_active','_navigation_records')
                       if isinstance(getattr(ctrl,k,None),(dict,list))}
    callback = ctrl.on_step
    clocks = {k: deepcopy(getattr(env, k)) for k in ("timestep", "cur_time", "done", "_obs_cache") if hasattr(env, k)}
    controllers, grippers, buffers = [], [], []
    for robot in env.robots:
        for part in robot.part_controllers.values():
            controllers.append((part, {k: deepcopy(v) for k, v in vars(part).items() if _plain(v)}))
        for grip in robot.gripper.values():
            grippers.append((grip, deepcopy(grip.current_action)))
        buffers.append((robot, {k: deepcopy(v) for k, v in vars(robot).items() if k.startswith("recent_")}))
    numpy_rng, python_rng = np.random.get_state(), random.getstate()
    rng = getattr(env, "rng", None)
    env_rng = deepcopy(rng.bit_generator.state) if hasattr(rng, "bit_generator") else None
    ctrl.on_step = None
    try:
        yield
    finally:
        kept = ({k: getattr(ctrl, k) for k in _KEPT_CACHES if isinstance(getattr(ctrl, k, None), dict)}
                if getattr(ctrl, "_planning_memo", False) else {})
        restore(sim, attachment)
        sim.set_state(state)
        sim.forward()
        for name, value in extra.items():
            getattr(sim.data, name)[:] = value
        for k in list(vars(ctrl)):
            if k not in external and k not in ctrl_state:
                delattr(ctrl, k)
        vars(ctrl).update(ctrl_state)
        for key, original in navigation_refs.items():
            restored=ctrl_state[key]
            if isinstance(original,dict):
                original.clear()
                original.update(restored)
            else:
                original[:]=restored
            setattr(ctrl,key,original)
        ctrl.on_step = callback
        for part, values in controllers:
            vars(part).update(values)
        for grip, action in grippers:
            grip.current_action = action
        for robot, values in buffers:
            vars(robot).update(values)
        for k, v in clocks.items():
            setattr(env, k, v)
        np.random.set_state(numpy_rng)
        random.setstate(python_rng)
        if env_rng is not None:
            rng.bit_generator.state = env_rng
        for k, v in kept.items():
            merged = dict(getattr(ctrl, k, None) or {})
            merged.update(v)
            setattr(ctrl, k, merged)
