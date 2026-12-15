"""Explicit generation-time constraints for fixtures outside the task."""


def latch_unused_dishwashers(env, homes):
    """Latch unused dishwasher doors with joint limits."""
    m, d = env.sim.model, env.sim.data
    targets = {fx.name for fx in homes.values() if fx is not None}
    locked = []
    for fixture in env.fixtures.values():
        if type(fixture).__name__ != "Dishwasher" or fixture.name in targets:
            continue
        for j in range(m.njnt):
            name = m.joint_id2name(j) or ""
            if not name.startswith(fixture.name + "_") or "door" not in name.lower() or int(m.jnt_type[j]) != 3:
                continue
            q = float(d.qpos[int(m.jnt_qposadr[j])])
            original = m.jnt_range[j].tolist()
            m.jnt_range[j] = [q - .001, q + .001]
            m.jnt_limited[j] = 1
            m.dof_frictionloss[int(m.jnt_dofadr[j])] = 50.0
            locked.append(dict(fixture=fixture.name, joint=name, angle=q,
                               original_range=original, limit_half_width=.001, frictionloss=50.0))
    env.scene_constraints = {"latched_dishwasher_doors": locked}
    env.sim.forward()
    return locked
