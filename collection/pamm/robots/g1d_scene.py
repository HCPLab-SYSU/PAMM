"""Transfer a screened PandaOmron scene to the G1-D model."""
from copy import deepcopy

import mujoco
import numpy as np

from . import g1d

ROBOT_PREFIXES = ('robot0_', 'gripper0_', 'mobilebase0_')
QPOS_SIZE = {mujoco.mjtJoint.mjJNT_FREE: 7, mujoco.mjtJoint.mjJNT_BALL: 4,
             mujoco.mjtJoint.mjJNT_SLIDE: 1, mujoco.mjtJoint.mjJNT_HINGE: 1}
QVEL_SIZE = {mujoco.mjtJoint.mjJNT_FREE: 6, mujoco.mjtJoint.mjJNT_BALL: 3,
             mujoco.mjtJoint.mjJNT_SLIDE: 1, mujoco.mjtJoint.mjJNT_HINGE: 1}
BACKOFF_STEP_M, BACKOFF_MAX_M, PENETRATION_OK_M = 0.03, 0.45, 0.003
TASK_ATTRIBUTES = ('_scene_admission_profile', '_semantic_specs', '_target_preference', '_staged_objects',
                   'grasp_frac', 'scene_admission')


def _scene_joints(m):
    for j in range(m.njnt):
        name = m.joint(j).name
        if name and not name.startswith(ROBOT_PREFIXES):
            yield j, name


def base_pose(m, d):
    b = m.body('mobilebase0_base').id
    R = d.xmat[b].reshape(3, 3)
    return d.xpos[b][:2].copy(), float(np.arctan2(R[1, 0], R[0, 0]))


def place_base(m, d, xy, yaw):
    """Set the planar base joints so that 'mobilebase0_base' sits at world (xy, yaw)."""
    adr = {k: m.joint(f'mobilebase0_joint_mobile_{k}').qposadr[0] for k in ('forward', 'side', 'yaw')}
    for k in adr.values():
        d.qpos[k] = 0.0
    mujoco.mj_kinematics(m, d)
    _, yaw0 = base_pose(m, d)
    d.qpos[adr['yaw']] = yaw - yaw0
    for _ in range(3):                                   # slides act along the (fixed) root axes
        mujoco.mj_kinematics(m, d)
        here, _ = base_pose(m, d)
        axes = [d.xaxis[m.joint(f'mobilebase0_joint_mobile_{k}').id][:2] for k in ('forward', 'side')]
        A = np.stack(axes, axis=1)
        step = np.linalg.solve(A, np.asarray(xy) - here)
        d.qpos[adr['forward']] += step[0]
        d.qpos[adr['side']] += step[1]
    mujoco.mj_kinematics(m, d)


def robot_penetration(m, d):
    """Deepest contact between the robot and anything else, and the pair."""
    mujoco.mj_forward(m, d)
    worst, pair = 0.0, None
    for c in d.contact[:d.ncon]:
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        if b1.startswith(ROBOT_PREFIXES) == b2.startswith(ROBOT_PREFIXES):
            continue
        if -c.dist > worst:
            worst, pair = -c.dist, (b1, b2)
    return worst, pair


def build_g1d_env(spec, seed):
    import pamm.envs.preference_tidy as PT
    try:
        from pamm.lw_containers import register
        register()
    except Exception:
        pass
    PT.PreferenceTidy.set_episode_spec(spec)
    env = g1d.create_g1d_env('PreferenceTidy', seed=seed, obj_registries=['lightwheel'])
    env.reset()
    return env


def transplant(ctx, side='right'):
    """Return (new context with the G1-D environment, report).  Closes the PandaOmron environment."""
    from pamm.collection_contract import manifest_digest
    from pamm.motion_primitives import ArmController
    from pamm.scene_setup import home_fx
    from collection.scripts.verify_scene_seed_contract import fixture_manifest

    src, src_ctrl = ctx['env'], ctx['ctrl']
    ms, ds = src.sim.model._model, src.sim.data._data
    env = build_g1d_env(ctx['scene_spec'], ctx['scene_seed'])
    try:
        m, d = env.sim.model._model, env.sim.data._data
        room = {name: {k: v for k, v in fx.items() if k in ('type', 'pos', 'size')} for name, fx in fixture_manifest(src).items()}
        room_g1d = {name: {k: v for k, v in fx.items() if k in ('type', 'pos', 'size')} for name, fx in fixture_manifest(env).items()}
        if manifest_digest(room) != manifest_digest(room_g1d):
            raise RuntimeError('G1-D room differs from the screened room')
        copied, missing = 0, []
        for j, name in _scene_joints(ms):
            try:
                jd = m.joint(name)
            except KeyError:
                missing.append(name)
                continue
            kind = ms.jnt_type[j]
            if m.jnt_type[jd.id] != kind:
                raise RuntimeError(f'joint {name} changed type')
            qs, qd = ms.jnt_qposadr[j], m.jnt_qposadr[jd.id]
            d.qpos[qd:qd + QPOS_SIZE[kind]] = ds.qpos[qs:qs + QPOS_SIZE[kind]]
            vd = m.jnt_dofadr[jd.id]
            d.qvel[vd:vd + QVEL_SIZE[kind]] = 0.0
            copied += 1
        if missing:
            raise RuntimeError(f'scene joints missing in the G1-D room: {missing[:5]}')
        xy, yaw = base_pose(ms, ds)
        heading = np.array([np.cos(yaw), np.sin(yaw)])
        backoff, (pen, pair) = 0.0, (None, None)
        while True:
            place_base(m, d, xy - heading * backoff, yaw)
            pen, pair = robot_penetration(m, d)
            if pen <= PENETRATION_OK_M or backoff >= BACKOFF_MAX_M - 1e-9:
                break
            backoff += BACKOFF_STEP_M
        state = env._active_arm
        state.switch(side)
        state.bind()                                     # targets at the transplanted pose
        ctrl = ArmController(env)
        for attr in TASK_ATTRIBUTES:
            if hasattr(src_ctrl, attr):
                setattr(ctrl, attr, deepcopy(getattr(src_ctrl, attr)))
        fixtures = {hn: home_fx(env, hn) for hn in ctx['fixtures']}
        report = dict(robot=g1d.ROBOT_NAME, source_robot='PandaOmron', scene_joints_copied=copied,
                      base_xy=xy.tolist(), base_yaw=yaw, base_backoff_m=round(backoff, 3),
                      base_penetration_m=round(float(pen), 4), base_contact=pair,
                      asset_dir=str(g1d.ASSET_DIR))
        assets_used = dict(ctx['assets_used'], robot=g1d.ROBOT_NAME, g1d_transplant=report)
        new = dict(ctx, env=env, ctrl=ctrl, fixtures=fixtures, assets_used=assets_used)
    except BaseException:
        env.close()
        raise
    src.close()
    return new, report
