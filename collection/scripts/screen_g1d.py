"""Screen layouts for G1-D grasp and placement feasibility. Check each object in order and reserve
its placement spot for subsequent checks.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
from collection.scripts.park_bench import build_env
from pamm.robots import g1d_assist as G


def configs(paths):
    for path in paths:
        data = json.load(open(path))
        if isinstance(data, dict) and 'entries' in data:
            entries = data['entries'] if isinstance(data['entries'], list) else list(data['entries'].values())
            for entry in entries:
                yield entry['id'], entry['config']
        else:
            yield Path(path).stem, data


def screen_object(env, r, name, travel_q, lift_h):
    row = dict(object=name, home_kind=env.specs[name].get('home'))
    centre = np.asarray(env.ctrl.obj_pos(name + '_main'), float)
    low, _ = env.ctrl._obj_z_range(name + '_main')
    plans = {}
    key = lambda xy: tuple(np.round(np.asarray(xy, float)[:2], 4))

    def verify_grasp(xy, yaw, raised=False):
        # Use the robot's arrival posture to verify each stance.
        v = G.travel_posed(G.virtual_robot(r, xy, yaw, env=env), G.LIFT_MAX if raised else lift_h, travel_q)
        plan, why = G.grasp_plan(env, name, v)
        if plan is not None:
            plans[key(xy)] = plan
        return plan is not None, why
    reference = G.grasp_reference(env, name, r.base()[0])
    found = G.find_stand(env, r, centre, reference, travel_q, lift_h, verify=verify_grasp)
    row.update(grasp=bool(found and found.get('verified')), grasp_distance=found and found.get('distance'),
               grasp_raised=found and found.get('raised'))
    if not row['grasp']:
        row['grasp_why'] = (found or {}).get('rejected', [{}])[-1:] if found else 'no stand'
        return row
    plan = plans[key(found['stand'])]
    row['grasp_style'] = plan.get('style')
    below = float(plan['point'][2] - (centre[2] + low))         # object bottom under the hand while carried
    # the hand keeps its orientation relative to the base while carried (tuck and drive), so it turns with the base
    rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
    R_base = rz(-float(found['yaw'])) @ np.asarray(plan['R_world'], float)
    from pamm.assist import home_point
    facing = np.asarray(home_point(env, name), float)
    if len(facing) < 3:
        facing = np.r_[facing[:2], G.home_support(env, name) + 0.05]
    # the object's place in the hand (base frame of the grasp stand), carried in the travel pose
    off_base = (rz(-float(found['yaw'])) @ np.r_[centre[:2] - np.asarray(plan['point'], float)[:2], 0.])[:2]
    placed = {}

    def verify_home(xy, yaw, raised=False):
        v = G.travel_posed(G.virtual_robot(r, xy, yaw, env=env), G.LIFT_MAX if raised else lift_h, travel_q)
        hand_p = G.Robot.hand(v)[0]
        R_world = rz(float(yaw)) @ R_base
        v.hand = lambda: (hand_p.copy(), R_world.copy())
        v.held_offset = (rz(float(yaw)) @ np.r_[off_base, 0.])[:2]
        v.held_below = below
        try:
            plan_h, why = G.place_plan(env, name, 'home', v)
        except G.AssistError as exc:
            plan_h, why = None, str(exc)
        if plan_h is not None:
            placed[key(xy)] = (np.asarray(plan_h['point'], float)[:2] + v.held_offset, plan_h.get('support'))
        return plan_h is not None, why
    found = G.find_stand(env, r, facing, None, travel_q, lift_h, verify=verify_home)
    row.update(home=bool(found and found.get('verified')), home_distance=found and found.get('distance'),
               home_raised=found and found.get('raised'))
    if not row['home']:
        row['home_why'] = (found or {}).get('rejected', [{}])[-1:] if found else 'no stand'
    elif key(found['stand']) in placed:
        spot, support = placed[key(found['stand'])]
        row['home_spot'] = np.round(spot, 3).tolist()
        put_home(env, name, spot, support, low)
    return row


def put_home(env, name, xy, support, low):
    """Move the object to its home spot (free joint) and mark it home, as if it had been put down."""
    import mujoco
    m, d = env.env.sim.model._model, env.env.sim.data._data
    body = m.body(name + '_main').id
    while body and m.body_jntnum[body] == 0 and m.body_parentid[body]:
        body = m.body_parentid[body]
    jnt = m.body_jntadr[body]
    if jnt < 0 or m.jnt_type[jnt] != mujoco.mjtJoint.mjJNT_FREE:
        return
    a = m.jnt_qposadr[jnt]
    centre = np.asarray(env.ctrl.obj_pos(name + '_main'), float)
    z = (float(support) if support is not None else centre[2] + low) - low + 0.003
    d.qpos[a:a + 3] += np.r_[np.asarray(xy, float) - centre[:2], z - centre[2]]
    d.qvel[m.jnt_dofadr[jnt]:m.jnt_dofadr[jnt] + 6] = 0
    mujoco.mj_forward(m, d)
    env.states[name]['home'] = True
    env.states[name]['pos'] = np.asarray(env.ctrl.obj_pos(name + '_main'), float).tolist()


def check_layout(layout, cfg, out):
    cfg = {k: v for k, v in cfg.items() if k not in ('expected_room_identity', 'expected_initial_state_id')}
    start = time.monotonic()
    rows, env = [], None
    try:
        env = build_env(dict(config=cfg, mode='guided'))
        r = G.get_robot(env)
        R_T = r.torso_at(0.0, 0.0)[0].T @ r.hand()[1]
        lift_h = G.travel_lift(env, r)
        q, ep, _, _ = r.ik(lift_h, 0.0, G.travel_hand(r), R_T)
        for name in sorted(env.states):
            if env.states[name].get('home') is True:
                continue
            try:
                row = screen_object(env, r, name, q if ep < 0.02 else None, lift_h)
            except Exception as exc:
                row = dict(object=name, error=repr(exc)[:200])
            rows.append(dict(row, layout=layout))
            print(json.dumps(rows[-1], default=str), file=out, flush=True)
    except Exception as exc:
        rows.append(dict(layout=layout, error=repr(exc)[:400]))
        print(json.dumps(rows[-1]), file=out, flush=True)
    finally:
        if env is not None:
            env.close()
    bad = [x.get('object') for x in rows if not (x.get('grasp') and x.get('home'))]
    print(json.dumps(dict(layout=layout, suitable=bool(rows) and not bad, objects=len(rows),
                          failing=bad, s=round(time.monotonic()-start, 1))), file=out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path); parser.add_argument('configs', nargs='+', type=Path)
    args = parser.parse_args()
    if os.environ.get('PAMM_ROBOT') != 'G1DDex1':
        parser.error('set PAMM_ROBOT=G1DDex1 and provide the authorized matching G1-D model')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        with args.output.open() as stream:
            for line in stream:
                row = json.loads(line)
                if 'suitable' in row:
                    done.add(row['layout'])
    with args.output.open('a') as out:
        for layout, cfg in configs(args.configs):
            if layout not in done:
                check_layout(layout, cfg, out)
                done.add(layout)


if __name__ == '__main__':
    main()
