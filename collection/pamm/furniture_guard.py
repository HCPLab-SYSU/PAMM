"""Record furniture contacts and stop at the next complete action boundary."""
import os
import numpy as np

SCHEMA = 'mm-furniture-guard/4'
SLIDE_DELTA = .002
HINGE_DELTA = .01
CONTACT_DEPTH = .0005
SUPPORT_STABLE_SECONDS = .5
PASSIVE_RESIDUAL_LIMIT = .005
PASSIVE_TRANSIENT_LIMIT = .010
PASSIVE_SETTLE_TIMEOUT = 2.5


class FurnitureDisturbance(RuntimeError):
    pass


def disturbance(kind, displacement, depth, touched):
    return bool(touched and (depth >= CONTACT_DEPTH or abs(displacement) >=
                             (SLIDE_DELTA if kind == 2 else HINGE_DELTA)))


def planning_contact_rejected(distance, movable, fixed_tolerance=.002):
    """Check contact depth against the fixture tolerance."""
    return bool(distance <= -CONTACT_DEPTH if movable else distance < -fixed_tolerance)


def joint_geometry(env):
    """Share the exact articulated fixture geometry with route prediction.

    Cache only immutable topology and bind it to the active native model. This
    is not controller state and does not grow per-frame replay checkpoints.
    """
    m = env.sim.model
    cached = getattr(env, '_mm_furniture_topology', None)
    if cached is not None and cached[0] is m:
        return cached[1], cached[2]
    prefixes = tuple(name + '_' for name in env.fixtures)
    joints = {}
    for j in range(m.njnt):
        name = m.joint_id2name(j) or ''
        if int(m.jnt_type[j]) in (2, 3) and name.startswith(prefixes):
            joints[j] = dict(name=name, address=int(m.jnt_qposadr[j]), kind=int(m.jnt_type[j]))
    by_body = {int(m.jnt_bodyid[j]): j for j in joints}
    geom_joints = {}
    for g in range(m.ngeom):
        body = int(m.geom_bodyid[g])
        while body:
            if body in by_body:
                geom_joints[g] = by_body[body]
                break
            body = int(m.body_parentid[body])
    env._mm_furniture_topology = (m, joints, geom_joints)
    return joints, geom_joints


def install(ctrl):
    """Keep mutable audit state on ctrl, so preview_motion restores it too."""
    if os.environ.get('PAMM_COLLISION_NAV', '0') != '1':
        return
    env, sim = ctrl.env, ctrl.env.sim
    m, d = sim.model, sim.data
    joints, geom_joints = joint_geometry(env)
    names = [m.geom_id2name(g) or '' for g in range(m.ngeom)]
    robots = {g for g, name in enumerate(names) if name.startswith(('robot0_', 'mobilebase0_', 'gripper0_'))}
    robot_mask = np.array([g in robots for g in range(m.ngeom)])
    furniture_mask = np.array([g in geom_joints for g in range(m.ngeom)])
    prefix_masks = {}
    joint_keys = [(j, str(j), spec) for j, spec in joints.items()]
    joint_addresses = np.array([spec['address'] for _, _, spec in joint_keys], dtype=int)
    policy = os.environ.get('PAMM_PASSIVE_SUPPORT_POLICY', 'strict')
    if policy not in ('strict', 'bounded_support', 'bounded_review'):
        raise ValueError('Unknown passive support policy: ' + policy)
    ctrl._furniture_watch = dict(schema=SCHEMA, policy=policy, reference={}, touched=[], non_task_touched=[],
                                support_bodies={}, settling={}, latch=None, step=None)

    def substep():
        state = ctrl._furniture_watch
        row = state['step']
        if row is None:
            return
        row['substeps'] += 1
        state.setdefault('non_task_touched', [])
        state.setdefault('support_bodies', {})
        state.setdefault('settling', {})
        state.setdefault('passive_offsets', {})
        state.setdefault('passive_events', [])
        held = getattr(ctrl, '_sticky_body', None) or getattr(ctrl, '_observed_held_body', None)
        held_prefix = held.removesuffix('_main') + '_' if held else None
        placement = getattr(ctrl, '_placement_context', None) or {}
        placing_prefix = placement.get('body', '').removesuffix('_main')+'_' if placement.get('body') else None
        def moving(g):
            return g in robots or bool(held_prefix and names[g].startswith(held_prefix)) or bool(
                placing_prefix and names[g].startswith(placing_prefix))
        native = getattr(d, '_data', None)
        if native is not None:
            moving_mask = robot_mask.copy()
            for prefix in (held_prefix, placing_prefix):
                if prefix:
                    if prefix not in prefix_masks:
                        prefix_masks[prefix] = np.array([n.startswith(prefix) for n in names])
                    moving_mask |= prefix_masks[prefix]
            contacts = native.contact[:d.ncon]
            a, b = contacts.geom1, contacts.geom2
            possible = ~(contacts.dist > 0) & (moving_mask[a] != moving_mask[b]) & (
                (moving_mask[a] & furniture_mask[b]) | (moving_mask[b] & furniture_mask[a]))
            selected = (contacts[int(i)] for i in np.flatnonzero(possible))
        else:
            selected = d.contact[:d.ncon]
        for c in selected:
            a, b = int(c.geom1), int(c.geom2)
            if moving(a) == moving(b):
                continue
            other = b if moving(a) else a
            j = geom_joints.get(other)
            if j is None or float(c.dist) > 0:
                continue
            key = str(j)
            if key not in state['touched']:
                state['touched'].append(key)
            pair = names[a] + '|' + names[b]
            carried = a if moving(a) else b
            task_support = bool(placing_prefix and names[carried].startswith(placing_prefix) and
                placement.get('fixture') and names[other].startswith(placement['fixture']+'_') and
                float(c.frame[2])*(1 if carried == b else -1) > .5)
            if task_support:
                state['support_bodies'][key] = placement['body']
            elif key not in state['non_task_touched']:
                state['non_task_touched'].append(key)
            hit = row['contacts'].setdefault(pair, dict(pair=[names[a], names[b]], joint=joints[j]['name'],
                                                       depth=0., samples=0, task_support=task_support))
            hit['depth'] = max(hit['depth'], float(-c.dist))
            hit['samples'] += 1
            hit['task_support'] = hit['task_support'] and task_support
        # Displacement is always sampled, including untouched furniture. An
        # untouched joint cannot satisfy disturbance(), so avoid evaluating
        # contact/settling policy hundreds of times before any contact occurs.
        if not state['touched']:
            values = d.qpos[joint_addresses]
            row['displacement'].update({spec['name']: float(value)-state['reference'][key]
                for (_, key, spec), value in zip(joint_keys, values)})
            return
        policy = os.environ.get('PAMM_PASSIVE_SUPPORT_POLICY', 'strict')
        state['policy'] = policy
        for j, key, spec in joint_keys:
            delta = float(d.qpos[spec['address']]) - state['reference'][key]
            row['displacement'][spec['name']] = delta
            bounded_passive = policy in ('bounded_support', 'bounded_review')
            effective_delta = delta - state['passive_offsets'].get(key, 0.) if bounded_passive else delta
            depth = max((hit['depth'] for hit in row['contacts'].values()
                         if hit['joint'] == spec['name'] and not hit['task_support']), default=0.)
            detected = disturbance(spec['kind'], effective_delta, depth, key in state['touched'])
            if detected and key not in state['non_task_touched']:
                body = state['support_bodies'].get(key)
                if body and held is None:
                    from .release_verify import gripper_contacts, support_evidence
                    if gripper_contacts(ctrl, body) == 0:
                        speed = abs(float(d.qvel[int(m.jnt_dofadr[j])]))
                        stable = speed <= .01 and support_evidence(ctrl, body)
                        previous = state['settling'].get(key, {})
                        since = (previous.get('stable_since', float(d.time)) if stable else None)
                        if stable and since is None:
                            since = float(d.time)
                        confirmed = stable and float(d.time)-since >= SUPPORT_STABLE_SECONDS
                        if bounded_passive and spec['kind'] == 2:
                            onset = previous.get('onset', float(d.time))
                            if abs(delta) <= PASSIVE_TRANSIENT_LIMIT and float(d.time)-onset <= PASSIVE_SETTLE_TIMEOUT:
                                if confirmed and abs(delta) <= PASSIVE_RESIDUAL_LIMIT:
                                    state['passive_events'].append(dict(joint=spec['name'],body=body,
                                        onset=onset,settled=float(d.time),residual=effective_delta,
                                        original_reference=state['reference'][key],offset=delta,
                                        meaning='detached bottom support; bounded settling'))
                                    state['passive_offsets'][key] = delta
                                    state['settling'].pop(key, None)
                                    detected = False
                                elif not confirmed:
                                    state['settling'][key] = dict(joint=spec['name'],body=body,
                                        displacement=delta,joint_speed=speed,stable_since=since,onset=onset)
                                    detected = False
                        elif not confirmed:
                            # A detached object can excite a short drawer
                            # oscillation. Keep the original displacement
                            # threshold and judge its residual after settling.
                            state['settling'][key] = dict(joint=spec['name'], body=body,
                                displacement=delta, joint_speed=speed, stable_since=since)
                            detected = False
            if not disturbance(spec['kind'], effective_delta, depth, key in state['touched']):
                state['settling'].pop(key, None)
            if state['latch'] is None and detected:
                state['latch'] = dict(reason='non_task_furniture_disturbance', joint=spec['name'],
                                      displacement=delta, depth=depth, phase=row['phase'])
    # robosuite lite_physics uses step1 + step2; the other mode uses step.
    for method in ('step', 'step2'):
        original = getattr(sim, method)
        original = getattr(original, '_mm_furniture_original', original)
        def observed(*args, _original=original, **kwargs):
            result = _original(*args, **kwargs)
            if not getattr(ctrl, '_guard_per_control_step', False):
                substep()
            return result
        observed._mm_furniture_original = original
        setattr(sim, method, observed)
    original_step = getattr(env.step, '_mm_furniture_original', env.step)
    def guarded_step(action, *args, **kwargs):
        state = ctrl._furniture_watch
        advisory = getattr(ctrl, '_human_contact_response', 'strict') == 'annotate_v2'
        if advisory:
            state['last_advisory'] = state['latch'] or state.get('last_advisory')
            state['latch'] = None
        if state['latch'] is not None:
            raise FurnitureDisturbance(str(state['latch']))
        if not advisory and state.get('settling') and (
                np.any(np.abs(np.asarray(action)[ctrl.bb0:ctrl.bb1]) > 1e-8) or
                not getattr(ctrl, '_placement_context', None)):
            state['latch'] = dict(reason='released_support_not_settled',
                                  settling=state['settling'])
            raise FurnitureDisturbance(str(state['latch']))
        if not state['reference']:
            state['reference'] = {str(j): float(d.qpos[s['address']]) for j, s in joints.items()}
        phases = list(getattr(ctrl, '_motion_stack', []))
        monitored = bool(phases) or bool(np.any(np.abs(np.asarray(action)[ctrl.bb0:ctrl.bb1]) > 1e-8))
        state['step'] = (dict(substeps=0, contacts={}, displacement={}, phase=phases,
                              decision_id=getattr(ctrl, '_active_decision_id', None)) if monitored else None)
        before = ctrl.obj_pos('mobilebase0_base')[:2].copy()
        result = original_step(action, *args, **kwargs)
        if getattr(ctrl, '_guard_per_control_step', False):
            substep()  # one sample of the settled end-of-action contacts
        navigation_row = getattr(ctrl, '_navigation_active', None)
        if navigation_row is not None:
            navigation_row['actual_length'] += float(np.linalg.norm(
                ctrl.obj_pos('mobilebase0_base')[:2] - before))
        return result
    guarded_step._mm_furniture_original = original_step
    env.step = guarded_step


def frame_evidence(ctrl):
    from copy import deepcopy
    state = getattr(ctrl, '_furniture_watch', {})
    return deepcopy(dict(step=state.get('step'), stop=state.get('latch'),
                         response_policy=getattr(ctrl, '_human_contact_response', 'strict'),
                         settling=state.get('settling', {}),
                         passive_policy=os.environ.get('PAMM_PASSIVE_SUPPORT_POLICY', 'strict'),
                         passive_offsets=state.get('passive_offsets', {}),
                         passive_events=state.get('passive_events', [])))
