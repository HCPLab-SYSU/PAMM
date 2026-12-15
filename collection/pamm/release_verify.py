"""Check whether the released object follows the withdrawing gripper."""
from __future__ import annotations
import numpy as np

LIFT_M = 0.12
SETTLE_STEPS = 30
FOLLOW_TOL = 0.04
EEF_MIN_MOVE = 0.05


def gripper_contacts(ctrl, body):
    """Count object contacts with fingers AND palm (handles can hook the palm)."""
    name = body[:-5] if body.endswith("_main") else body
    m, d = ctrl.env.sim.model, ctrl.env.sim.data
    count = 0
    for contact in d.contact[:int(d.ncon)]:
        a, b = m.geom_id2name(contact.geom1) or "", m.geom_id2name(contact.geom2) or ""
        if ((a.startswith("gripper0_") and b.startswith(name + "_")) or
                (b.startswith("gripper0_") and a.startswith(name + "_"))):
            count += 1
    return count


def classify_release(eef_delta, obj_delta, contacts, sticky=False,
                     follow_tol=FOLLOW_TOL):
    """Return True for separation, False for continued attachment, or None when motion is inconclusive."""
    if sticky:
        return False
    ed, od = np.asarray(eef_delta, float), np.asarray(obj_delta, float)
    if not (np.isfinite(ed).all() and np.isfinite(od).all()):
        return None
    if contacts == 0:
        return True
    distance = float(np.linalg.norm(ed))
    if distance < EEF_MIN_MOVE:
        return None
    along = float(np.dot(od, ed / distance))
    residual = float(np.linalg.norm(od - ed))
    if along > 0.5 * distance and residual <= follow_tol:
        return False
    if np.linalg.norm(od) <= follow_tol:
        return True
    return None


def support_evidence(ctrl, body):
    """Actual external support and velocities; gripper contact is not support."""
    from .home_status import supports_object, classify_home
    m, d = ctrl.env.sim.model, ctrl.env.sim.data
    prefix = body.removesuffix('_main') + '_'
    ids = {g for g in range(m.ngeom) if (m.geom_id2name(g) or '').startswith(prefix)}
    supported = False
    for contact in d.contact[:int(d.ncon)]:
        other = contact.geom2 if contact.geom1 in ids else contact.geom1 if contact.geom2 in ids else None
        if other is None or other in ids:
            continue
        name = m.geom_id2name(other) or ''
        if not name.startswith(('robot0_', 'gripper0_', 'mobilebase0_')):
            supported |= supports_object(contact, ids)
    bid = m.body_name2id(body)
    joint = int(m.body_jntadr[bid])
    if joint < 0:
        return False
    adr = int(m.jnt_dofadr[joint])
    return bool(classify_home(True, supported, True,
        float(np.linalg.norm(d.qvel[adr:adr+3])), float(np.linalg.norm(d.qvel[adr+3:adr+6]))))


def confirmed_detached_support(ctrl, body):
    """A recent release is usable only with current separation and support."""
    release = getattr(ctrl, 'last_release', {}) or {}
    return bool(getattr(ctrl, '_sticky_body', None) is None and
                release.get('body') == body and release.get('released') is True and
                gripper_contacts(ctrl, body) == 0 and support_evidence(ctrl, body))


def finish_open_release(ctrl, body):
    """Preview a horizontal withdrawal with open fingers and verify separation."""
    from .arm_recovery import contact_depth
    from .sim_state import preview_motion
    if getattr(ctrl, '_sticky_body', None) is not None:
        return False
    if gripper_contacts(ctrl, body) == 0 and support_evidence(ctrl, body):
        ctrl.last_release = dict(body=body, released=True, reason='separated_and_supported')
        return True
    if not support_evidence(ctrl, body):
        return False
    initial = np.asarray(ctrl.eef(), float).copy()
    direction = np.asarray(ctrl.obj_pos('mobilebase0_base')[:2])-initial[:2]
    length = float(np.linalg.norm(direction))
    if length < .01:
        return False
    target = initial + np.r_[direction/length*.08, 0.]

    def withdraw():
        p0, e0 = ctrl.obj_pos(body).copy(), ctrl.eef().copy()
        depth = contact_depth(ctrl)
        for _ in range(60):
            ctrl._step(target, grip=-1.0)
            if contact_depth(ctrl) < min(-.005, depth-.003):
                return False
            if np.linalg.norm(ctrl.eef()-target) < .015:
                break
        anchor = ctrl.eef().copy()
        for _ in range(20):
            ctrl._step(anchor, grip=-1.0)
        released = classify_release(ctrl.eef()-e0, ctrl.obj_pos(body)-p0,
                                    gripper_contacts(ctrl, body))
        return released is True and support_evidence(ctrl, body)

    with preview_motion(ctrl):
        safe = withdraw()
    if not safe:
        ctrl.last_release = dict(body=body, released=None, reason='open_withdrawal_unconfirmed')
        return False
    result = withdraw()
    ctrl.last_release = dict(body=body, released=True if result else None,
                             reason='open_withdrawal_supported' if result else 'open_withdrawal_unconfirmed')
    return result


def release_and_verify(ctrl, body, lift=LIFT_M, settle=SETTLE_STEPS,
                       follow_tol=FOLLOW_TOL, verbose=True, stop_when_supported=False):
    anchor = np.asarray(ctrl.eef(), float).copy()
    ctrl.open_gripper(20)
    for _ in range(int(settle)):
        ctrl._step(anchor, grip=-1.0)
    p1 = np.asarray(ctrl.obj_pos(body), float).copy()
    e1 = np.asarray(ctrl.eef(), float).copy()
    separated = (stop_when_supported and getattr(ctrl, '_sticky_body', None) is None
                 and gripper_contacts(ctrl, body) == 0 and support_evidence(ctrl, body))
    if not separated:
        target = e1 + np.array([0., 0., float(lift)])
        ctrl.reach(target, grip=-1.0, max_steps=90, tol=0.02)
    e2 = np.asarray(ctrl.eef(), float).copy()
    p2 = np.asarray(ctrl.obj_pos(body), float).copy()
    contacts = gripper_contacts(ctrl, body)
    released = classify_release(e2 - e1, p2 - p1, contacts,
                                getattr(ctrl, "_sticky_body", None) == body,
                                follow_tol)
    detail = dict(body=body, released=released, obj_settled=p1.tolist(),
                  obj_after=p2.tolist(), eef_moved=float(np.linalg.norm(e2 - e1)),
                  obj_follow=float(np.linalg.norm(p2 - p1)), obj_dz=float(p2[2] - p1[2]),
                  contacts=contacts)
    if stop_when_supported:
        detail['withdrawal'] = 'already_separated_and_supported' if separated else 'fixed_lift'
    ctrl.last_release = detail
    if verbose:
        print("    [release] %s released=%s eef_move=%.3f obj_move=%.3f dz=%+.3f contacts=%d"
              % (body, released, detail["eef_moved"], detail["obj_follow"],
                 detail["obj_dz"], contacts), flush=True)
    return released, detail
