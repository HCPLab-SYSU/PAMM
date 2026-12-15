"""Preview tray landings with the placement primitive."""
import numpy as np
from .sim_state import preview_motion
from .tray_geometry import place_target, tray_status, tray_frame, collision_points, settled_placement_offset
from .home_status import evaluate_home


class TrayPreviewLimit(RuntimeError):
    pass


def seat_before_release(ctrl, body, hold_guard, max_steps=120):
    """Lower the held object using its current clearance above the tray floor."""
    from .tray_geometry import support_height, supported_positions
    env = ctrl.env
    samples = []
    stalled = 0
    previous = None
    horizontal_travel = 0.
    for step in range(max_steps + 1):
        frame = tray_frame(env)
        points = (collision_points(env, body)-frame[0]) @ frame[1]
        footprint = np.array([points[:, :2].min(0), points[:, :2].max(0)])
        floor = support_height(env, footprint, frame=frame, outline=points[:, :2])
        if not hold_guard():
            return dict(passed=False, reason="hold_lost", samples=samples)
        if floor is None:
            # Contact-driven tilt may carry a tip over the curved rim during
            # descent. Shift towards the nearest fully supported live shape,
            # without lowering further, and retain a small motion budget.
            centre = footprint.mean(0)
            point = next(supported_positions(env,body,points[:,:2]-centre,centre,frame=frame),None)
            if point is None or step == max_steps:
                return dict(passed=False,reason="support_lost",samples=samples)
            shift = point-centre
            length = float(np.linalg.norm(shift))
            if length > .04 or horizontal_travel+min(length,.008) > .04:
                return dict(passed=False,reason="support_correction_budget",samples=samples)
            delta = shift*min(1.,.008/max(length,1e-9))
            horizontal_travel += float(np.linalg.norm(delta))
            samples.append(dict(step=step,horizontal_correction=delta.tolist()))
            ctrl._step(ctrl.eef()+frame[1]@np.r_[delta,0.],1.)
            previous = None
            continue
        clearance = float(points[:, 2].min()-floor)
        if step % 8 == 0 or clearance <= .006:
            samples.append(dict(step=step, clearance=clearance))
        if clearance < -.002:
            return dict(passed=False, reason="floor_penetration", samples=samples)
        if clearance <= .006:
            return dict(passed=True, reason="near_support", samples=samples)
        if step == max_steps:
            break
        if previous is not None:
            stalled = stalled + 1 if previous-clearance < .0001 else 0
        if stalled >= 20:
            return dict(passed=False, reason="descent_stalled", samples=samples)
        previous = clearance
        # One physical control step at a time; remeasure before commanding more.
        distance = min(.008, clearance-.004)
        ctrl._step(ctrl.eef()-frame[1][:, 2]*distance, 1.)
    return dict(passed=False, reason="descent_budget", samples=samples)


def place_cycle(ctrl, body, hold_guard, offset=(0., 0.), slot=0, n_slots=1, height_bias=0., seat=False, edge_pack=False):
    env = ctrl.env
    release_checks = []
    release_outline = None
    seating = None

    def target_now():
        target = place_target(env, ctrl, body, slot=slot, n_slots=n_slots,edge_pack=edge_pack)
        return None if target is None else target + tray_frame(env)[1] @ np.r_[offset, height_bias]

    target = target_now()
    def release_clear():
        nonlocal release_outline, seating
        ok, details = tray_status(env, body, before_release=True)
        if ok and seat:
            seating = seat_before_release(ctrl, body, hold_guard)
            ok, details = tray_status(env, body, before_release=True)
            ok = ok and seating["passed"]
        origin,rotation,*_ = tray_frame(env)
        from scipy.spatial import ConvexHull
        points = ((collision_points(env,body)-origin)@rotation)[:,:2]
        release_outline = points[ConvexHull(points).vertices]
        from .tray_geometry import support_height
        floor = support_height(env,np.asarray(details['footprint']),outline=release_outline)
        details['floor_clearance'] = None if floor is None else details['bottom']-floor
        ok = ok and floor is not None and details['floor_clearance'] >= -.002
        release_checks.append(dict(details,passed=ok,eef=ctrl.eef().tolist()))
        return ok
    result = "target_invalid" if target is None else ctrl.place(body, target, hold_guard=hold_guard,
        retarget=target_now, release_guard=release_clear)
    released = bool(target is not None and getattr(ctrl, "last_release", {}).get("body") == body
                    and getattr(ctrl, "last_release", {}).get("released"))
    reset_ok = bool(ctrl.reset_arm()) if released else False
    if reset_ok:
        ctrl.retreat_from_fixture()
    origin, rotation, _, _, _ = tray_frame(env)
    points = (collision_points(env, body)-origin) @ rotation
    centre = (points[:, :2].min(0)+points[:, :2].max(0))/2
    home = evaluate_home(env, body, home="tray", ctrl=ctrl)
    correction = settled_placement_offset(env, body, release_outline=release_outline) if released and reset_ok and not home else None
    final_geometry = tray_status(env, body)[1]
    return dict(result=result, released=released, reset_ok=reset_ok, home=home.state,
                home_reason=home.reason, landing_centre=centre.tolist(),
                release_checks=release_checks,
                seating=seating,
                final_geometry=final_geometry,
                correction_reason=('release_and_settled_fit' if correction is not None else
                    'no_shared_supported_position' if released and reset_ok and not home else None),
                settling_offset=None if correction is None else correction.tolist(),
                passed=bool(released and reset_ok and home))


def verified_place(ctrl, body, hold_guard, slot=0, n_slots=1, max_preview_steps=1800,
                   edge_pack=False, height_correction=False, max_corrections=1):
    """Preview baseline and bounded corrections (one by default), then execute once.

    A failed preview leaves the live held object untouched. No failed physical
    release is retried. Other objects and drawers must survive each preview.
    """
    env = ctrl.env
    if max_corrections not in (0,1,2):
        raise ValueError('At most two bounded correction previews are supported')
    report = dict(body=body, previews=[])
    offset = np.zeros(2)
    height_bias = 0.

    def preview(delta, height=0.):
        with preview_motion(ctrl):
            initial = {n: ctrl.obj_pos(n+"_main").copy() for n in env.objects
                       if n != body.removesuffix("_main")}
            drawers = [(fx, ctrl.slide_open_frac(fx)) for fx in env.fixtures.values()
                       if type(fx).__name__ == "Drawer"]
            original_step, steps = env.step, 0

            def checked_step(action):
                nonlocal steps
                if steps >= max_preview_steps:
                    raise TrayPreviewLimit("motion_budget")
                steps += 1
                response = original_step(action)
                if steps % 8 == 0:
                    if any(np.linalg.norm(ctrl.obj_pos(n+"_main")-pos) > .025 for n, pos in initial.items()):
                        raise TrayPreviewLimit("other_object_disturbed")
                    if any(abs(ctrl.slide_open_frac(fx)-fraction) > .035 for fx, fraction in drawers):
                        raise TrayPreviewLimit("drawer_disturbed")
                return response

            env.step = checked_step
            try:
                result = place_cycle(ctrl, body, hold_guard, delta, slot, n_slots,
                                     height_bias=height,edge_pack=edge_pack)
            except TrayPreviewLimit as exc:
                result = dict(passed=False, reason=str(exc))
            finally:
                env.step = original_step
            return dict(result, steps=steps, offset=delta.tolist(),height_bias=height)

    baseline = preview(offset)
    report["previews"].append(baseline)
    accepted = baseline["passed"]
    previous = baseline
    for _ in range(max_corrections):
        if accepted:
            break
        vertical = 0.
        if height_correction and previous.get('released'):
            checks = previous.get('release_checks',[])
            clearance = checks[-1].get('floor_clearance') if checks else None
            if clearance is not None:
                vertical = -max(0.,clearance-.005)
        correction = previous.get('settling_offset')
        if correction is None and vertical == 0:
            break
        # Each correction is measured from the preceding physical preview.
        # Accumulate offsets rather than treating the latest delta as absolute.
        if correction is not None:
            offset = offset+np.asarray(correction)
        height_bias += vertical
        corrected = preview(offset,height_bias)
        report["previews"].append(corrected)
        accepted = corrected["passed"]
        previous = corrected
    ctrl.last_tray_placement = report
    if not accepted:
        report["result"] = "preview_rejected"
        return "target_invalid"
    actual = place_cycle(ctrl, body, hold_guard, offset, slot, n_slots,
                         height_bias=height_bias,edge_pack=edge_pack)
    report["actual"] = actual
    if actual["passed"]:
        return None
    if not actual["released"]:
        return actual["result"] or "held"
    # It is already released: let the shared home predicate report a partial.
    return None
