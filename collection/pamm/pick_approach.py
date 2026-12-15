"""Execute the selected stand with the same facing rule as route prediction."""
import numpy as np
from .admitted_pose import signature, valid_entry

PICK_ABORT_DISTANCE = .68
PICK_STAND_DISTANCE = PICK_ABORT_DISTANCE - .03


def usable_grasp_stand(position, stand):
    return bool(np.linalg.norm(np.asarray(position)[:2]-np.asarray(stand)[:2])
                <= PICK_STAND_DISTANCE + 1e-9)


def geometric_grasp_stands(sampler, position):
    return [s for s in sampler.stands(np.asarray(position)[:2])
            if usable_grasp_stand(position, s)][:4]


def approach(ctrl, body, _prepare_retry=False):
    from .navigation_cost import approach_options
    from .scene_placement import LayoutSampler
    selected = getattr(ctrl, '_planned_pick_route', None)
    cached = getattr(ctrl, 'spawn_stands', {}).get(body)
    source = 'live_search'
    if selected and selected.get('body') == body and valid_entry(ctrl, body, selected):
        stands = [selected['grasp_stand']]
        source = 'selected_request'
    elif valid_entry(ctrl, body, cached):
        stands = [cached['stand']]
        source = 'admitted_pose'
    else:
        sampler = LayoutSampler(ctrl.env, ctrl, list(getattr(ctrl, '_semantic_specs', {}).values()))
        stands = geometric_grasp_stands(sampler, ctrl.obj_pos(body))
    facing = ctrl.obj_pos(body)[:2].copy()
    if stands and all(not usable_grasp_stand(facing, s) for s in stands):
        ctrl.last_pick_result.update(reason='pick_stand_out_of_reach', source=source,
            phase='pregrasp', grasp_attempted=False,
            rejections=[dict(stage='grasp_stand_distance', stand=np.asarray(s).tolist(),
                object=facing.tolist(), distance=float(np.linalg.norm(np.asarray(s)-facing)),
                maximum=PICK_STAND_DISTANCE) for s in stands])
        return False
    failures = []
    for stand in stands:
        if not usable_grasp_stand(facing, stand):
            failures.append(dict(stage='grasp_stand_distance', stand=np.asarray(stand).tolist(),
                object=facing.tolist(), distance=float(np.linalg.norm(np.asarray(stand)-facing)),
                maximum=PICK_STAND_DISTANCE))
            continue
        _, path = approach_options(ctrl, np.asarray(stand), facing, failures=failures)
        if path is None:
            continue
        ctrl.last_pick_result.update(stand=np.asarray(stand).tolist(), facing=facing.tolist(),
                                    source=source, rejections=failures)
        reached, _ = ctrl.nav_to_xy(np.asarray(stand), grip=-1., facing=facing)
        if not reached:
            ctrl.last_pick_result.update(reason='pick_navigation_failed',
                navigation=getattr(ctrl, 'last_navigation_rejections', []))
        else:
            ctrl.last_pick_result.update(phase='approach', reason='pick_approach_incomplete',
                                         navigation_succeeded=True)
        return reached
    ctrl.last_pick_result.update(reason='pick_route_unavailable' if len(stands) else 'pick_stand_unavailable',
                                source=source, rejections=failures)
    if stands and not _prepare_retry:
        from .navigation_prepare import reset_for_navigation
        if reset_for_navigation(ctrl):
            ctrl.last_pick_result['before_preparation_rejections'] = failures
            return approach(ctrl, body, _prepare_retry=True)
        ctrl.last_pick_result.update(reason='pick_preparation_unavailable',
            preparation=getattr(ctrl, 'last_navigation_preparation', None))
    return False


def selected_route(ctrl, body, route):
    return dict(route, body=body, pose_signature=signature(ctrl, body))
