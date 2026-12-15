"""Transactional stage feasibility check using the collection controller itself."""
import numpy as np
from .sim_state import preview_motion
from .counter_placement import place_on_counter, navigate_to_counter, bind_released_pick_stand


def stage_targets(ctrl, specs, preference, name, mates, positions, homes, surface_at,
                  history=None, min_move=None, limit=3, gap=None, *,
                  bounds_by_name=None, sampler=None, diagnostics=None, mate_margin=None):
    """Use the spawn geometry rules on mate surfaces before expensive previews.

    Navigation remains physical and is verified later. Candidate scores are
    predictions; no histories or simulator state are advanced here.
    """
    from .scene_placement import LayoutSampler, clear_pick_lane
    from .placement_geometry import object_bounds
    from .stage_semantics import component_gain
    min_move = 0.35 if min_move is None else min_move
    gap = 0.04 if gap is None else gap
    from .preference_components import DELTA
    mate_margin = 0.05 if mate_margin is None else mate_margin
    together = DELTA
    env = ctrl.env
    from .support_relations import prediction_context
    support = prediction_context(env, surface_at)
    sampler = sampler if sampler is not None else LayoutSampler(env, ctrl, list(specs.values()))
    bounds_by_name = bounds_by_name or {}
    def footprint(other):
        return bounds_by_name[other] if other in bounds_by_name else object_bounds(env, other)
    occupied = [footprint(other) for other in env.objects if other != name
                and positions.get(other, ctrl.obj_pos(other + '_main'))[2] >= .5]
    original = np.asarray(positions[name])
    bottom, _ = ctrl._obj_z_abs(name + '_main')
    rows, visited = [], set()
    for mate in mates:
        surface = surface_at(positions[mate][:2])
        if surface is None or surface in visited:
            continue
        visited.add(surface)
        fixture = env.fixtures[surface]
        height = float(np.asarray(fixture.get_ext_sites(all_points=True,relative=False))[:,2].max())
        nearby = [dict(position=positions[peer], bounds=footprint(peer),
                       max_distance=together)
                  for peer in mates if surface_at(positions[peer][:2]) == surface]
        counts = dict(surface=surface, geometry_candidates=0, short_move=0, no_lane=0,
                      no_gain=0, positive_gain=0, candidate_limit=False,
                      proposal_short_move=0, proposal_no_gain=0)
        if diagnostics is not None:
            diagnostics.append(counts)
        gains = {}
        def useful_position(target):
            if np.linalg.norm(target[:2]-original[:2]) < min_move:
                counts['proposal_short_move'] += 1
                return False
            gain = component_gain(specs,preference,positions,name,target,homes,history, **support)
            gains[tuple(target)] = gain
            if gain <= 1e-9:
                counts['proposal_no_gain'] += 1
                return False
            return True
        for index, (xy, bounds, stands, _) in enumerate(sampler.proposals(name, occupied,
                fixture=fixture, anchor=positions[mate], gap=gap, nearby=nearby,
                position_valid=useful_position)):
            if index >= 32:
                counts['candidate_limit'] = True
                break
            counts['geometry_candidates'] += 1
            target = np.r_[xy, height+original[2]-bottom]
            travel = float(np.linalg.norm(target[:2]-original[:2]))
            if travel < min_move:
                counts['short_move'] += 1
                continue
            stand = next((s for s in stands if clear_pick_lane(xy,s,bounds,occupied)), None)
            if stand is None:
                counts['no_lane'] += 1
                continue
            gain = gains.get(tuple(target))
            if gain is None:
                gain = component_gain(specs,preference,positions,name,target,homes,history, **support)
            if gain > 1e-9:
                counts['positive_gain'] += 1
                mate_distance = min(float(np.linalg.norm(target-np.asarray(positions[peer], float))) for peer in mates)
                rows.append(dict(target=target,stand=stand,gain=gain,travel=travel,source_surface=surface,
                                 mate_distance=mate_distance,
                                 inside_margin=mate_distance <= together - mate_margin))
            else:
                counts['no_gain'] += 1
        counts['geometry_rejections'] = dict(sampler.diagnostics.get(name, {}).get('rejections', {}))
    # Same predicted gain: a target safely inside the cluster distance first.
    rows.sort(key=lambda row: (-round(row['gain'],12),not row['inside_margin'],row['travel'],tuple(row['target'])))
    selected = []
    for row in rows:
        if all(np.linalg.norm(row['target'][:2]-other['target'][:2]) >= .12 for other in selected):
            selected.append(row)
        if len(selected) >= limit:
            break
    while len(selected) < limit:
        remaining = [(min(np.linalg.norm(row['target'][:2]-other['target'][:2])
                          for other in selected), index, row) for index,row in enumerate(rows)]
        remaining = [entry for entry in remaining if entry[0] > 1e-6]
        if not remaining:
            break
        selected.append(max(remaining,key=lambda entry:(entry[0],-entry[1]))[2])
    return selected


def verify_stage(ctrl, body, target, stand, source_fixture, surface_at, home_position,
                 home_fixture=None, *, diagnostics=None):
    """Reject before recorded pickup if release/re-pick/home routing fails.

    This physical feasibility preview is separate from G's read-only cost
    evaluation. preview_motion restores clocks, RNGs, goals and attachments.
    """
    with preview_motion(ctrl):
        from .carry_clearance import CarryClearanceError
        from .furniture_guard import FurnitureDisturbance
        try:
            return _verify_stage_motion(ctrl, body, target, stand, source_fixture,
                                        surface_at, home_position, home_fixture)
        except CarryClearanceError as exc:
            import json
            print('[stage-clearance-rejected] '+json.dumps(dict(
                body=body, reason=str(exc),
                clearance=getattr(ctrl, 'last_carry_clearance', None))), flush=True)
            return False, 'carry_clearance_' + str(exc)
        except FurnitureDisturbance:
            return False, 'non_task_furniture_disturbance'
        finally:
            # Copy evidence before the restoring transaction discards it.
            if diagnostics is not None:
                from copy import deepcopy
                diagnostics.update(deepcopy(dict(
                    pick=getattr(ctrl, 'last_pick_result', None),
                    release=getattr(ctrl, 'last_release', None),
                    preparation=getattr(ctrl, 'last_navigation_preparation', None),
                    destination=getattr(ctrl, 'last_stage_destination', None),
                    peer_rejection=getattr(ctrl, 'last_stage_peer_rejection', None),
                    navigation=getattr(ctrl, 'last_navigation_rejections', None),
                    home_destination=getattr(ctrl, 'last_destination_plan', None),
                    furniture=getattr(ctrl, '_furniture_watch', {}).get('latch'))))


def _verify_stage_motion(ctrl, body, target, stand, source_fixture, surface_at,
                         home_position, home_fixture):
    env = ctrl.env
    # Called only inside verify_stage's restoring transaction.
    if not ctrl.pick(body, src_fixture=source_fixture)[0]:
        return False, "source_pick_failed"
    if np.linalg.norm(ctrl.obj_pos("mobilebase0_base")[:2] - target[:2]) > .60:
        if not navigate_to_counter(ctrl,target,stand)[0]:
            return False, "carry_route_failed"
    result = place_on_counter(ctrl, body, target, surface_at)
    if isinstance(result, str) or not getattr(ctrl, "last_release", {}).get("released"):
        return False, "release_failed"
    landed = ctrl.obj_pos(body).copy()
    surface = surface_at(landed[:2])
    if surface is None:
        return False, "unsupported_landing"
    # Keep the landing clear of the next pickup and exit path.
    from .navigation_cost import merge_recorded_held_pose
    from .collision_nav import TranslationPlanner
    from .admitted_pose import valid_entry
    for peer, entry in getattr(ctrl, 'spawn_stands', {}).items():
        if peer == body or not entry.get('held_pick_qpos') or not entry.get('held_exit_qpos'):
            continue
        if not valid_entry(ctrl, peer, entry):
            continue
        pick_pose = merge_recorded_held_pose(ctrl, peer, entry['held_pick_qpos'])
        exit_pose = merge_recorded_held_pose(ctrl, peer, entry['held_exit_qpos'])
        goal = TranslationPlanner(ctrl, stand, qpos_override=exit_pose, held_body=peer).base
        planner = TranslationPlanner(ctrl, goal, qpos_override=pick_pose, held_body=peer)
        if planner.plan() is None:
            ctrl.last_stage_peer_rejection = dict(body=peer,
                collision=getattr(planner, 'last_collision', None))
            return False, 'blocks_peer_pick_exit'
    # Recorded execution registers the actual release stand before its next
    # request. Preview must test that same source, not search from stale data.
    bind_released_pick_stand(ctrl, body)
    # Live execution prepares the empty arm between requests before route
    # selection. Include that exact checked handoff in stage feasibility.
    from .navigation_prepare import reset_for_navigation
    if not reset_for_navigation(ctrl):
        return False, "repick_preparation_failed"
    if not ctrl.pick(body, src_fixture=env.fixtures[surface])[0]:
        return False, "repick_failed"
    ctrl.retreat_from_fixture()
    from .navigation_cost import choose_destination_stand
    home_stand = choose_destination_stand(ctrl,home_position,home_fixture)
    if home_stand is None:
        return False, "subsequent_home_stand_unavailable"
    if not ctrl.nav_to_xy(home_stand, grip=1., facing=np.asarray(home_position)[:2])[0]:
        return False, "subsequent_home_route_failed"
    return True, "released_repicked_home_route_verified"
