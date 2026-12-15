"""One live, tri-state home predicate for control, HUD and annotation."""
from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class HomeStatus:
    state: str
    reason: str
    detail: dict = field(default_factory=dict)

    def __bool__(self):
        return self.state == "true"


def supports_object(contact, object_geom_ids):
    """MuJoCo normal points geom1 to geom2; support pushes the object upward."""
    first, second = contact.geom1 in object_geom_ids, contact.geom2 in object_geom_ids
    if first == second:
        return False
    return float(contact.frame[2]) * (1 if second else -1) > .5


def resting_on_objects(contacts, object_geom_ids, geom_name, objects, own):
    """Task objects this object rests on (they push it upward)."""
    found = set()
    for c in contacts:
        other = c.geom2 if c.geom1 in object_geom_ids else c.geom1 if c.geom2 in object_geom_ids else None
        if other is None or not supports_object(c, object_geom_ids):
            continue
        owner = (geom_name(other) or "").split("_")[0]
        if owner in objects and owner != own:
            found.add(owner)
    return found


def classify_home(inside, supported, released, linear_speed, angular_speed):
    if inside is False:
        return HomeStatus("false", "outside_support_region")
    if released is False:
        return HomeStatus("false", "held")
    if inside is None or released is None or supported is None:
        return HomeStatus("uncertain", "missing_evidence")
    if not supported:
        return HomeStatus("uncertain", "no_support_contact")
    if not np.isfinite([linear_speed, angular_speed]).all():
        return HomeStatus("uncertain", "missing_velocity")
    if linear_speed > .03 or angular_speed > .3:
        return HomeStatus("uncertain", "not_settled")
    return HomeStatus("true", "released_supported_settled")


def evaluate_home(env, name, fixture=None, home=None, ctrl=None):
    from .geometry_query import cached_query
    return cached_query(env, ('home', name, id(fixture), home, id(ctrl or getattr(env, '_mm_controller', None))),
                        lambda: _evaluate_home(env, name, fixture, home, ctrl))


def _region(env, name, container, calculate):
    """Pure containment geometry; reused on the interactive fast path while the
    object, the tray and every articulated fixture joint are unmoved (0.1 mm)."""
    if not getattr(getattr(env, '_mm_controller', None), '_guard_per_control_step', False) and \
            not getattr(env, '_mm_region_cache_enabled', False):
        return calculate()
    import numpy as np
    from .interactive_fastpath import pose_signature, region_cached
    from .furniture_guard import joint_geometry
    joints, _ = joint_geometry(env)
    # Only the container's own joints (e.g. its drawer slide) move the region.
    addresses = [spec['address'] for spec in joints.values() if spec['name'].startswith(container + '_')]
    signature = (pose_signature(env, name + '_main'),
                 pose_signature(env, 'c_tray_main') if container == 'c_tray' else None,
                 tuple(np.round(np.asarray(env.sim.data.qpos)[addresses], 4)) if addresses else ())
    if container == 'c_tray':
        # tray_status also tests neighbouring footprints and tray contact;
        # neither is determined solely by this object's and the tray's pose.
        from .geometry_query import object_contacts
        neighbours = tuple((other, pose_signature(env, other + '_main'))
                           for other in sorted(env.objects) if other not in (name, container))
        contacts = tuple((int(c.geom1), int(c.geom2)) for c in object_contacts(env, name + '_'))
        signature += (neighbours, contacts)
    return region_cached(env, (name, container), signature, calculate)


def _evaluate_home(env, name, fixture=None, home=None, ctrl=None, _supporting=frozenset()):
    from .motion_primitives import _obj_in_container_geometry
    name = name.removesuffix("_main")
    if name in _supporting:
        return HomeStatus('uncertain', 'support_cycle')
    ctrl = ctrl or getattr(env, "_mm_controller", None)
    try:
        m, d = env.sim.model, env.sim.data
        if home == "tray" or (fixture is None and "c_tray" in env.objects):
            from .tray_geometry import tray_status
            inside_region, geometry = _region(env, name, "c_tray",
                lambda: tray_status(env, name, "c_tray"))
            prefix = "c_tray_"
        else:
            inside_region = _region(env, name, fixture.name,
                lambda: _obj_in_container_geometry(env, name, fixture))
            geometry = {}
            prefix = fixture.name + "_"
        from .geometry_query import named_geometries, object_contacts
        obj_gids = named_geometries(env, name + '_')
        support, fingers, penetrations = False, 0, []
        for c in object_contacts(env, name + '_'):
            other = c.geom2 if c.geom1 in obj_gids else c.geom1 if c.geom2 in obj_gids else None
            if other is None:
                continue
            gn = m.geom_id2name(other) or ""
            if gn.startswith("gripper0_"):
                fingers += 1
            if gn.startswith(prefix) and supports_object(c, obj_gids):
                support = True
            if c.dist < -.005:
                penetrations.append(float(c.dist))
        body = m.body_name2id(name + "_main")
        joint = int(m.body_jntadr[body])
        if joint < 0:
            raise ValueError("Object lacks a free joint")
        adr = int(m.jnt_dofadr[joint])
        linear = float(np.linalg.norm(d.qvel[adr:adr+3]))
        angular = float(np.linalg.norm(d.qvel[adr+3:adr+6]))
        held = ctrl is not None and getattr(ctrl, "_sticky_body", None) == name + "_main"
        released = False if held else True if not fingers else None
        if not held and fingers and ctrl is not None:
            evidence = getattr(ctrl, "last_release", {})
            if evidence.get("body") == name + "_main" and evidence.get("released") is True:
                released = True
        direct_support = support
        resting_on = []
        if (not support and fixture is not None and home != 'tray'
                and classify_home(inside_region, True, released, linear, angular)):
            for other in sorted(resting_on_objects(object_contacts(env, name + '_'), obj_gids, m.geom_id2name,
                                                   getattr(env, "objects", {}), name)):
                if _evaluate_home(env, other, fixture, home, ctrl, _supporting | {name}):
                    resting_on.append(other)
            support = bool(resting_on)
        result = classify_home(inside_region, support, released, linear, angular)
        return HomeStatus(result.state, result.reason, dict(geometry=geometry,
            support_contact=support, direct_support_contact=direct_support, gripper_contacts=fingers, linear_speed=linear,
            angular_speed=angular, penetrations=penetrations, resting_on=resting_on))
    except (KeyError, ValueError, AttributeError, IndexError) as exc:
        return HomeStatus("uncertain", "geometry_unavailable", {"error": str(exc)})
