"""Live collision geometry for placing objects on shallow rectangular trays.

The selected tray remains a normal free body. A home requires contact, a fully
contained footprint and a supported height, not proximity to the tray centre.
"""
from itertools import product
import numpy as np

from pamm.geometry_query import named_geometries, cached_query


def collision_points(env, name):
    return cached_query(env, ('collision_points', name.removesuffix('_main')),
                        lambda: _collision_points(env, name))


def _collision_points(env, name):
    """World collision vertices, preserving box orientation before projection."""
    from pamm.scene_placement import geom_bounds
    name = name.removesuffix("_main")
    m, d = env.sim.model, env.sim.data
    points = []
    for gid in sorted(named_geometries(env, name + '_')):
        if not (m.geom_contype[gid] or m.geom_conaffinity[gid]):
            continue
        if int(m.geom_type[gid]) == 7:
            mid = int(m.geom_dataid[gid])
            adr, count = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            rotation = np.asarray(d.geom_xmat[gid]).reshape(3, 3)
            points.append(np.asarray(m.mesh_vert[adr:adr + count]) @ rotation.T + d.geom_xpos[gid])
        elif int(m.geom_type[gid]) == 6:
            rotation = np.asarray(d.geom_xmat[gid]).reshape(3, 3)
            vertices = np.array(list(product((-1., 1.), repeat=3))) * m.geom_size[gid]
            points.append(vertices @ rotation.T + d.geom_xpos[gid])
        else:
            bounds = geom_bounds(m, d, gid)
            points.append(np.array(list(product(*zip(bounds[0], bounds[1])))))
    if not points:
        raise ValueError(f"No collision geometry for {name}")
    return np.concatenate(points)


def tray_frame(env, name="c_tray"):
    bid = env.obj_body_id[name]
    origin = np.asarray(env.sim.data.body_xpos[bid], float)
    rotation = np.asarray(env.sim.data.body_xmat[bid], float).reshape(3, 3)
    points = (collision_points(env, name) - origin) @ rotation
    bounds = np.array([points.min(0), points.max(0)])
    # Reserve the rim and a small placement error margin on every edge.
    interior = bounds[:, :2] + np.array([[.018, .018], [-.018, -.018]])
    tilt = float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1., 1.))))
    return origin, rotation, bounds, interior, tilt


def outline(points):
    """Convex outline of projected points (x, y). Too few or collinear points
    keep their bounding rectangle."""
    from scipy.spatial import ConvexHull, QhullError
    points = np.asarray(points, float)[:, :2]
    try:
        return points[ConvexHull(points).vertices]
    except (QhullError, ValueError):
        lo, hi = points.min(0), points.max(0)
        return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])


def outline_gap(a, b):
    """Gap between two convex outlines along their best separating axis
    (separating axis theorem): > 0 apart by at least that much, < 0 overlapping
    by that depth. Unlike bounding rectangles, a long object lying diagonally
    does not claim the empty corners of its rectangle."""
    gaps = []
    for shape in (a, b):
        edges = np.roll(shape, -1, axis=0) - shape
        normals = np.column_stack([-edges[:, 1], edges[:, 0]])
        lengths = np.linalg.norm(normals, axis=1)
        keep = lengths > 1e-12
        normals = normals[keep] / lengths[keep, None]
        pa, pb = a @ normals.T, b @ normals.T
        gaps.extend(np.maximum(pa.min(0) - pb.max(0), pb.min(0) - pa.max(0)).tolist())
    return float(max(gaps))


# Settled neighbours may touch (soft contacts, convex outlines of concave
# meshes); an object resting on another overlaps it by far more.
SETTLED_OVERLAP = .01


def contained(footprint, interior, tolerance=0.0):
    footprint, interior = np.asarray(footprint), np.asarray(interior)
    return bool(np.all(footprint[0] >= interior[0] - tolerance)
                and np.all(footprint[1] <= interior[1] + tolerance))


def support_height(env, footprint, tray_name="c_tray", frame=None, outline=None):
    """Sample the footprint, including edges, against the actual tray floor.

    The rectangular envelope alone includes empty corners of round trays and
    handles. A two-centimetre lattice also rejects interior gaps at that scale.
    """
    import mujoco
    origin, rotation, bounds, _, _ = frame or tray_frame(env, tray_name)
    m, d = env.sim.model, env.sim.data
    native_m, native_d = m._model, d._data
    gids = [g for g in sorted(named_geometries(env, tray_name+'_'))
            if m.geom_contype[g] or m.geom_conaffinity[g]]
    start_z = float(bounds[1, 2] + .02)
    direction = np.ascontiguousarray(-rotation[:, 2])

    def height(xy):
        point = np.ascontiguousarray(origin + rotation @ np.r_[xy, start_z])
        distances = []
        for gid in gids:
            if int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                distance = mujoco.mj_rayMesh(native_m, native_d, gid, point, direction)
            else:
                distance = mujoco.mju_rayGeom(d.geom_xpos[gid], d.geom_xmat[gid],
                    m.geom_size[gid], point, direction, int(m.geom_type[gid]))
            if distance >= 0:
                distances.append(distance)
        return start_z-min(distances) if distances else None

    centre_height = height(bounds[:, :2].mean(0))
    if centre_height is None:
        return None
    lo, hi = np.asarray(footprint)
    grids = [np.linspace(lo[i], hi[i], max(2, int(np.ceil((hi[i]-lo[i])/.02))+1)) for i in range(2)]
    samples = np.array(list(product(*grids)))
    if outline is not None:
        from scipy.spatial import ConvexHull, QhullError
        outline = np.asarray(outline)
        try:
            hull = ConvexHull(outline)
        except QhullError:
            return None
        vertices = outline[hull.vertices]
        inside = np.all(samples @ hull.equations[:, :2].T + hull.equations[:, 2] <= 1e-9, axis=1)
        edges = [np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b-a)/.02))+1))
                 for a, b in zip(vertices, np.roll(vertices, -1, axis=0))]
        samples = np.concatenate([samples[inside], *edges])
    highest = centre_height
    for point in samples:
        value = height(point)
        if value is None or abs(value-centre_height) > .006:
            return None
        highest = max(highest, value)
    return float(highest)


def floor_supported(env, footprint, tray_name="c_tray", frame=None, outline=None):
    return support_height(env, footprint, tray_name, frame, outline) is not None


def tray_status(env, obj_name, tray_name="c_tray", before_release=False):
    origin, rotation, bounds, interior, tilt = tray_frame(env, tray_name)
    points = (collision_points(env, obj_name) - origin) @ rotation
    footprint = np.array([points[:, :2].min(0), points[:, :2].max(0)])
    bottom = float(points[:, 2].min())
    contact = bool(env.check_contact(env.objects[obj_name.removesuffix("_main")], env.objects[tray_name]))
    envelope_inside = contained(footprint, interior)
    supported_floor = envelope_inside and floor_supported(
        env, footprint, tray_name, (origin, rotation, bounds, interior, tilt), outline=points[:, :2])
    fits = envelope_inside and supported_floor
    # During release the bottom may be just above the rim. Once settled it must
    # be supported within the tray height and touching the actual tray.
    height_ok = bounds[0, 2] - .005 <= bottom <= bounds[1, 2] + (.065 if before_release else .012)
    clear = True
    overlap_diagnostics = []
    polygon = outline(points)
    for other in env.objects:
        if other in (obj_name.removesuffix("_main"), tray_name):
            continue
        q = (collision_points(env, other) - origin) @ rotation
        if q[:, 2].max() < bounds[0, 2] or q[:, 2].min() > bounds[1, 2] + .3:
            continue
        gap = outline_gap(polygon, outline(q))
        if gap < (.012 if before_release else -SETTLED_OVERLAP):
            clear = False
            overlap_diagnostics.append(dict(other=other,projected_separating_gap=gap,
                actual_contact=bool(env.check_contact(env.objects[obj_name.removesuffix('_main')],env.objects[other]))))
    ok = fits and height_ok and tilt <= 8.0 and clear and (before_release or contact)
    return bool(ok), dict(footprint_inside=fits, contact=contact, bottom=bottom,
                          tray_top=float(bounds[1, 2]), height_ok=bool(height_ok),
                          tilt_deg=tilt, clear=clear, envelope_inside=envelope_inside,
                          floor_supported=supported_floor, footprint=footprint.tolist(),
                          overlap_diagnostics=overlap_diagnostics,
                          interior=interior.tolist())


def supported_positions(env, body, relative, preferred, tray_name="c_tray", frame=None, diagnostics=None,
                        reserved=()):
    """Candidate object origins for one projected outline and live occupants."""
    origin, rotation, bounds, interior, tilt = frame or tray_frame(env, tray_name)
    relative, preferred = np.asarray(relative), np.asarray(preferred)
    footprint = np.array([relative.min(0), relative.max(0)])
    low, high = interior[0]-footprint[0], interior[1]-footprint[1]
    if tilt > 8. or np.any(low > high):
        return
    # Occupants are kept as outlines (a reserved box is a 2x2 [low, high]).
    shapes = [outline(np.asarray(box)) for box in reserved]
    occupied = [np.array([s.min(0), s.max(0)]) for s in shapes]
    details = diagnostics if diagnostics is not None else {}
    details["occupied"] = []
    for other in env.objects:
        if other in (body.removesuffix("_main"), tray_name):
            continue
        q = (collision_points(env, other)-origin) @ rotation
        if q[:, 2].max() >= bounds[0, 2] and q[:, 2].min() <= bounds[1, 2]+.3:
            shapes.append(outline(q))
            occupied.append(np.array([q[:, :2].min(0), q[:, :2].max(0)]))
            details["occupied"].append(dict(name=other, bounds=occupied[-1].tolist()))
    moving = outline(relative)
    candidates = [np.clip(preferred, low, high)]
    gap = .025
    axes = []
    for i in range(2):
        values = list(np.linspace(low[i],high[i],max(2,int(np.ceil((high[i]-low[i])/.02))+1)))
        values.append(float(np.clip(preferred[i],low[i],high[i])))
        # A narrow legal gap may lie between uniform samples. Include the
        # contact-free boundaries induced by every occupant, with a micron
        # numerical inset; this does not reduce the required separation.
        for other in occupied:
            values.extend([other[1,i]+gap-footprint[0,i]+1e-6,
                           other[0,i]-gap-footprint[1,i]-1e-6])
        axes.append(sorted({float(v) for v in values if low[i]<=v<=high[i]}))
    candidates += [np.array(p) for p in product(*axes)]
    for point in sorted(candidates, key=lambda p: np.linalg.norm(p-preferred)):
        if not all(outline_gap(moving+point, other) >= gap for other in shapes):
            continue
        if floor_supported(env, footprint+point, tray_name,
                           (origin, rotation, bounds, interior, tilt), outline=relative+point):
            yield point


def group_capacity(env, names, tray_name='c_tray', max_nodes=2000):
    """Check tray capacity using object footprints and current occupants."""
    frame = tray_frame(env, tray_name)
    origin, rotation, _, interior, _ = frame
    items = []
    for name in names:
        points = (collision_points(env, name)-origin) @ rotation
        relative = points[:, :2]-points[:, :2].mean(0)
        bounds = np.array([relative.min(0), relative.max(0)])
        items.append((name, relative, bounds))
    items.sort(key=lambda row: (-float(np.prod(row[2][1]-row[2][0])), row[0]))
    nodes, selected = [0], {}

    def search(index, reserved):
        if index == len(items):
            return True
        name, relative, bounds = items[index]
        preferred = interior[0]-bounds[0]+.012
        for point in supported_positions(env, name, relative, preferred, tray_name, frame,
                                         reserved=reserved):
            nodes[0] += 1
            if nodes[0] > max_nodes:
                return False
            selected[name] = point.tolist()
            if search(index+1, reserved+[outline(relative)+point]):
                return True
        selected.pop(name, None)
        return False

    fits = search(0, [])
    return fits, dict(available=fits, pending=list(names), nodes=nodes[0], budget=max_nodes,
        footprint_basis='current_collision_pose', assignment=selected if fits else None,
        reason='available' if fits else 'no_joint_supported_packing')


def settled_placement_offset(env, body, tray_name="c_tray", release_outline=None):
    """Find a translation supported both before release and after settling.

    A correction which only fits the final bottle can move the held bottle
    outside a round rim. Both outlines must share the same translation.
    Physical preview remains necessary because settling may change with contact.
    """
    frame = tray_frame(env, tray_name)
    local = (collision_points(env, body)-frame[0]) @ frame[1]
    centre = (local[:, :2].min(0)+local[:, :2].max(0))/2
    outline = local[:, :2]
    if release_outline is not None:
        outline = np.concatenate([outline,np.asarray(release_outline)])
    point = next(supported_positions(env, body, outline-centre, centre,
                                    tray_name, frame), None)
    return None if point is None else point-centre


def place_target(env, ctrl, body, tray_name="c_tray", slot=0, n_slots=1, diagnostics=None, edge_pack=False):
    """EEF target preserving the current object-to-gripper offset."""
    origin, rotation, bounds, interior, tilt = tray_frame(env, tray_name)
    details = diagnostics if diagnostics is not None else {}
    details.update(tilt_deg=tilt, interior=interior.tolist(), reason=None)
    if tilt > 8.0:
        details["reason"] = "tray_tilt"
        return None
    obj_origin = ctrl.obj_pos(body)
    local = (collision_points(env, body) - origin) @ rotation
    current = (obj_origin - origin) @ rotation
    relative = local[:, :2] - current[:2]
    footprint = np.array([relative.min(0), relative.max(0)])
    low, high = interior[0] - footprint[0], interior[1] - footprint[1]
    details.update(footprint=footprint.tolist(), object_span=(footprint[1]-footprint[0]).tolist(),
                   available_span=(interior[1]-interior[0]).tolist())
    if np.any(low > high):
        details["reason"] = "footprint_too_large"
        return None
    preferred = (low + high) / 2
    base_local = (ctrl.obj_pos("mobilebase0_base") - origin) @ rotation
    # A tray centre can be beyond the arm even when its near edge is reachable.
    # Fill from the accessible edge; footprint and separation guards still apply.
    if np.linalg.norm(base_local[:2] - preferred) > .60:
        inset = np.minimum(.012, (high-low)/4)
        preferred = np.clip(base_local[:2], low+inset, high-inset)
    elif n_slots > 1:
        axis = int(np.argmax(high - low))
        if edge_pack:
            # Preserve one contiguous free region for the next object. This is
            # only a preference: actual floor and live occupancy remain guards.
            preferred[axis] = low[axis] + min(.012,(high[axis]-low[axis])/4)
        else:
            preferred[axis] = low[axis] + (slot + .5) / max(n_slots, 1) * (high[axis] - low[axis])
    for point in supported_positions(env, body, relative, preferred, tray_name,
                                     (origin, rotation, bounds, interior, tilt), details):
        # Clear the highest part of the rim, preserving the live object pose.
        delta_local = np.r_[point - current[:2], bounds[1, 2] + .008 - local[:, 2].min()]
        desired_eef = ctrl.eef() + rotation @ delta_local
        # ArmController.place commands target_z + .01 on its first attempt.
        desired_eef[2] -= .01
        details.update(reason="available", selected_local=point.tolist())
        return desired_eef
    details["reason"] = "no_supported_clear_footprint"
    return None
