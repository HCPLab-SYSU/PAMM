"""Conservative horizontal footprint checks for temporary placement."""
import numpy as np
from itertools import product

TRAY_HEADROOM = .65


def fixture_bounds(fixture):
    """World AABB, including structural fixtures without exterior region sites."""
    try:
        points = np.asarray(fixture.get_ext_sites(all_points=True, relative=False), float)
    except (AttributeError, ValueError):
        size, position = np.asarray(fixture.size, float), np.asarray(fixture.pos, float)
        if size.shape != (3,) or position.shape != (3,) or not np.isfinite(np.r_[size, position]).all():
            raise ValueError(f"Fixture bounds unavailable: {fixture.name}")
        if np.any(size < 0):
            raise ValueError(f"Negative fixture size: {fixture.name}")
        angle = float(fixture.rot)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        points = np.asarray(list(product((-1, 1), repeat=3))) * size / 2
        points = points @ rotation.T + position
    return np.array([points.min(0), points.max(0)])


def separated(a, b, gap=0.04):
    """Two axis-aligned footprints have a separating axis with the requested gap.

    A Euclidean centre distance compared with max half-width is insufficient:
    diagonally offset squares can satisfy that distance and still overlap.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.any(a[1] + gap <= b[0]) or np.any(b[1] + gap <= a[0]))


def corners(bounds):
    lo, hi = np.asarray(bounds, float)
    return np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]]])


def overhead_clear(surface_bounds, obstacle_bounds, footprint_size=.50, headroom=TRAY_HEADROOM):
    """Conservative envelope above a centred tray, before object sampling."""
    surface = np.asarray(surface_bounds, float)
    if np.any(surface[1, :2]-surface[0, :2] < footprint_size):
        return False
    centre = surface[:, :2].mean(0)
    footprint = np.array([centre-footprint_size/2, centre+footprint_size/2])
    top = surface[1, 2]
    for bounds in obstacle_bounds:
        bounds = np.asarray(bounds, float)
        if bounds[1, 2] <= top+.03 or bounds[0, 2] >= top+headroom:
            continue
        if not separated(footprint, bounds[:, :2], gap=0):
            return False
    return True


def tray_sampling_regions(fixture, regions, obstacle_bounds, size=.50, headroom=TRAY_HEADROOM):
    """Search actual top regions; return reset regions consumed by RoboCasa."""
    c, s = np.cos(fixture.rot), np.sin(fixture.rot)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    result = []
    for name, region in sorted(regions.items()):
        available = np.asarray(region["size"], float)[:2] - size - .04
        if np.any(available < 0):
            continue
        offset = np.asarray(region["offset"], float)
        grids = [np.linspace(-v/2, v/2, max(1, int(np.ceil(v/.10))+1)) for v in available]
        points = sorted(product(*grids), key=lambda xy: (xy[1], abs(xy[0]), xy[0]))
        for xy in points:
            centre = offset + np.r_[xy, 0]
            local = np.array([[x, y, 0] for x, y in product((-size/2, size/2), repeat=2)])
            world = (local + centre) @ rotation.T + fixture.pos
            box = np.array([world.min(0), world.max(0)])
            # Box already covers the full rotated sampling square.
            top = box[1, 2]
            if any(b[1, 2] > top+.03 and b[0, 2] < top+headroom and
                   not separated(box[:, :2], b[:, :2], gap=0) for b in obstacle_bounds):
                continue
            result.append(dict(size=(size+.04, size+.04), offset=centre.tolist(),
                               source_region=name))
    return result


def supported(bounds, counter_at):
    """Require the full box on one counter, avoiding gaps between surfaces."""
    surface = counter_at(np.mean(bounds, axis=0))
    return surface is not None and all(counter_at(p) == surface for p in corners(bounds))


def counter_placement_clear(env, body, xy, counter_at, gap=0.04):
    """Check a candidate (or actual release point) including all other objects."""
    name = body.removesuffix("_main")
    position = np.array(env.sim.data.body_xpos[env.obj_body_id[name]], float)
    bounds = object_bounds(env, body) + (np.asarray(xy)[:2] - position[:2])
    if not supported(bounds, counter_at):
        return False
    for other in env.objects:
        if other == name:
            continue
        other_pos = env.sim.data.body_xpos[env.obj_body_id[other]]
        if other_pos[2] >= 0.5 and not separated(bounds, object_bounds(env, other), gap):
            return False
    return True


def object_bounds(env, body):
    import robosuite.utils.transform_utils as T
    name = body[:-5] if body.endswith("_main") else body
    obj = env.objects[name]
    bid = env.obj_body_id[obj.name]
    pos = np.array(env.sim.data.body_xpos[bid], float)
    quat = T.convert_quat(np.array(env.sim.data.body_xquat[bid], float), to="xyzw")
    pts = np.asarray(obj.get_bbox_points(trans=pos, rot=quat), float)[:, :2]
    return np.array([pts.min(axis=0), pts.max(axis=0)])
