"""Task-length references for a base centre point on a fixed 2-D obstacle map."""
from itertools import combinations
import math
import numpy as np

RESOLUTION = .08
HEIGHT_BAND = (.08, .35)


def clear_segment(start, end, boxes):
    """Exact segment/AABB intersection in the reference plane."""
    low, high = np.zeros(len(boxes)), np.ones(len(boxes))
    possible = np.ones(len(boxes), dtype=bool)
    for axis, delta in enumerate(np.asarray(end)-start):
        if abs(delta) < 1e-12:
            possible &= (start[axis] >= boxes[:, 0, axis]) & (start[axis] <= boxes[:, 1, axis])
        else:
            a, b = (boxes[:, :, axis]-start[axis]).T / delta
            low = np.maximum(low, np.minimum(a, b))
            high = np.minimum(high, np.maximum(a, b))
    return not np.any(possible & (low <= high))


def planar_distances(points, boxes, resolution=RESOLUTION):
    from .collision_nav import astar
    points = np.asarray(points, float)
    boxes = np.asarray(boxes, float).reshape(-1, 2, 2)
    bounds = np.concatenate((points, boxes.reshape(-1, 2)))
    origin, upper = bounds.min(0)-1., bounds.max(0)+1.
    width, height = np.ceil((upper-origin)/resolution).astype(int)
    occupied = np.zeros((height, width), dtype=bool)
    for box in boxes:
        lo, hi = np.floor((box-origin)/resolution).astype(int)
        occupied[lo[1]:hi[1]+1, lo[0]:hi[0]+1] = True

    def centre(cell):
        return origin+(np.asarray(cell)+.5)*resolution

    def connect(point):
        x, y = np.floor((point-origin)/resolution).astype(int)
        cells = [(a, b) for a in range(x-2, x+3) for b in range(y-2, y+3)
                 if 0 <= a < width and 0 <= b < height and not occupied[b, a]]
        for cell in sorted(cells, key=lambda c: np.linalg.norm(centre(c)-point)):
            if clear_segment(point, centre(cell), boxes):
                return cell
        return None

    cells = [connect(point) for point in points]
    distance = np.full((len(points), len(points)), math.inf)
    np.fill_diagonal(distance, 0.)
    paths = {(i, i): [point.tolist()] for i, point in enumerate(points)}
    for i, j in combinations(range(len(points)), 2):
        start, goal = points[i], points[j]
        if clear_segment(start, goal, boxes):
            path = [start, goal]
        elif cells[i] is not None and cells[j] is not None:
            route = astar(occupied, cells[i], cells[j])
            if route is None:
                continue
            path = [start, *(centre(c) for c in route), goal]
        else:
            continue
        distance[i, j] = distance[j, i] = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        paths[i, j] = [np.asarray(p).tolist() for p in path]
        paths[j, i] = paths[i, j][::-1]
    return distance, paths


def task_graph(points, stations, distance):
    from .evaluation_reference import task_path
    options = {}
    for name, (picks, homes) in stations.items():
        options[name] = [dict(grasp_stand=points[p].tolist(), home_stand=points[h].tolist(),
            pick_node=p, home_node=h, approach_cost=float(distance[0, p]), carry_cost=float(distance[p, h]))
            for p in picks for h in homes if np.isfinite(distance[0, p]) and np.isfinite(distance[p, h])]
    nodes = [(name, i) for name in options for i in range(len(options[name]))]
    initial = {node: options[node[0]][node[1]]['approach_cost'] for node in nodes}
    transfer = {(a, b): distance[options[a[0]][a[1]]['home_node'], options[b[0]][b[1]]['pick_node']]
                for a in nodes for b in nodes if a[0] != b[0]}
    return dict(task_path(options, initial, transfer), candidates=options)


def solve_reference(points, stations, boxes):
    """Use one distance model for the complete task; record the selected model."""
    points = np.asarray(points, float)
    boxes = np.asarray(boxes, float).reshape(-1, 2, 2)
    distance, paths = planar_distances(points, boxes)
    result = task_graph(points, stations, distance)
    kind, fallback = 'planar_point_geodesic', None
    if result['length'] is None:
        fallback = result['reason']
        distance = np.linalg.norm(points[:, None]-points[None, :], axis=2)
        result = task_graph(points, stations, distance)
        paths = {(i, j): [points[i].tolist(), points[j].tolist()]
                 for i in range(len(points)) for j in range(len(points))}
        kind = 'euclidean_candidate_graph'
    legs, previous = [], 0
    for name, index in result['order']:
        option = result['candidates'][name][index]
        for phase, goal in [('approach', option['pick_node']), ('carry', option['home_node'])]:
            legs.append(dict(obj=name, phase=phase, distance=float(distance[previous, goal]),
                             path=paths[previous, goal]))
            previous = goal
    return dict(result, reference_kind=kind, fallback_reason=fallback, legs=legs,
        nodes=points.tolist(), stations={n:dict(pick=p, home=h) for n,(p,h) in stations.items()},
        distance_matrix_m=[[float(v) if math.isfinite(v) else None for v in row] for row in distance],
        obstacle_boxes=boxes.tolist(), resolution_m=RESOLUTION, obstacle_height_band_m=list(HEIGHT_BAND),
        robot_model='base_centre_point')


def complete_task_reference(env, names):
    from .evaluation_reference import stands
    from .scene_placement import geom_bounds
    ctrl, model, data = env.ctrl, env.env.sim.model, env.env.sim.data
    points = [ctrl.obj_pos('mobilebase0_base')[:2].tolist()]

    def node(point):
        point = np.asarray(point, float)[:2].tolist()
        if point not in points:
            points.append(point)
        return points.index(point)

    def ring(centre):
        return [np.asarray(centre)[:2]+.6*np.array([math.cos(a), math.sin(a)])
                for a in np.arange(8)*math.pi/4]

    stations = {}
    for name in names:
        picks, homes, destination, _ = stands(env, name)
        stations[name] = ([node(p) for p in picks or ring(ctrl.obj_pos(name+'_main'))],
                          [node(p) for p in homes or ring(destination)])
    boxes = []
    moving = ('mobilebase0_', 'robot0_', 'gripper0_', *(n+'_' for n in env.specs))
    for gid in range(model.ngeom):
        name = model.geom_id2name(gid) or ''
        if name.startswith(moving) or 'floor' in name or not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
            continue
        bounds = geom_bounds(model, data, gid)
        if bounds[0, 2] < HEIGHT_BAND[1] and bounds[1, 2] > HEIGHT_BAND[0]:
            boxes.append(bounds[:, :2])
    return solve_reference(points, stations, boxes)
