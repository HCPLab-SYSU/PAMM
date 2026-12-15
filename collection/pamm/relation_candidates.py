"""Footprint-aware placement candidates for nearby objects."""
import math
import numpy as np


def near_peer(relative, peer_bounds, peer_position, height, max_distance, gap, anchor):
    """Sample up to 21 points along each separating AABB face within the 3-D distance bound. The
    caller checks support, reachability and clearance.
    """
    relative, peer_bounds = np.asarray(relative), np.asarray(peer_bounds)
    peer, anchor = np.asarray(peer_position), np.asarray(anchor)
    radius2 = float(max_distance)**2 - (float(height)-peer[2])**2
    if radius2 <= 0:
        return []
    radius = math.sqrt(radius2)
    points = {}
    for axis in (0, 1):
        tangent = 1-axis
        # Bounds are asymmetric about the object's body reference point.
        faces = ((-1, peer_bounds[0, axis]-gap-relative[1, axis]),
                 (1, peer_bounds[1, axis]+gap-relative[0, axis]))
        for sign, face in faces:
            low = max(0., sign*(face-peer[axis]))
            if low >= radius:
                continue
            for fraction in (.1, .5, .9):
                offset = low + fraction*(radius-low)
                extent = math.sqrt(max(0., radius2-offset*offset))
                tangents = [0., np.clip(anchor[tangent]-peer[tangent], -.9*extent, .9*extent)]
                tangents += [f*extent for f in (-.9, -.5, .5, .9)]
                for delta in tangents:
                    xy = peer[:2].copy()
                    xy[axis] += sign*offset
                    xy[tangent] += delta
                    points.setdefault(tuple(np.round(xy, 10)), xy)
    return sorted(points.values(), key=lambda p: (float(np.linalg.norm(p-anchor[:2])), tuple(p)))
