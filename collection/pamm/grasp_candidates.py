"""Rank top-down parallel-jaw grasps using a height field built from the object's collision
geometry. The open fingers must clear the material and the pads must reach it on closure.
Candidates are scored relative to the centre of mass.
"""
from __future__ import annotations

from itertools import product
import math

import numpy as np

OPENING = .078        # m between the open pads (Panda 80 mm, less a margin)
FINGER = .014         # m finger thickness outside the opening
PAD_WIDTH = .018      # m pad extent across the closing direction
PAD_HALF = .012       # m: the pads touch within this height of the grip site
HAND = (.10, .035)    # m half extents of the hand body along / across the closing direction
FINGER_DEPTH = .045   # m the pads can reach below the material under the hand (assist.FINGER_DEPTH)
RES = .004            # m height-field resolution


def _parts(env, name):
    """Hull half-spaces (normals, offsets) and bounds of every colliding geom of ``name``."""
    from scipy.spatial import ConvexHull
    from .geometry_query import named_geometries
    from .scene_placement import geom_bounds
    m, d = env.sim.model, env.sim.data
    parts = []
    for gid in sorted(named_geometries(env, name + '_')):
        if not (m.geom_contype[gid] or m.geom_conaffinity[gid]):
            continue
        rotation = np.asarray(d.geom_xmat[gid]).reshape(3, 3)
        position = np.asarray(d.geom_xpos[gid])
        kind = int(m.geom_type[gid])
        if kind == 7:
            mesh = int(m.geom_dataid[gid])
            start, count = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
            points = np.asarray(m.mesh_vert[start:start + count]) @ rotation.T + position
        elif kind == 6:
            points = np.array(list(product((-1., 1.), repeat=3))) * m.geom_size[gid] @ rotation.T + position
        else:                                           # primitives other than boxes: their bounding box
            low, high = geom_bounds(m, d, gid)
            points = np.array(list(product(*zip(low, high))))
        try:
            hull = ConvexHull(points)
        except Exception:
            continue
        parts.append((hull.equations[:, :3], hull.equations[:, 3], points.min(0), points.max(0)))
    if not parts:
        raise ValueError('No collision geometry for ' + name)
    return parts


class HeightField:
    """Per-part vertical material intervals on a regular xy grid."""

    def __init__(self, parts, margin):
        low = np.min([p[2][:2] for p in parts], axis=0) - margin
        high = np.max([p[3][:2] for p in parts], axis=0) + margin
        self.origin = low
        self.shape = tuple(int(math.ceil(v)) + 1 for v in (high - low) / RES)
        xs = low[0] + RES * np.arange(self.shape[0])
        ys = low[1] + RES * np.arange(self.shape[1])
        gx, gy = np.meshgrid(xs, ys, indexing='ij')
        flat = np.stack([gx.ravel(), gy.ravel()])
        los, his = [], []
        for normals, offsets, _, _ in parts:
            linear = normals[:, :2] @ flat + offsets[:, None]          # (planes, cells)
            nz = normals[:, 2][:, None]
            with np.errstate(divide='ignore', invalid='ignore'):
                bound = -linear / nz
            up, down = nz[:, 0] > 1e-9, nz[:, 0] < -1e-9
            flat_rows = ~(up | down)
            hi = bound[up].min(axis=0) if up.any() else np.full(flat.shape[1], np.inf)
            lo = bound[down].max(axis=0) if down.any() else np.full(flat.shape[1], -np.inf)
            inside = (lo <= hi) & ((linear[flat_rows] <= 1e-9).all(axis=0) if flat_rows.any() else True)
            los.append(np.where(inside, lo, np.inf).reshape(self.shape))
            his.append(np.where(inside, hi, -np.inf).reshape(self.shape))
        self.lo, self.hi = np.stack(los), np.stack(his)                # (parts, nx, ny)
        self.top = self.hi.max(axis=0)

    def index(self, xy):
        ij = np.rint((np.asarray(xy, float) - self.origin) / RES).astype(int)
        ok = (ij[..., 0] >= 0) & (ij[..., 0] < self.shape[0]) & (ij[..., 1] >= 0) & (ij[..., 1] < self.shape[1])
        return np.clip(ij[..., 0], 0, self.shape[0] - 1), np.clip(ij[..., 1], 0, self.shape[1] - 1), ok

    def top_at(self, xy):
        i, j, ok = self.index(xy)
        return np.where(ok, self.top[i, j], -np.inf)

    def occupied(self, xy, z1, z2):
        """Material anywhere in [z1, z2] at the given xy points (z1, z2 broadcast to the points)."""
        i, j, ok = self.index(xy)
        lo, hi = self.lo[:, i, j], self.hi[:, i, j]
        return ok & ((lo <= z2) & (hi >= z1)).any(axis=0)


def grasp_candidates(env, name, support_z=None, limit=6, step=.008, angles=12):
    """Ranked top-down grasps of ``name``: dicts with xy, angle (closing direction), height (grip site), top
    (material under the hand), width (gripped section), offset (gripped section to the centre of mass), score."""
    parts = _parts(env, name)
    field = HeightField(parts, margin=OPENING / 2 + FINGER + HAND[0])
    model, data = env.sim.model, env.sim.data
    com = np.asarray(data.xipos[model.body_name2id(name + '_main')], float)[:2]
    bottom = float(min(p[2][2] for p in parts))
    floor = (support_z if support_z is not None else bottom) + .012
    lowest = (support_z if support_z is not None else bottom)
    occupied_cells = field.top > lowest + .008
    if not occupied_cells.any():
        return []
    ii, jj = np.nonzero(occupied_cells)
    cells = field.origin + RES * np.stack([ii, jj], axis=1)
    lo, hi = cells.min(0), cells.max(0)
    centres = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, step), np.arange(lo[1], hi[1] + 1e-9, step),
                                   indexing='ij'), axis=-1).reshape(-1, 2)
    centres = centres[field.top_at(centres) > lowest + .008]
    rows = []
    s_in = np.arange(-OPENING / 2, OPENING / 2 + 1e-9, RES / 2)
    s_land = np.concatenate([np.arange(-OPENING / 2 - FINGER, -OPENING / 2 + 1e-9, RES / 2),
                             np.arange(OPENING / 2, OPENING / 2 + FINGER + 1e-9, RES / 2)])
    t_pad = np.array([-PAD_WIDTH / 2, 0., PAD_WIDTH / 2])
    hand_s = np.arange(-HAND[0], HAND[0] + 1e-9, RES * 2)
    hand_t = np.arange(-HAND[1], HAND[1] + 1e-9, RES * 2)
    for k in range(angles):
        theta = math.pi * k / angles
        u = np.array([math.cos(theta), math.sin(theta)])
        v = np.array([-u[1], u[0]])
        # Highest material under the hand body (and fingers) for every centre.
        offsets = (hand_s[:, None, None] * u + hand_t[None, :, None] * v).reshape(-1, 2)
        under = field.top_at(centres[:, None, :] + offsets[None, :, :]).max(axis=1)
        height = np.maximum.reduce([lowest + .5 * (under - lowest), under - FINGER_DEPTH, np.full_like(under, floor)])
        z1, z2 = height - PAD_HALF, height + PAD_HALF
        # Open fingers land outside the material.
        land = (s_land[:, None, None] * u + t_pad[None, :, None] * v).reshape(-1, 2)
        landing = field.occupied(centres[:, None, :] + land[None, :, :], z1[:, None], np.inf).any(axis=1)
        # Material met by the closing pads (along the closing line, any pad row).
        pad = (s_in[:, None, None] * u + t_pad[None, :, None] * v)                     # (s, t, 2)
        points = centres[:, None, None, :] + pad[None]
        hit = field.occupied(points.reshape(len(centres), -1, 2), z1[:, None], z2[:, None])
        hit = hit.reshape(len(centres), len(s_in), len(t_pad)).any(axis=2)
        anyhit = hit.any(axis=1)
        first = np.where(anyhit, hit.argmax(axis=1), 0)
        last = np.where(anyhit, len(s_in) - 1 - hit[:, ::-1].argmax(axis=1), 0)
        s_l, s_r = s_in[first], s_in[last]
        width = s_r - s_l
        ok = anyhit & ~landing & (width >= .006)
        for c in np.nonzero(ok)[0]:
            middle = centres[c] + u * (s_l[c] + s_r[c]) / 2
            offset = float(np.linalg.norm(middle - com))
            score = -offset - .5 * abs(float(s_l[c] + s_r[c]) / 2) - .3 * max(0., float(width[c]) - .05)
            rows.append(dict(xy=centres[c].tolist(), angle=theta, height=float(height[c]), top=float(under[c]),
                             width=float(width[c]), offset=offset, score=score))
    rows.sort(key=lambda r: -r['score'])
    chosen = []
    for row in rows:
        if all(np.linalg.norm(np.subtract(row['xy'], other['xy'])) > .015 or
               abs(math.remainder(row['angle'] - other['angle'], math.pi)) > .35 for other in chosen):
            chosen.append(row)
        if len(chosen) >= limit:
            break
    return chosen
