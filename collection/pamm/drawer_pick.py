"""Select top drawers for scene generation and collection."""
import re

Z_TOP_MIN = 0.60


def _z(fx):
    try:
        import numpy as np
        return float(np.asarray(getattr(fx, "pos", [0.0, 0.0, 0.0]), float)[2])
    except Exception:
        return float("-inf")


def top_drawers(fixtures, z_min=Z_TOP_MIN):
    """Return reachable top drawers sorted by fixture name."""
    out = [(nm, fx) for nm, fx in fixtures.items()
           if type(fx).__name__ == "Drawer" and _z(fx) >= float(z_min)]
    return sorted(out, key=lambda x: x[0])


def interior_size(fixture):
    """Measure the drawer interior from the reset region."""
    import numpy as np
    regions = fixture.get_reset_regions()
    sizes = [np.asarray(region['size'], float) for region in regions.values()]
    sizes = [size for size in sizes if size.shape == (2,) and np.isfinite(size).all()
             and np.all(size > 0)]
    if not sizes:
        raise ValueError('Missing positive drawer interior dimensions')
    return max(sizes, key=lambda size: (float(np.prod(size)), float(size[0])))


def front_clearance(fixture, fixtures):
    """Static base clearance in front of the fully open drawer.

    This is a construction-time eligibility check, not physical admission.
    The selected drawer's real robot stand is checked again after model reset.
    """
    import numpy as np
    angle = float(fixture.rot)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    width, depth = np.asarray(fixture.size, float)[:2]
    center = np.asarray(fixture.pos, float)[:2]
    obstacles = []
    for other in fixtures.values():
        if other is fixture:
            continue
        try:
            points = np.asarray(other.get_ext_sites(all_points=True, relative=False), float)
        except (AttributeError, ValueError):
            continue
        if points[:, 2].max() <= .08 or points[:, 2].min() >= .45:
            continue
        obstacles.append((points[:, :2].min(0), points[:, :2].max(0)))
    for side in (0., -.25*width, .25*width):
        point = center + rotation @ [side, -1.4*depth-.40]
        if all(np.linalg.norm(point-np.clip(point, lo, hi)) >= .36 for lo, hi in obstacles):
            return True
    return False


def select_top_drawer(fixtures, eligible=None, excluded=()):
    """Largest eligible interior area, then width, then stable fixture name."""
    import numpy as np
    eligible = eligible or (lambda fx: front_clearance(fx, fixtures))
    rows, ranked = [], []
    for name, fixture in top_drawers(fixtures):
        row = dict(name=name, height=_z(fixture), operable=False)
        try:
            size = interior_size(fixture)
            row.update(interior_size=size.tolist(), area=float(np.prod(size)), width=float(size[0]))
            row['operable'] = name not in excluded and bool(eligible(fixture))
            if row['operable']:
                ranked.append((-row['area'], -row['width'], name, fixture))
            else:
                row['reason'] = ('physical_stand_unavailable' if name in excluded else
                                 'front_clearance_unavailable')
        except (AttributeError, TypeError, ValueError, KeyError) as exc:
            row['reason'] = 'invalid_interior: '+str(exc)
        rows.append(row)
    ranked.sort(key=lambda item: item[:3])
    selected = ranked[0][3] if ranked else None
    report = dict(policy='interior_area_width_name/1',
                  selected=ranked[0][2] if ranked else None, candidates=rows,
                  ranked=[item[2] for item in ranked], physical_stand_verified=False)
    return selected, report


def stack_of(name):
    """抽屉名 → 所属 stack 前缀(去掉末尾的层号) —— 别名实例挑「异 stack」时用。"""
    return re.sub(r"_\d+$", "", name or "")
