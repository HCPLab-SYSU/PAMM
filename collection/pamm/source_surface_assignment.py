"""Assign each source group to one surface while keeping destinations fixed."""
from __future__ import annotations

from itertools import product
import numpy as np
from .placement_geometry import separated, corners

GAP = .12
SUPPORT_MARGIN = .015
OBSTACLE_GAP = .08
MAX_MAPPING_NODES = 64
MAX_PACKING_NODES = 1024


def _rotation(fixture):
    c, s = np.cos(fixture.rot), np.sin(fixture.rot)
    return np.array([[c, -s], [s, c]])


def _world_box(fixture, centre, half):
    local = np.asarray(list(product((-half, half), repeat=2))) + centre[:2]
    world = local @ _rotation(fixture).T + np.asarray(fixture.pos)[:2]
    return np.array([world.min(0), world.max(0)])


def supported_envelope(fixture, box):
    """Apply the same exterior support used by the post-reset geometry check.

    Some fixture reset regions extend beyond the physical counter exterior.
    Their region dimensions alone are insufficient to prove support.
    """
    p0, px, py, *_ = np.asarray(fixture.get_ext_sites(relative=False), float)
    for endpoint in (px, py):
        axis = endpoint[:2] - p0[:2]
        length = float(np.linalg.norm(axis))
        if length <= 0:
            return False
        distances = (corners(box) - p0[:2]) @ (axis / length)
        if np.any(distances < SUPPORT_MARGIN - 1e-9) or np.any(distances > length - SUPPORT_MARGIN + 1e-9):
            return False
    return True


def pack_surface(fixture, regions, items, obstacles=(), occupied=(), max_nodes=MAX_PACKING_NODES):
    """Pack yaw-independent envelopes into real top reset regions.

    A diagonal square encloses every sampled object yaw. The sampler may move
    the object's centre inside that envelope but cannot leave it. No rotation,
    height, asset scale, physical gap or downstream safety rule is relaxed.
    """
    ordered = sorted(items, key=lambda x: (-float(np.linalg.norm(x['size'][:2])), x['name']))
    nodes, selected, diagnostic = 0, {}, {}
    # Bound candidate evaluation even on a large dining table.
    region_items = sorted(regions.items())

    def candidates(item):
        diagonal = float(np.linalg.norm(item['size'][:2]))
        # Model origins need not coincide with bbox centres. An explicit
        # radius from local bbox corners also encloses off-centre assets.
        half = float(item.get('horizontal_radius', diagonal / 2)) + .001
        count = dict(regions=0, too_small=0, unsupported=0, obstacle=0, candidates=0,
                     object_size=np.asarray(item['size']).tolist(), envelope_width=2*half,
                     region_sizes={})
        result = []
        for region_name, region in region_items:
            size = np.asarray(region['size'], float)[:2]
            offset = np.asarray(region['offset'], float)
            if offset.size != 3 or not np.isfinite(np.r_[size, offset]).all():
                raise ValueError(f'Invalid support region on {fixture.name}: {region_name}')
            count['regions'] += 1
            count['region_sizes'][region_name] = size.tolist()
            available = size / 2 - half - SUPPORT_MARGIN
            if np.any(available < 0):
                count['too_small'] += 1
                continue
            # Edge-first order makes the bootstrap favour front access. The
            # actual oriented robot stands are checked after the model exists.
            axes = [np.linspace(-a, a, min(15, max(2, int(np.ceil(2*a/.10))+1))) for a in available]
            for xy in sorted(product(*axes), key=lambda p: (p[1], abs(p[0]), p[0])):
                centre = offset + np.r_[xy, 0]
                box = _world_box(fixture, centre, half)
                if not supported_envelope(fixture, box):
                    count['unsupported'] += 1
                    continue
                support_z = float(np.asarray(fixture.pos)[2] + centre[2])
                relevant = [b for b in obstacles if b[1, 2] > support_z + .018
                            and b[0, 2] < support_z + float(item['size'][2]) + .12]
                if any(not separated(box, b[:, :2], OBSTACLE_GAP) for b in relevant):
                    count['obstacle'] += 1
                    continue
                count['candidates'] += 1
                result.append(dict(centre=centre.tolist(), box=box, width=2*half,
                                   source_region=region_name))
        diagnostic[item['name']] = count
        return result

    options = {item['name']: candidates(item) for item in ordered}

    def search(index, boxes):
        nonlocal nodes
        if index == len(ordered):
            return True
        name = ordered[index]['name']
        for option in options[name]:
            nodes += 1
            if nodes > max_nodes:
                return False
            if not all(separated(option['box'], b, GAP) for b in boxes):
                continue
            selected[name] = option
            if search(index + 1, boxes + [option['box']]):
                return True
        selected.pop(name, None)
        return False

    ok = search(0, [np.asarray(b, float) for b in occupied])
    evidence = dict(reason='available' if ok else 'packing_budget' if nodes > max_nodes
                    else 'no_bootstrap_packing_found', nodes=nodes, budget=max_nodes,
                    objects=diagnostic)
    return (dict(selected) if ok else None), evidence


def forbidden_sources(specs, home_surfaces, zone_names=()):
    """Exclude destination surfaces from source placement."""
    forbidden = set()
    for spec in specs:
        forbidden.update(home_surfaces.get(spec.get('home'), ()))
        if zone_names and 'home_zone' in spec:
            forbidden.add(zone_names[int(spec['home_zone']) % len(zone_names)])
    return forbidden


def assign_sources(blocks, surfaces, can_pack, max_nodes=MAX_MAPPING_NODES):
    """Search injective source-zone assignments, retaining original fixtures first.

    can_pack(surface, block) returns a packing and auditable evidence. Fixed
    home bindings are provided as each block's forbidden set and are immutable.
    Results are deterministic; no untracked or preference-dependent RNG is used.
    """
    options, reports, cache = {}, [], {}
    for block in sorted(blocks, key=lambda b: b['zone']):
        candidates = sorted(surfaces, key=lambda s: (
            s['name'] != block['original'], -float(s['area']), s['name']))
        accepted = []
        for surface in candidates:
            if surface['name'] in block['forbidden']:
                reports.append(dict(zone=block['zone'], fixture=surface['name'], reason='own_home_surface'))
                continue
            key = (block['zone'], surface['name'])
            packing, detail = can_pack(surface, block)
            cache[key] = packing
            reports.append(dict(zone=block['zone'], fixture=surface['name'], **detail))
            if packing is not None:
                accepted.append(surface['name'])
        options[block['zone']] = accepted
    ordered = sorted(blocks, key=lambda b: b['zone'])
    selected, nodes = {}, 0

    def search(index, used):
        nonlocal nodes
        if index == len(ordered):
            return True
        zone = ordered[index]['zone']
        for name in options[zone]:
            nodes += 1
            if nodes > max_nodes:
                return False
            if name in used:
                continue
            selected[zone] = dict(fixture=name, packing=cache[(zone, name)])
            if search(index + 1, used | {name}):
                return True
        selected.pop(zone, None)
        return False

    ok = search(0, set())
    report = dict(policy='source_zone_supported_packing/1', ok=ok,
                  reason='available' if ok else 'mapping_budget' if nodes > max_nodes
                  else 'no_source_assignment_found', mapping_nodes=nodes,
                  mapping_budget=max_nodes, candidates=reports,
                  margins=dict(object_gap=GAP, support=SUPPORT_MARGIN, obstacle_gap=OBSTACLE_GAP))
    return (dict(selected) if ok else None), report
