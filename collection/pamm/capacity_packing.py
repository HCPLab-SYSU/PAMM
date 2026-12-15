"""Bounded rectangle packing with wall and inter-object clearance."""
from itertools import product
import numpy as np
from .placement_geometry import separated


def pack_rectangles(items, occupied=(), gap=.025, max_nodes=6000):
    """Search within the node budget, placing larger collision footprints first. Return the
    selected centres or None, plus search statistics.
    """
    ordered = sorted(items, key=lambda item: (-float(np.prod(item['half'])), item['name']))
    nodes = [0]
    selected = {}

    def search(index, boxes):
        if index == len(ordered):
            return True
        item = ordered[index]
        low, high, half = (np.asarray(item[key], float) for key in ('low', 'high', 'half'))
        if np.any(high < low) or not np.isfinite(np.r_[low, high, half]).all():
            return False
        preferred = np.clip(item.get('preferred', (low+high)/2), low, high)
        axes = []
        for axis in range(2):
            values = list(np.linspace(low[axis], high[axis], max(2, int((high[axis]-low[axis])/.02)+1)))
            values.append(float(preferred[axis]))
            for box in boxes:
                values.extend([box[1, axis]+gap+half[axis]+1e-6,
                               box[0, axis]-gap-half[axis]-1e-6])
            axes.append(sorted({float(v) for v in values if low[axis] <= v <= high[axis]}))
        candidates = sorted(product(*axes), key=lambda p: float(np.linalg.norm(np.asarray(p)-preferred)))
        for point in candidates:
            nodes[0] += 1
            if nodes[0] > max_nodes:
                return False
            point = np.asarray(point)
            box = np.array([point-half, point+half])
            if all(separated(box, other, gap) for other in boxes):
                selected[item['name']] = point
                if search(index+1, boxes+[box]):
                    return True
        selected.pop(item['name'], None)
        return False

    success = search(0, [np.asarray(box) for box in occupied])
    return (selected if success else None), dict(nodes=nodes[0], budget=max_nodes,
        reason='available' if success else 'search_budget' if nodes[0] > max_nodes else 'no_joint_packing')
