"""Compute the operator side-camera pose."""
from copy import deepcopy
import math
import numpy as np


def validate_view(update, current, objects):
    if not isinstance(update, dict) or set(update) - {'enabled', 'side', 'zoom', 'frozen', 'target'}:
        raise ValueError('Invalid auxiliary view settings')
    value = {**current, **update}
    if type(value['enabled']) is not bool or type(value['frozen']) is not bool:
        raise ValueError('View flags must be boolean')
    if value['side'] not in ('left', 'right') or value['target'] not in objects | {None}:
        raise ValueError('Unknown side or object')
    zoom = value['zoom']
    if isinstance(zoom, bool) or not isinstance(zoom, (float, int)) or not math.isfinite(zoom) or not .5 <= zoom <= 2:
        raise ValueError('View zoom must be between 0.5 and 2')
    return value


class SideCamera:
    def __init__(self):
        self.key = None
        self.pose = None
        self.last_step = -1

    def resolve(self, context, settings, *, branch=None, step=0):
        if not settings.get('enabled', True):
            return None
        target = settings.get('target') or context.get('target')
        key = (branch, context.get('phase'), target, settings.get('side', 'left'))
        rewound = step < self.last_step or (self.key is not None and branch != self.key[0])
        self.last_step = step
        if rewound:
            self.pose = None
        if self.pose is None or not settings.get('frozen', False):
            gripper = np.asarray(context['gripper'], float)
            points = [gripper]
            obj = context.get('objects', {}).get(target)
            # Distant navigation keeps the arm readable. During interaction the
            # support plane and object bottom are part of the same composition.
            if obj and np.linalg.norm(np.asarray(obj['pos']) - gripper) < 1.5:
                points.append(np.asarray(obj['pos'], float))
                if obj.get('support_z') is not None:
                    points.append(np.array([*obj['pos'][:2], obj['support_z']]))
            points = np.asarray(points)
            center = (points.min(axis=0) + points.max(axis=0)) / 2
            distance = max(.65, float(np.linalg.norm(points.max(axis=0)-points.min(axis=0))) * 1.8 + .45)
            if self.pose is None or key != self.key:
                azimuth = math.degrees(context.get('yaw', 0.)) + (90 if settings.get('side', 'left') == 'left' else -90)
            else:
                azimuth = self.pose['azimuth']
            self.pose = dict(lookat=center.tolist(), distance=distance, azimuth=azimuth, elevation=-22.)
            self.key = key
        result = deepcopy(self.pose)
        result['distance'] /= settings.get('zoom', 1.)
        return result
