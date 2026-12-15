"""Physical base travel per object and operation at control boundaries."""
import numpy as np

SCHEMA = 'mm-object-travel/2'


class ObjectTravel:
    def __init__(self, ctrl, names, position_reader=None):
        self.ctrl, self.names = ctrl, list(names)
        if position_reader is None:
            from .kinematic_position import BodyPosition
            reader = BodyPosition(ctrl.env.sim.model._model)
            self.position = lambda: reader(ctrl.env.sim.data._data)
        else:
            self.position = position_reader
        self.owner, self.kind, self.previous = None, 'startup', None
        self.items, self.total, self.overhead = {}, 0., 0.
        self.pending, self.frames = None, 0

    def operation(self, kind, obj):
        self.kind = kind
        if obj in self.names:
            self.owner = self.previous = obj
        elif kind == 'navigation_prepare':
            self.owner = self.previous
        else:
            self.owner = None

    def before(self):
        owner = self.owner
        if owner is not None and owner not in self.items:
            self.items[owner] = dict(actual_length=0., frames=0, phases={})
        self.pending = (owner, self.kind, self.position())

    def after(self):
        if self.pending is None:
            raise RuntimeError('Formal travel step has no input boundary')
        owner, kind, before = self.pending
        after = self.position()
        distance = float(np.linalg.norm(after-before))
        self.total += distance
        if owner is None:
            self.overhead += distance
        else:
            item = self.items[owner]
            item['actual_length'] += distance
            item['frames'] += 1
            item['phases'][kind] = item['phases'].get(kind, 0.) + distance
        self.frames += 1
        self.pending = None
        return dict(schema=SCHEMA, owner=owner, operation=kind, distance=distance,
                    before=before.tolist(), after=after.tolist())

    def summary(self, homes):
        items = {}
        for name in self.names:
            item = self.items.get(name, dict(actual_length=0., frames=0, phases={}))
            items[name] = dict(item, home=homes.get(name))
        return dict(schema=SCHEMA, coordinate_source='world_xy_at_control_boundary',
                    items=items, total_length=self.total,
                    startup_or_unassigned_length=self.overhead, frames=self.frames)
