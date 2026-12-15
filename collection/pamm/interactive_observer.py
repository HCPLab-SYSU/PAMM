"""Physical manipulation events and travel attribution."""
from copy import deepcopy
import numpy as np


class PhysicalEvents:
    """Contact/lift/release state machine; input snapshots are independently testable."""
    def __init__(self, initial):
        self.origin = {n: np.asarray(s['pos'], float).copy() for n, s in initial.items()}
        self.anchor = deepcopy(self.origin)
        self.contact_frames = {n: 0 for n in initial}
        self.held = None
        self.last_held = None
        self.takes = 0
        self.staged = set()
        self.frame = 0
        self.events = []
        self.released = set()
        self.lost = set()

    def observe(self, states, closing):
        emitted = []
        self.frame += 1
        for n, state in states.items():
            if (n != self.held and
                    state.get('stable') is True and state.get('released') is True and
                    (n not in self.lost or n in self.released)):
                self.anchor[n]=np.asarray(state['pos'],float).copy()
            bilateral = state.get('bilateral_contact') is True
            self.contact_frames[n] = self.contact_frames[n]+1 if bilateral and closing else 0
            lifted = float(state['pos'][2])-float(self.anchor[n][2]) >= .015
            if (self.held is None and self.contact_frames[n] >= 2 and
                    lifted and not state.get('supported', False)):
                self.held = self.last_held = n
                self.released.discard(n)
                self.lost.discard(n)
                self.takes += 1
                emitted.append(dict(kind='take', obj=n, step=self.frame, take_index=self.takes))
        if self.held is not None:
            n = self.held
            state = states[n]
            if state.get('contacts', 0) == 0:
                self.held = None
                event = 'drop' if closing and not state.get('stable', False) else 'release'
                self.lost.add(n)
                emitted.append(dict(kind=event, obj=n, step=self.frame))
        # Include falling and sliding until the next stable placement.
        for n in sorted(self.lost):
            state = states[n]
            if (state.get('stable') is True and state.get('released') is True and
                    n not in self.released):
                moved = float(np.linalg.norm(np.asarray(state['pos'])-self.anchor[n]))
                home = state.get('home') is True
                kind = 'home' if home else 'stage' if moved > .02 and state.get('support') else 'putdown'
                emitted.append(dict(kind=kind, obj=n, step=self.frame,
                    released=True, stable_support=True, home=home, position=list(state['pos']),
                    support=state.get('support'), moved_m=moved))
                if kind == 'stage':
                    self.staged.add(n)
                self.anchor[n] = np.asarray(state['pos'], float).copy()
                self.released.add(n)
                if not hasattr(self, 'placed_home'):
                    self.placed_home = {}
                self.placed_home[n] = home
        # A placement first judged at the first stable frame can settle into its
        # home a few frames later (tray rims, sink basins). Report that once.
        placed = getattr(self, 'placed_home', {})
        for n, was_home in list(placed.items()):
            state = states[n]
            if (not was_home and n in self.released and n != self.held and state.get('home') is True and
                    state.get('stable') is True and state.get('released') is True):
                emitted.append(dict(kind='home', obj=n, step=self.frame, released=True, stable_support=True,
                    home=True, position=list(state['pos']), support=state.get('support'), moved_m=0.,
                    late_settle=True))
                self.staged.discard(n)
                placed[n] = True
            elif was_home and state.get('home') is False and n != self.held:
                # Require a sustained exit before reporting another return.
                lost = getattr(self, '_home_lost', {})
                lost[n] = lost.get(n, 0) + 1
                self._home_lost = lost
                if lost[n] >= 20:
                    placed[n] = False
                    lost[n] = 0
            elif was_home and state.get('home') is True:
                getattr(self, '_home_lost', {}).pop(n, None)
        self.events.extend(emitted)
        return emitted


def finger_geometries(env):
    """Resolve opposing fingers from robot metadata."""
    result={}
    for index,robot in enumerate(env.robots):
        for arm,gripper in robot.gripper.items():
            important=gripper.important_geoms
            for side in ('left','right'):
                names=set(important.get(side+'_finger',[]))|set(important.get(side+'_fingerpad',[]))
                for name in names:
                    gid=env.sim.model.geom_name2id(name)
                    result[int(gid)]=(index,arm,side)
    return result


FLUSH_SUPPORT_TOL = 0.012     # m: fixture tops this close in height carry an object together


def _convex_hull(points):
    """Counter-clockwise hull of 2-D points (monotone chain)."""
    pts = sorted(set((float(x), float(y)) for x, y in points))
    if len(pts) < 3:
        return pts

    def half(seq):
        out = []
        for q in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (q[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(q)
        return out
    lower, upper = half(pts), half(reversed(pts))
    return lower[:-1] + upper[:-1]


def _fixture_footprint(env, name):
    """Counter-clockwise outline (xy) of a fixture's box, or None."""
    fixture = getattr(env, 'fixtures', {}).get(name)
    if fixture is None:
        return None
    try:
        points = np.asarray(fixture.get_ext_sites(all_points=True, relative=False), float)[:, :2]
    except Exception:
        return None
    hull = _convex_hull(points)
    return hull if len(hull) >= 3 else None


def _inside(poly, xy):
    x, y = float(xy[0]), float(xy[1])
    return all((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) >= -1e-9
               for a, b in zip(poly, poly[1:] + poly[:1]))


def _area(poly):
    return 0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1])))


def resolve_support(env, owners, heights, xy):
    """Resolve the object's support. For coplanar fixtures sharing a seam, prefer the smallest
    footprint under the object's centre.
    """
    if len(owners) == 1:
        return next(iter(owners))
    if len(owners) < 2 or not all(str(o).startswith('fixture:') for o in owners):
        return None
    tops = [float(np.mean(heights.get(o) or [np.nan])) for o in owners]
    if not np.all(np.isfinite(tops)) or max(tops) - min(tops) > FLUSH_SUPPORT_TOL:
        return None
    under = []
    for owner in owners:
        poly = _fixture_footprint(env, owner[len('fixture:'):])
        if poly is not None and _inside(poly, xy):
            under.append((_area(poly), owner))
    return min(under)[1] if under else None


def physical_states(ctrl, specs, fixtures):
    """Use actual opposing fingers, upward support contacts and shared home tests."""
    from .home_status import evaluate_home, supports_object
    from .support_relations import support_owner
    m, d, env = ctrl.env.sim.model, ctrl.env.sim.data, ctrl.env
    result = {}
    finger_ids=finger_geometries(env)
    for name, spec in specs.items():
        body = m.body_name2id(name+'_main')
        joint = int(m.body_jntadr[body])
        adr = int(m.jnt_dofadr[joint])
        from .geometry_query import named_geometries, object_contacts
        gids = named_geometries(env, name+'_')
        fingers, support, owners, support_heights = set(), False, set(), []
        owner_heights = {}
        contacts = 0
        for c in object_contacts(env, name+'_'):
            other = c.geom2 if c.geom1 in gids else c.geom1 if c.geom2 in gids else None
            if other is None:
                continue
            geometry = m.geom_id2name(other) or ''
            if geometry.startswith('gripper0_'):
                contacts += 1
                if int(other) in finger_ids:
                    fingers.add(finger_ids[int(other)])
            elif not geometry.startswith(('robot0_', 'mobilebase0_')) and supports_object(c, gids):
                support = True
                owner = support_owner(env, geometry)
                if owner:
                    owners.add(owner)
                    support_heights.append(float(c.pos[2]))
                    owner_heights.setdefault(owner, []).append(float(c.pos[2]))
        stable = support and np.linalg.norm(d.qvel[adr:adr+3]) <= .03 and np.linalg.norm(d.qvel[adr+3:adr+6]) <= .3
        home = evaluate_home(env, name, fixtures.get(spec['home']), spec['home'], ctrl)
        bilateral=any((index,arm,'left') in fingers and (index,arm,'right') in fingers
            for index,arm,_ in fingers)
        result[name] = dict(pos=ctrl.obj_pos(name+'_main').tolist(), contacts=contacts,
            bilateral_contact=bilateral, finger_contacts=[list(v) for v in sorted(fingers)], supported=bool(support),
            support=(next(iter(owners)) if len(owners) == 1 else None if not owners else
                     resolve_support(env, owners, owner_heights, np.asarray(ctrl.obj_pos(name + '_main'), float)[:2])),
            support_z=float(np.mean(support_heights)) if support_heights else None,
            stable=bool(stable), released=contacts == 0,
            home=True if home.state == 'true' else False if home.state == 'false' else None,
            home_reason=home.reason)
    return result


class ObservedTravel:
    """Assign the approach segment at the next confirmed grasp.

    A segment begins at reset or the last stable released placement. All approach
    distance is buffered and retroactively assigned to the next actual take.
    Carry, staging and subsequent regrasp accumulate on the same object. Pending
    and interrupted segments remain explicitly unassigned.
    """
    def __init__(self, ctrl, names, observer, position_reader=None):
        self.ctrl, self.names, self.observer = ctrl, list(names), observer
        self.position = position_reader or (lambda: np.asarray(ctrl.obj_pos('mobilebase0_base')[:2], float).copy())
        self.items, self.frames, self.total = {}, 0, 0.
        self.owner = None
        self.unassigned = 0.
        self.segment_start = 0
        self.pending = None
        self.last_event_count = 0
        self.last = None
        self.uncertainties = []

    def operation(self, *args):
        pass

    def before(self):
        self.pending = self.position()

    def after(self):
        if self.pending is None:
            raise RuntimeError('Travel has no input boundary')
        after = self.position()
        distance = float(np.linalg.norm(after-self.pending))
        self.total += distance
        emitted = self.observer.events[self.last_event_count:]
        self.last_event_count = len(self.observer.events)
        take = next((e for e in emitted if e['kind']=='take'), None)
        interrupted = bool(take and self.owner is not None and take['obj'] != self.owner)
        if interrupted:
            previous=self.owner
            # A second object was taken before the first obtained stable
            # support. There is no measured release boundary for the approach
            # of B; keep the distance unassigned instead of charging A or
            # inventing a fresh valid reference for B.
            self.items[previous]['attribution_ambiguous']=True
            self.items[previous]['segments'][-1].update(stop=self.frames+1,placement='unsettled_interrupt')
            self.unassigned += distance
            self.owner=take['obj']
            if self.owner not in self.items:
                self.items[self.owner]=dict(actual_length=0.,frames=0,phases={'approach':0.,'carry':0.},segments=[])
            self.items[self.owner]['attribution_ambiguous']=True
            self.items[self.owner]['segments'].append(dict(start=self.frames+1,grasp=self.frames+1,
                attribution='uncertain_before_stable_release',approach_length=None))
            self.uncertainties.append(dict(frame=self.frames+1,previous_owner=previous,next_owner=self.owner,
                reason='new_grasp_before_previous_stable_release',unassigned_distance=distance))
        elif self.owner is None:
            self.unassigned += distance
            if take:
                self.owner = take['obj']
                if self.owner not in self.items:
                    self.items[self.owner] = dict(actual_length=0., frames=0,
                        phases={'approach':0., 'carry':0.}, segments=[])
                item = self.items[self.owner]
                item['actual_length'] += self.unassigned
                item['phases']['approach'] += self.unassigned
                item['segments'].append(dict(start=self.segment_start, grasp=self.frames+1,
                    attribution='physical_bilateral_lift', approach_length=self.unassigned))
                self.unassigned = 0.
        else:
            self.items[self.owner]['actual_length'] += distance
            self.items[self.owner]['phases']['carry'] += distance
        owner = self.owner
        if take and owner is not None and not interrupted and take['obj']==owner:
            segment=self.items[owner]['segments'][-1]
            if segment['grasp']!=self.frames+1:
                segment.setdefault('regrasp_frames',[]).append(self.frames+1)
        if owner is not None:
            self.items[owner]['frames'] += 1
        placed = next((e for e in emitted if e['kind'] in ('home','stage','putdown') and e['obj']==owner), None)
        if placed:
            self.items[owner]['segments'][-1].update(stop=self.frames+1, placement=placed['kind'])
            self.owner = None
            self.segment_start = self.frames+1
        self.frames += 1
        self.last = dict(schema='mm-interactive-object-travel/1', owner=owner,
            operation='carry' if owner else 'unassigned_approach', distance=distance,
            before=self.pending.tolist(), after=after.tolist())
        self.pending = None
        return self.last

    def summary(self, homes):
        items = {}
        for name in self.names:
            item = self.items.get(name, dict(actual_length=0., frames=0, phases={}, segments=[]))
            items[name] = dict(item, home=homes.get(name))
        return dict(schema='mm-interactive-object-travel/1', items=items, total_length=self.total,
                    startup_or_unassigned_length=self.unassigned, uncertainties=deepcopy(self.uncertainties),
                    attribution='actual_next_grasp_from_reset_or_last_stable_release', frames=self.frames)
