"""Shared placement, grouping and safety scores for one trajectory."""
from itertools import combinations
import math

DELTA = .35
COMPONENT_SCHEMA = 'mm-preference-components/3'


def connected(nodes, edges):
    remaining = set(nodes)
    groups = []
    while remaining:
        found, todo = set(), [min(remaining)]
        while todo:
            node = todo.pop()
            if node in found:
                continue
            found.add(node)
            todo.extend(b if a == node else a for a, b in edges if node in (a, b))
        remaining -= found
        groups.append(found)
    return groups


def homed(state):
    return all(state.get(k) is True for k in ('home', 'stable', 'released'))


def placed(state):
    return state.get('stable') is True and state.get('released') is True and bool(state.get('support'))


def average(values):
    return sum(values) / len(values) if values and all(v is not None for v in values) else None


def close(a, b):
    return placed(a) and placed(b) and math.dist(a['pos'], b['pos']) < DELTA


def safety_home_gains(objects, states, clashes):
    """Predicted change after a stable release in each object's home."""
    model = SafetyScores(objects, clashes)
    baseline = model.safety(states)[0]
    gains = {}
    for name in objects:
        projected = {**states, name: {**states[name], 'home': True, 'stable': True, 'released': True}}
        gains[name] = model.safety(projected)[0] - baseline if baseline is not None else 0.
    return gains


class SafetyScores:
    def __init__(self, objects, clashes):
        self.clashes = clashes
        self.s_groups = [g for g in connected(objects, self.clashes) if len(g) > 1]
        self.risky = [n for n, o in objects.items() if o.get('hazard') or o.get('fragile')]
        self.s_bounds = (-2., 1.) if self.risky and self.s_groups else (-1., 1.) if self.risky else (-1., 0.)

    def active_risks(self, states):
        return [p for p in self.clashes if not homed(states[p[0]]) and not homed(states[p[1]])
                and math.dist(states[p[0]]['pos'], states[p[1]]['pos']) < DELTA]

    def safety(self, states):
        risks = self.active_risks(states)
        individual = []
        for n in self.risky:
            peers = [b if a == n else a for a, b in risks if n in (a, b)]
            d = min((math.dist(states[n]['pos'], states[p]['pos']) for p in peers), default=None)
            individual.append(1. if homed(states[n]) else -math.exp(-d / DELTA)
                              if placed(states[n]) and d is not None else 0.)
        penalty = sum(any(a in group for a, b in risks) for group in self.s_groups) / max(1, len(self.s_groups))
        raw_s = (average(individual) or 0.) - penalty if self.risky or self.s_groups else None
        lo, hi = self.s_bounds
        return (None if raw_s is None else (raw_s-lo)/(hi-lo)), raw_s, average(individual), penalty


class PreferenceScores(SafetyScores):
    def __init__(self, objects, affinity, clash):
        self.objects = objects
        pairs = list(combinations(sorted(objects), 2))
        assets = {n: obj.get('asset', '') for n, obj in objects.items()}
        self.f_pairs = [(a, b) for a, b in pairs if affinity(assets[a], assets[b])]
        self.c_pairs = [p for p in pairs if objects[p[0]]['group'] == objects[p[1]]['group']]
        super().__init__(objects, [(a, b) for a, b in pairs if clash(assets[a], assets[b])])
        self.f_groups = [g for g in connected(objects, self.f_pairs) if len(g) > 1]
        self.c_groups = [g for g in connected(objects, self.c_pairs) if len(g) > 1]
        self.f_peak = [0] * len(self.f_groups)
        self.c_peak = [0.] * len(self.c_groups)
        self.c_current = [0.] * len(self.c_groups)
        self.f_members = [set() for _ in self.f_groups]
        self.grouped = {'F': set(), 'C': set()}

    def update_groups(self, states):
        for key, pairs in [('F', self.f_pairs), ('C', self.c_pairs)]:
            active = [p for p in pairs if close(states[p[0]], states[p[1]])]
            self.grouped[key].update(n for pair in active for n in pair)
            if key == 'F':
                for i, group in enumerate(self.f_groups):
                    clusters = connected(group, [p for p in active if p[0] in group])
                    largest = max(clusters, key=len)
                    if len(largest) > max(1, self.f_peak[i]):
                        self.f_peak[i] = len(largest)
                        self.f_members[i] = largest
        for i, group in enumerate(self.c_groups):
            values = []
            for a, b in combinations(sorted(group), 2):
                sa, sb = states[a], states[b]
                if homed(sa) and homed(sb) and self.objects[a]['home'] == self.objects[b]['home']:
                    value = 1.
                elif not homed(sa) and not homed(sb) and placed(sa) and placed(sb):
                    d = math.dist(sa['pos'], sb['pos'])
                    value = 1. if d < DELTA else math.exp(-d / DELTA)
                else:
                    value = 0.
                values.append(value)
            self.c_current[i] = average(values)
            self.c_peak[i] = max(self.c_peak[i], self.c_current[i])

    def scores(self, safety):
        return dict(F=sum(self.f_peak) / sum(map(len, self.f_groups)) if self.f_groups else None,
                    C=average(self.c_peak), S=safety)

    def observe(self, states):
        self.update_groups(states)
        score, raw, _, _ = self.safety(states)
        return self.scores(score), raw


def pending_components(states):
    return dict(schema=COMPONENT_SCHEMA, status='pending_offline',
        F=None, C=None, S=None, subcomponents=dict(
            home_count=sum(s.get('home') is True for s in states.values()),
            all_stable_home=bool(states) and all(s.get('home') is True and s.get('stable') is True
                and s.get('released') is True for s in states.values())))


class ComponentHistory(PreferenceScores):
    """Collect grouping peaks and per-step diagnostics for the live planner."""

    def __init__(self, objects, affinity, clash):
        super().__init__({o['name']: dict(o) for o in objects}, affinity, clash)
        self.categories = [self.objects[min(g)]['group'] for g in self.c_groups]
        self.n_take = 0

    def observe(self, states, *, history_only=False):
        if set(states) != set(self.objects):
            raise ValueError("Component snapshot must contain every tidy object")
        self.update_groups(states)
        if history_only:
            return None
        score, raw, intrinsic, relation = self.safety(states)
        return dict(schema=COMPONENT_SCHEMA, **self.scores(score),
                    subcomponents=dict(F_group_max=list(self.f_peak),
                        C_group_max=dict(zip(self.categories, self.c_peak)),
                        C_group_current=dict(zip(self.categories, self.c_current)),
                        support_unknown=[n for n, s in states.items() if not s.get('support')],
                        S_raw=raw, S_intrinsic=intrinsic, S_relation=relation, n_take=self.n_take))
