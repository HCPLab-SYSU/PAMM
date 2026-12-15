"""Single-preference online decisions, recomputed from each actual action outcome."""
import math
from collections import Counter
from itertools import combinations
import numpy as np
from .home_status import evaluate_home
from .preference_tables import affinity, clash
from .navigation_cost import two_leg_cost
from .preference_components import safety_home_gains
from .preference_labels import preference, PREFERENCES

# A staged mate this close to an object was staged beside it (cluster distance
# 0.25 m plus landing error). Staging the object back next to that mate is the
# "A beside B, then B beside A" loop; such a stage is not planned.
STAGED_MATE_BESIDE = .35
# A stage with no legal target is only requested when it is worth it; a near
# miss of the cluster distance gave C requests of +0.004.
MIN_UNTARGETED_STAGE_GAIN = .05
MAX_PLACE_ATTEMPTS = 3


class LivePlanner:
    def __init__(self, ctrl, specs, fixtures, target, history=None, surface_at=None):
        target = preference(target)
        if target not in PREFERENCES or len(target) != 1:
            raise ValueError("Expected one target preference")
        self.ctrl, self.specs, self.fixtures, self.target = ctrl, specs, fixtures, target
        self.history = history
        self.surface_at = surface_at
        self.stage_attempts, self.placed_attempts = set(), set()
        self.stage_counts, self.place_counts = Counter(), Counter()
        self.stage_deferred, self.place_deferred = {}, {}
        self.progress_epoch = 0
        self.decisions = []

    readmit_unhomed = False

    def state_key(self):
        """Only completed recorded actions can advance this coarse state key."""
        positions = {n: np.asarray(self.ctrl.obj_pos(n + '_main'), float) for n in self.specs}
        base = np.asarray(self.ctrl.obj_pos('mobilebase0_base'), float)
        model, data = self.ctrl.env.sim.model, self.ctrl.env.sim.data
        def orientation(body):
            q = np.asarray(data.body_xquat[model.body_name2id(body)], float).copy()
            # q and -q encode the same rotation. Ignore numerical sign flips.
            if q[np.argmax(np.abs(q))] < 0:
                q = -q
            return tuple(np.round(q, 2))
        return (tuple((n, self.home(n), *np.round(positions[n], 2)) for n in sorted(self.specs)),
                tuple(np.round(base, 2)),
                tuple(orientation(n + '_main') for n in sorted(self.specs)),
                orientation('mobilebase0_base'))

    def report_execution(self, record, steps):
        """Record the outcome of the selected action."""
        decision = self.decisions[-1]
        name, kind = decision['selected'], decision['kind']
        changed = steps > 0 and self.state_key() != decision['_state_key']
        if changed:
            self.progress_epoch += 1
        decision.update(executed_steps=int(steps), outcome=dict(record),
                        state_changed=bool(changed))
        if kind == 'stage':
            if name not in getattr(self.ctrl, '_staged_objects', set()):
                self.stage_deferred[name] = self.progress_epoch
        elif (steps == 0 and self.place_counts[name] < 2 and
              record.get('fail_mode') in ('pick_route_unavailable', 'pick_stand_unavailable',
                                           'pick_navigation_failed', 'pick_preparation_unavailable',
                                           'pick_stand_out_of_reach')):
            self.place_deferred[name] = self.progress_epoch
            self.placed_attempts.discard(name)

    def _related(self, a, b):
        return (affinity(self.specs[a]['asset'], self.specs[b]['asset']) if self.target == 'F'
                else self.specs[a]['group'] == self.specs[b]['group'])

    def home(self, name):
        spec = self.specs[name]
        return bool(evaluate_home(self.ctrl.env, name, self.fixtures[spec["home"]], spec["home"]))

    def route(self, name):
        from .scene_placement import LayoutSampler
        from .motion_primitives import container_place_target
        ctrl = self.ctrl
        obj = ctrl.obj_pos(name + "_main")
        sampler = LayoutSampler(ctrl.env, ctrl, list(self.specs.values()))
        entry = getattr(ctrl, "spawn_stands", {}).get(name + "_main")
        from .admitted_pose import valid_entry
        from .pick_approach import geometric_grasp_stands, usable_grasp_stand
        reusable = valid_entry(ctrl,name+'_main',entry) and usable_grasp_stand(obj, entry['stand'])
        stands = [np.asarray(entry["stand"])] if reusable else geometric_grasp_stands(sampler, obj)
        spec = self.specs[name]
        destination = (ctrl.obj_pos("c_tray_main") if spec["home"] == "tray" else
                       container_place_target(ctrl.env, self.fixtures[spec["home"]]))
        from .navigation_cost import destination_stands
        home_stands = destination_stands(ctrl, destination, self.fixtures[spec['home']])
        admitted = entry if reusable else None
        return two_leg_cost(ctrl, name + "_main", stands, home_stands, admitted=admitted,
                            home_facing=destination[:2])

    def next_action(self):
        remaining = [n for n in sorted(self.specs) if n not in self.placed_attempts and not self.home(n)]
        if not remaining and self.readmit_unhomed:
            # Replan for displaced objects.
            remaining = [n for n in sorted(self.specs)
                         if not self.home(n) and self.place_counts[n] < MAX_PLACE_ATTEMPTS]
        if not remaining:
            return None
        routes = {name: self.route(name) for name in remaining}
        costs = {name: routes[name]["cost"] if routes[name]["cost"] is not None else math.inf for name in remaining}
        feasible = [name for name in remaining if math.isfinite(costs[name]) and
                    (name not in self.place_deferred or self.progress_epoch > self.place_deferred[name])]
        if not feasible:
            self.decisions.append(dict(remaining=remaining, routes=routes, selected=None, reason="no_feasible_two_leg_route"))
            return None
        ctrl = self.ctrl
        positions = {n: ctrl.obj_pos(n + "_main") for n in self.specs}

        safety_gains = {}
        if self.target == "S":
            states = {n: dict(pos=positions[n], home=self.home(n), stable=True,
                              released=True, support=self.surface_at(positions[n][:2]) if self.surface_at else 'surface')
                      for n in self.specs}
            clashes = [(a, b) for a, b in combinations(sorted(self.specs), 2)
                       if clash(self.specs[a]["asset"], self.specs[b]["asset"])]
            safety_gains = safety_home_gains(self.specs, states, clashes)

        stage_candidates = []
        stage_gains = {}
        stage_evidence = {}
        if self.target in ("F", "C"):
            from .stage_semantics import component_gain, mate_target
            from .support_relations import prediction_context
            support = prediction_context(ctrl.env, self.surface_at)
            homes = {n: self.home(n) for n in self.specs}
            for name in feasible:
                mates = [b for b in remaining if b != name and self._related(name, b)]
                retry_ready = (self.stage_counts[name] == 0 or
                               self.progress_epoch > self.stage_deferred.get(name, self.progress_epoch))
                staged = getattr(ctrl, '_staged_objects', set())
                beside = [(b, float(np.linalg.norm(np.asarray(positions[b], float) - np.asarray(positions[name], float))))
                          for b in mates if b in staged]
                beside = [(b, d) for b, d in beside if d <= STAGED_MATE_BESIDE]
                if beside and self.stage_counts[name] < 2 and name not in staged:
                    stage_evidence[name] = dict(reason='mate_already_staged_beside',
                                                mates=[dict(name=b, distance=d) for b, d in beside])
                    continue
                if (self.stage_counts[name] < 2 and retry_ready and mates and
                        name not in staged):
                    nominal = max(component_gain(self.specs, self.target, positions, name,
                        mate_target(positions[name], positions[b]), homes, self.history, **support) for b in mates)
                    options = self.stage_options(name, mates, positions, homes)
                    gain = max((r['gain'] for r in options), default=nominal)
                    stage_evidence[name] = dict(nominal_gain=nominal,
                        geometry_gain=max((r['gain'] for r in options), default=None),
                        targets=[{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in r.items()}
                                 for r in options],
                        reason='legal_component_target' if options else 'bounded_stage_request_for_defer')
                    stage_gains[name] = gain
                    if not options and gain < MIN_UNTARGETED_STAGE_GAIN:
                        stage_evidence[name]['reason'] = 'negligible_gain_without_target'
                        continue
                    if gain > 1e-9:
                        stage_candidates.append((name, gain, bool(options)))
        if stage_candidates:
            selected = min(stage_candidates, key=lambda pair: (not pair[2], -round(pair[1], 12), costs[pair[0]], pair[0]))[0]
            kind = "stage"
            self.stage_attempts.add(selected)
            self.stage_counts[selected] += 1
            # A pending request is not eligible again without real feedback.
            self.stage_deferred[selected] = self.progress_epoch
        else:
            protected = set()
            if self.target in ('F', 'C'):
                for name in remaining:
                    if (self.stage_counts[name] == 1 and name in self.stage_deferred and
                            name not in getattr(ctrl, '_staged_objects', set())):
                        mates = {b for b in remaining if b != name and self._related(name, b)}
                        if mates:
                            protected.update(mates | {name})
            choices = [n for n in feasible if n not in protected] or feasible
            selected = min(choices, key=lambda n: (-safety_gains[n], costs[n], n) if self.target == "S" else (costs[n], n))
            kind = "place_from_stage" if selected in getattr(ctrl, "_staged_objects", set()) else "place"
            self.placed_attempts.add(selected)
            self.place_counts[selected] += 1
        decision = dict(remaining=remaining, routes=routes, selected=selected, kind=kind,
                        feasible=list(feasible),
                        decision_id='decision_%d' % len(self.decisions),
                        attempt=self.stage_counts[selected] if kind == 'stage' else self.place_counts[selected],
                        progress_epoch=self.progress_epoch, _state_key=self.state_key(),
                        stage_component_gains=stage_gains,
                        stage_candidate_evidence=stage_evidence,
                        safety_home_gains=safety_gains,
                        robot_position=ctrl.obj_pos("mobilebase0_base").tolist())
        self.decisions.append(decision)
        return kind, selected

    def stage_options(self, name, mates, positions, homes):
        from .stage_preflight import stage_targets
        if self.surface_at is None:
            raise ValueError('F/C planning requires the shared support lookup')
        return stage_targets(self.ctrl, self.specs, self.target, name, mates, positions,
                             homes, self.surface_at, self.history)

    def actions(self):
        for _ in range(4*len(self.specs)):
            action = self.next_action()
            if action is None:
                return
            yield action


class InteractivePlanner(LivePlanner):
    """The planner of interactive sessions (people, AI agents, background driver): plans a disturbed object again."""
    readmit_unhomed = True
