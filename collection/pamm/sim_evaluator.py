"""Read object poses, release state and support contacts from RoboCasa."""
from __future__ import annotations
import numpy as np

from .preference_tables import affinity as _affinity


class SimStateReader:
    """从 robocasa env 读一帧状态的原始量。fixtures 传入 {home_name: fixture_obj}。"""

    def __init__(self, env, obj_specs, fixtures):
        self.env = env
        self.obj_specs = obj_specs          # [{name, group, home, fragile, hazard, danger_class?}]
        self.fixtures = fixtures            # {"sink": <fx>, "cab": <fx>}
        from .preference_components import ComponentHistory
        from .preference_tables import clash
        self.component_history = ComponentHistory(obj_specs, _affinity, clash)

    def component_states(self, observed):
        """Reuse the actual control frame's contacts/home/support evidence."""
        from copy import deepcopy
        from .support_relations import annotate_barriers
        states = deepcopy(observed)
        annotate_barriers(self.env, states)
        ctrl = getattr(self.env, '_mm_controller', None)
        staged = getattr(ctrl, '_staged_objects', set())
        for name, state in states.items():
            state['staged'] = name in staged and state['stable'] and state['released']
        self.last_component_states = states
        return states

    def raw_components(self):
        """Read release, support and home states."""
        from .home_status import evaluate_home, supports_object
        from .preference_components import DELTA, connected
        from .support_relations import support_owner, annotate_barriers
        env = self.env
        m, d = env.sim.model, env.sim.data
        ctrl = getattr(env, "_mm_controller", None)
        states = {}
        for spec in self.obj_specs:
            name = spec["name"]
            home = evaluate_home(env, name, self.fixtures.get(spec["home"]), spec["home"])
            body = m.body_name2id(name + "_main")
            adr = int(m.jnt_dofadr[int(m.body_jntadr[body])])
            held = ctrl is not None and getattr(ctrl, "_sticky_body", None) == name + "_main"
            from .geometry_query import named_geometries, object_contacts
            object_geom_ids = named_geometries(env, name + '_')
            support, fingers = False, False
            supporting = []
            for contact in object_contacts(env, name + '_'):
                a, b = m.geom_id2name(contact.geom1) or "", m.geom_id2name(contact.geom2) or ""
                other = b if a.startswith(name + "_") else a if b.startswith(name + "_") else None
                if other is None:
                    continue
                fingers |= other.startswith("gripper0_")
                supports = not other.startswith(("gripper0_", "robot0_", "mobilebase0_")) and supports_object(contact, object_geom_ids)
                support |= supports
                owner = support_owner(env, other) if supports else None
                if owner is not None:
                    supporting.append((owner, float(contact.pos[2])))
            owners = {owner for owner, _ in supporting}
            states[name] = dict(pos=self.obj_pos(name).tolist(), home=True if bool(home) else
                                False if home.state == "false" else None,
                                support=next(iter(owners)) if len(owners) == 1 else None,
                                support_z=float(np.mean([z for _, z in supporting])) if supporting else None,
                                released=not held and not fingers,
                                stable=bool(support and np.linalg.norm(d.qvel[adr:adr+3]) <= .03
                                            and np.linalg.norm(d.qvel[adr+3:adr+6]) <= .3))
        annotate_barriers(env, states)
        staged = getattr(ctrl, "_staged_objects", set()) if ctrl is not None else set()
        nodes = {n for n in staged if n in states and states[n]["stable"] and states[n]["released"]}
        for name in states:
            states[name]["staged"] = name in nodes
        edges = [(a, b) for a in nodes for b in nodes if a < b and
                 np.linalg.norm(np.asarray(states[a]["pos"])-states[b]["pos"]) < DELTA]
        for group in connected(nodes, edges):
            if len(group) >= 2:
                for name in group:
                    states[name]["stage_cluster"] = ":".join(sorted(group))
        self.last_component_states = states
        self.component_history.n_take = getattr(ctrl, "_n_successful_takes", 0)
        result = self.component_history.observe(states)
        result['subcomponents'].update(
            home_count=sum(s['home'] is True for s in states.values()),
            all_stable_home=all(s['home'] is True and s['stable'] and s['released'] for s in states.values()))
        return result

    def obj_pos(self, name):
        return np.array(self.env.sim.data.body_xpos[self.env.obj_body_id[name]])
