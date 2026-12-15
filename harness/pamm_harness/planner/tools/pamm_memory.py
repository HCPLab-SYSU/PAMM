"""Track objects and relations in the place graph."""
from __future__ import annotations

import copy
import math
from pathlib import Path

from pamm_harness.environment.place_graph import _derive_places, _place_route


class ReferenceMemory:
    def __init__(self, spacing=.5):
        self.spacing = spacing
        self.places, self.edges, self.path, self.nodes, self.relations = [], {}, [], {}, {}
        self.nodes['robot'] = {'id':'robot', 'kind':'robot', 'name':'mobile manipulator', 'history':[]}
        self.observations = {}
        self.current = None
        self.revision = 0

    def observe(self, observation_id, state, frames, states=None):
        xy = [float(x) for x in state[8:10]]
        if not all(math.isfinite(x) for x in xy):
            raise ValueError("Invalid odometry")
        for sample in list(states) if states is not None else [state]:
            point = [float(v) for v in sample[8:10]]
            if not self.path or math.dist(self.path[-1], point) >= .05:
                self.path.append(point)
        # Map PAMM xy coordinates to the graph’s xz plane.
        graph = _derive_places([[p[0], 0., p[1]] for p in self.path], spacing_m=self.spacing)
        for place in graph["nodes"]:
            key = f"p{place['id']}"
            node = self.nodes.setdefault(key, {"id": key, "kind": "place", "name": "observed location",
                                               "caption": "", "history": []})
            node.update(xy=[place["position"][0], place["position"][2]], visits=place["visits"])
            _, distance = _place_route(graph, graph["current"], place["id"])
            node["travelled_route_m"] = distance
        self.places = [self.nodes[f"p{p['id']}"] for p in graph["nodes"]]
        self.edges = {(e["a"],e["b"]): {"source": f"p{e['a']}", "target": f"p{e['b']}",
                      "kind": "travelled", "arc_m": e["arc_m"], "span": e["span"]} for e in graph["edges"]}
        self.current = f"p{graph['current']}"
        self.nodes['robot']['xy'] = xy
        for node in self.nodes.values():
            if node['kind'] in {'object', 'container'} and node.get('observation_id') != observation_id:
                node['verification_status'] = 'pending'
        for relation in self.relations.values():
            if relation['evidence_kind']=='visual' and relation['observation_id']!=observation_id:
                relation['verification_status']='pending'
        near = min(self.places, key=lambda n: math.dist(n["xy"], xy))
        target = near["id"]
        self.observations[observation_id] = {"xy": xy, "place": target, "frames": dict(frames)}
        near.update(observation_id=observation_id, frame=frames.get("front"))

    def annotate_node(self, kind, name, caption, observation_id, node_id=None, camera="front", bbox=None,
                      visibility="observed", location_description=""):
        if kind not in {"place", "object", "container"} or not name.strip():
            raise ValueError("A node needs a kind and a name")
        observation = self.observations.get(observation_id)
        if observation is None or camera not in observation["frames"]:
            raise ValueError("Use a returned observation ID and camera")
        if visibility not in {'observed', 'occluded', 'uncertain'}:
            raise ValueError('visibility must be observed, occluded, or uncertain')
        if bbox is not None:
            if len(bbox) != 4 or not all(isinstance(x, (int, float)) and math.isfinite(x) and 0 <= x <= 1 for x in bbox):
                raise ValueError("bbox must be normalized x0,y0,x1,y1")
            if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                raise ValueError("bbox must have positive area")
        if node_id is None and kind == "place":
            node_id = observation["place"]
        if node_id is None:
            node_id = f"entity-{sum(n['kind'] in {'object','container'} for n in self.nodes.values()) + 1}"
            self.nodes[node_id] = {"id": node_id, "kind": kind, "history": []}
        if node_id not in self.nodes or self.nodes[node_id]["kind"] != kind:
            raise ValueError("Unknown node or incompatible node kind")
        node = self.nodes[node_id]
        record = {"name": name[:100], "caption": caption[:600], "observation_id": observation_id,
                  "observation_place": observation["place"], "observation_xy": observation["xy"],
                  "frame": observation["frames"][camera], "camera": camera, "bbox": bbox}
        record.update(visibility=visibility, verification_status='current' if visibility=='observed' else 'pending',
                      object_location={'description':location_description, 'evidence_kind':'planner_interpretation'})
        node.update(record)
        if visibility == 'observed':
            node['last_seen'] = copy.deepcopy(record)
        node["history"].append(copy.deepcopy(record))
        self.revision += 1
        return self.public_node(node)

    def annotate_relation(self, source, target, relation, description, evidence_kind, observation_id=None, active=True):
        if source not in self.nodes or target not in self.nodes or source == target:
            raise ValueError("Relations require two different known node IDs")
        if not relation.strip() or evidence_kind not in {"visual", "instruction", "inference"}:
            raise ValueError("Specify a relation and visual/instruction/inference evidence")
        if evidence_kind == "visual" and observation_id not in self.observations:
            raise ValueError("Visual relations require a returned observation ID")
        key = (source, target, relation)
        old = self.relations.get(key)
        row = {"source": source, "target": target, "relation": relation[:80], "description": description[:600],
               "evidence_kind": evidence_kind, "observation_id": observation_id, "active": bool(active),
               "history": copy.deepcopy(old["history"]) if old else []}
        row['verification_status']='current' if evidence_kind=='visual' else 'semantic'
        row["history"].append({k: v for k, v in row.items() if k != "history"})
        self.relations[key] = row
        self.revision += 1
        return {k: v for k, v in row.items() if k != "history"}

    @staticmethod
    def public_node(node):
        return {k: v for k, v in node.items() if k not in {"frame", "history", "last_seen"}}

    def snapshot(self, full=False):
        return {"revision": self.revision, "current_place": self.current,
                "coordinate_semantics": "xy and object anchors are robot observation positions; object world poses are unmeasured",
                "nodes": [copy.deepcopy(n) if full else self.public_node(n) for n in self.nodes.values()],
                "travelled_edges": list(self.edges.values()),
                "relations": [copy.deepcopy(r) if full else {k: v for k, v in r.items() if k != "history"}
                              for r in self.relations.values()],
                "path": copy.deepcopy(self.path if full else self.path[-256:]),
                "path_points_total": len(self.path), "path_window": "all" if full else "latest 256 points"}

    def recall(self, node_id):
        node = self.nodes[node_id]
        frame = node.get('last_seen', node).get('frame')
        return self.public_node(node), Path(frame) if frame else None
