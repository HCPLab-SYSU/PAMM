"""Place graph construction and routing."""
import math

def _derive_places(path, spacing_m=2.5, snap_frac=0.6, jump_m=0.5, max_nodes=64):
    """Derive nodes and walked edges from the path prefix. Node IDs stay stable as the path grows.
    New nodes are spaced by spacing_m, up to max_nodes. Gaps longer than jump_m start a new
    traversal. Each edge records the length and path-index span of the shortest observed
    traversal.
    """
    if not path:
        return {"nodes": [], "edges": [], "current": None}

    def xz(a, b):
        return math.hypot(float(a[0]) - float(b[0]), float(a[2]) - float(b[2]))

    spacing = float(spacing_m)
    snap = float(snap_frac) * spacing
    jump = float(jump_m)

    nodes = [{"id": 0, "position": list(map(float, path[0])), "visits": 1,
              "path_index": 0}]
    edges = {}
    current = 0
    left_index = 0          # where the robot left `current`
    arc = 0.0
    clean = True            # no teleport warp since leaving `current`

    def link(a, b, length, span):
        key = (a, b) if a < b else (b, a)
        prev = edges.get(key)
        # Keep the path span of the shortest observed traversal.
        if prev is None or length < prev["arc_m"]:
            edges[key] = {"arc_m": round(float(length), 3), "span": list(span)}

    for i in range(1, len(path)):
        seg = xz(path[i - 1], path[i])
        arc += seg
        if seg > jump:
            clean = False

        best, best_d = None, None
        for n in nodes:
            d = xz(path[i], n["position"])
            if best_d is None or d < best_d:
                best, best_d = n, d

        if best_d <= snap and best["id"] != current:
            if clean:
                link(current, best["id"], arc, (left_index, i))
            best["visits"] += 1
            current, left_index, arc, clean = best["id"], i, 0.0, True
        elif best_d > spacing and len(nodes) < int(max_nodes):
            new = {"id": len(nodes), "position": list(map(float, path[i])),
                   "visits": 1, "path_index": i}
            nodes.append(new)
            if clean:
                link(current, new["id"], arc, (left_index, i))
            current, left_index, arc, clean = new["id"], i, 0.0, True

    return {
        "nodes": nodes,
        "edges": [{"a": a, "b": b, **v} for (a, b), v in sorted(edges.items())],
        "current": current,
    }

def _place_route(graph, start_id, goal_id):
    """Return the shortest walked route and its length in metres, or (None, None) for disconnected
    places.
    """
    if start_id == goal_id:
        return [start_id], 0.0
    adj = {}
    for e in graph["edges"]:
        adj.setdefault(e["a"], []).append((e["b"], e["arc_m"]))
        adj.setdefault(e["b"], []).append((e["a"], e["arc_m"]))
    dist = {start_id: 0.0}
    prev = {}
    seen = set()
    while True:
        node = min((n for n in dist if n not in seen), key=lambda n: dist[n],
                   default=None)
        if node is None:
            return None, None
        if node == goal_id:
            break
        seen.add(node)
        for nxt, w in adj.get(node, ()):
            if nxt in seen:
                continue
            if nxt not in dist or dist[node] + w < dist[nxt]:
                dist[nxt] = dist[node] + w
                prev[nxt] = node
    route = [goal_id]
    while route[-1] != start_id:
        route.append(prev[route[-1]])
    route.reverse()
    return route, round(dist[goal_id], 3)
