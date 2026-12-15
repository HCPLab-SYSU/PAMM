from copy import deepcopy
from pamm.evaluation_metrics import score
from pamm.preference_components import ComponentHistory, pending_components


def test_live_and_deferred_grouping_match_the_evaluation_trace(monkeypatch):
    from pamm import preference_tables
    monkeypatch.setattr(preference_tables, "affinity", lambda a, b: True)
    monkeypatch.setattr(preference_tables, "clash", lambda a, b: True)
    specs = {n: dict(name=n, asset=n, group="food", home="tray", hazard=n=="a") for n in ("a", "b")}
    initial = {n: dict(pos=[i, 0, 1], home=False, support="table", stable=True, released=True)
               for i, n in enumerate(specs)}
    staged = deepcopy(initial)
    staged["a"].update(pos=[.8, 0, 1], staged=True)
    dropped = deepcopy(initial)
    dropped["a"].update(stable=False, pos=[0, 0, .1])
    rows = [dict(states=s, events=[], contacts={}, distance=0.) for s in (staged, initial, dropped)]
    meta = dict(request=dict(target="F", max_steps=3), semantic_objects=specs,
                initial_component_states=initial, success=False)
    _, trace, _ = score(meta, rows)
    assert trace[0]["paper"]["F"] == trace[1]["paper"]["C"] == 1
    assert trace[0]["paper"]["S"] < trace[1]["paper"]["S"]
    online = ComponentHistory(list(specs.values()), preference_tables.affinity, preference_tables.clash)
    light = deepcopy(online)
    online.observe(initial)
    light.observe(initial, history_only=True)
    for expected, row in zip(trace, rows, strict=True):
        actual = online.observe(row["states"])
        light.observe(row["states"], history_only=True)
        assert all(expected["paper"][key] == actual[key] for key in "FCS")
        assert light.f_peak == online.f_peak and light.c_peak == online.c_peak
    assert pending_components(initial)["status"] == "pending_offline"
