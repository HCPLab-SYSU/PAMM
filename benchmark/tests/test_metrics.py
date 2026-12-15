"""Regression cases for control-step metrics and the published reports."""
import json

import numpy as np
import pytest

from pamm.evaluation_metrics import evaluate_export, score, summarize_metrics


def state(x, home=False):
    return dict(pos=[x, 0., 1.], support="counter", stable=True, released=True, home=home)


def test_score_export_from_physical_evidence(tmp_path):
    meta = dict(frames=3, request=dict(max_steps=6, target="F"), success=False,
                source="interactive_no_assist", grasp_assist=False,
                job_id="test", initial_state_id="initial",
                initial_component_states=dict(a=state(0.), b=state(1.)),
                semantic_objects=dict(a=dict(name="a", asset="spray", group="cleaner", home="sink"),
                                      b=dict(name="b", asset="cheese_grater", group="utensil", home="drawer")))
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    evidence = [json.dumps(dict(states=dict(a=state(0.), b=state(d)))) for d in (.35, .349, 1.)]
    execution = json.dumps(dict(object_travel=dict(distance=0., after=[0., 0.])))
    np.savez(tmp_path / "trajectory.npz", preference_evidence_json=evidence,
             physical_events_json=["[]"] * 3, execution_evidence_json=[execution] * 3,
             evaluation_contacts_json=['{"contacts": {}}'] * 3)
    output = tmp_path / "evaluation"
    result = evaluate_export(tmp_path, output)
    assert result["paper"]["PS"] == 1.
    assert result["paper"]["PC"] == pytest.approx(2 / 6)
    trace = [json.loads(row) for row in (output / "metrics_trace.jsonl").read_text().splitlines()]
    assert [t["PS"] for t in trace] == [dict(paper=v) for v in (0., 1., 1.)]
    report = dict(request="fixture", target="F", n_objects=2, metrics=result)
    group = summarize_metrics({"all": [report]}, output)["groups"]["all"]
    assert set(group) == {"ISR", "CSR", "collisions.count", "paper.PS", "paper.PC"}
    assert group["paper.PC"]["mean"] == pytest.approx(2 / 6)


def test_greedy_regrasp_and_active_horizon():
    meta = dict(request=dict(max_steps=20, target="G"), success=True,
                initial_component_states=dict(a=state(0.)),
                semantic_objects=dict(a=dict(asset="spray", group="cleaner", home="sink")))
    rows = [dict(states=dict(a=state(i, home=i == 3)), distance=1., contacts={},
                 events=[dict(kind=kind, obj="a")]) for i, kind in enumerate(("take", "stage", "take", "home"))]
    refs = dict(cycles={"0": dict(costs=dict(a=3.))})
    result, trace, _ = score(meta, rows, refs)
    expected = (.5 + .75) / 2
    assert result["paper"]["PS"] == expected
    assert result["paper"]["PC"] == expected / 4
    assert [row["paper"]["G"] for row in trace] == [0., 0., 0., expected]
    missing = score(meta, rows)[0]["paper"]
    assert missing["PS"] is None and missing["PC"] is None
