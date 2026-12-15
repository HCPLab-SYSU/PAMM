from collections import Counter

import pytest

from pamm.preference_labels import identifier, preference
from pamm.suite import load_suite, select_rows


def test_retired_preference_inputs_are_rejected():
    for token in ("E", "effort"):
        with pytest.raises(ValueError):
            preference(token)
        with pytest.raises(ValueError):
            select_rows("seen161", target=token)
    with pytest.raises(ValueError):
        identifier("human-v2-4obj-r9311022-FxE-E")


def test_public_scene_identity():
    rows = load_suite("seen161")["requests"]
    row, = [r for r in rows if r["id"] == "human-v2-4obj-r9311022-FxG-G"]
    assert row["training_demonstration"] and row["config"]["target"] == "G"
    assert row["config"]["episode"]["asset_selection_seed"] == 998913101
    assert Counter(r["config"]["target"] for r in rows) == dict.fromkeys("FCGS", 161)
