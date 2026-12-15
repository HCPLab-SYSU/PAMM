from collection.scripts.export_lerobot import exclusion_reason, load_exclusions


def test_the_four_jump_trajectories_are_on_the_list():
    rows = load_exclusions()
    assert len(rows) == 4 and all(r["reason"] == "base_jump" and r["detail"] for r in rows.values())


def test_a_listed_job_and_a_job_marked_at_saving_are_excluded_and_others_are_not():
    rows = {"listed": dict(reason="base_jump")}
    assert exclusion_reason(dict(job_id="listed"), rows) == "base_jump"
    assert exclusion_reason(dict(job_id="other", excluded_from_training=dict(reason="base_jump")), rows) == "base_jump"
    assert exclusion_reason(dict(job_id="other"), rows) is None
