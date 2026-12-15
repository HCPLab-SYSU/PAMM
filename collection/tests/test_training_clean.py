import numpy as np

from pamm import training_clean as T


def decision(kind, obj, done_kind=None, done_obj=None, inside=True, outcome=True):
    return dict(kind=kind, selected=obj, outcome=dict(kind=done_kind or kind, obj=done_obj or obj, inside=inside) if outcome else None)


def test_the_executed_steps_must_be_the_ones_the_target_planner_chose():
    good = dict(decisions=[decision('stage', 'o1'), decision('place', 'o0'), decision('place_from_stage', 'o1'),
                           decision('place', 'o2', outcome=False)],          # the last one: the episode ended
                physical_events=[dict(kind='home', obj='o0', home=True), dict(kind='home', obj='o1', home=True)])
    assert T.preference_check(good) == (True, [])
    skipped = dict(decisions=[decision('stage', 'o1', outcome=False), decision('place', 'o1')])
    assert [r['reason'] for r in T.preference_check(skipped)[1]] == ['skipped']
    other = dict(decisions=[decision('place', 'o1', done_obj='o2')])
    assert [r['reason'] for r in T.preference_check(other)[1]] == ['different_step']
    knocked = dict(decisions=[decision('place', 'o1')], physical_events=[dict(kind='home', obj='o3', home=True)])
    assert [r['reason'] for r in T.preference_check(knocked)[1]] == ['home_without_decision']


def test_idle_stretches_keep_their_start_and_problem_frames_are_masked_not_cut():
    idle = np.zeros(40, bool)
    idle[5:30] = True                              # 25 idle frames: the first 10 stay
    keep = T.idle_keep(idle)
    assert keep[:15].all() and not keep[15:30].any() and keep[30:].all()
    falling = np.zeros(40, bool)
    falling[20] = True
    assert T.idle_keep(idle, falling).all()        # something still moves in the scene: nothing is cut
    arrays = dict(action=np.zeros((4, 12)), problem=np.array([0, 1, 0, 0], bool))
    assert T.train_mask(arrays).tolist() == [1., 0., 1., 1.]


def test_f_accepts_a_skipped_stage_only_when_every_functional_group_came_together():
    objs = {n: dict(name=n, asset=a, group=g, home='drawer') for n, a, g in
            (('o0', 'spray', 'cleaner'), ('o1', 'cheese_grater', 'utensil'), ('o2', 'mustard', 'spice'))}
    manifest = dict(request=dict(target='F'), semantic_objects=objs,
                    decisions=[decision('stage', 'o1', outcome=False), decision('place', 'o1')])
    def frame(d):
        return dict(states={'o0': dict(pos=[0, 0, 1], stable=True, released=True, support='counter'),
                            'o1': dict(pos=[d, 0, 1], stable=True, released=True, support='counter'),
                            'o2': dict(pos=[3, 3, 1], stable=True, released=True, support='counter')})
    from pamm.preference_components import ComponentHistory
    from pamm.preference_tables import affinity, clash
    groups = ComponentHistory(list(objs.values()), affinity, clash).f_groups
    if not any({'o0', 'o1'} <= set(g) for g in groups):
        raise AssertionError('spray and cheese_grater should be functional mates')
    ok, _ = T.preference_check(manifest, [frame(1.0), frame(0.30)])
    assert ok
    ok, reasons = T.preference_check(manifest, [frame(1.0), frame(0.50)])
    assert not ok and reasons[0]['reason'] == 'functional_group_incomplete'


def test_functional_cleaning_uses_simultaneous_clusters(monkeypatch):
    from pamm import preference_tables
    monkeypatch.setattr(preference_tables, "affinity", lambda a, b: a+b in ("ab", "bc"))
    objects = {n: dict(name=n, asset=n, home="tray", group="food") for n in "abc"}
    manifest = dict(semantic_objects=objects)

    def frame(x):
        return dict(states={n: dict(stable=True, released=True, support="counter", pos=[p, 0., 1.])
                            for n, p in zip("abc", x, strict=True)})

    evidence = [frame([0, .1, 2]), frame([0, 1, 1.1]), frame([0, .35, .52])]
    assert T.functional_together(manifest, evidence)[1] == [False]
    evidence.append(frame([0, .34, .6]))
    assert T.functional_together(manifest, evidence)[1] == [True]
