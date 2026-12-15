import unittest
from pamm.preference_components import ComponentHistory, safety_home_gains


def objects():
    return [dict(name=n, group="utensil", home="drawer", asset=n) for n in "abc"]


def states(positions):
    return {n: dict(pos=(x, 0), stable=True, released=True, home=False,
                    support='counter', support_z=1.) for n, x in zip("abc", positions)}


class PreferenceSemanticsTest(unittest.TestCase):
    def history(self):
        return ComponentHistory(objects(), lambda a, b: frozenset((a, b)) in
                                {frozenset("ab"), frozenset("bc")}, lambda a, b: False)

    def test_pair_union_cannot_invent_simultaneous_cluster(self):
        history = self.history()
        self.assertAlmostEqual(history.observe(states([0, .1, 2]))["F"], 2/3)
        self.assertAlmostEqual(history.observe(states([0, 2, 2.1]))["F"], 2/3)
        self.assertEqual(history.observe(states([0, .1, .2]))["F"], 1)
        self.assertEqual(history.observe(states([0, 2, 4]))["F"], 1)

    def test_strict_grouping_boundary_and_checkpoint(self):
        from pamm.interactive_env import _owned_fields, _restore_fields
        history = self.history()
        self.assertEqual(history.observe(states([0, .35, 2]))['F'], 0.)
        saved = _owned_fields(history)
        self.assertEqual(history.observe(states([0, .349, 2]))['F'], 2/3)
        _restore_fields(history, saved)
        self.assertEqual(history.observe(states([0, .35, 2]))['F'], 0.)

    def test_carried_passing_does_not_count(self):
        s = states([0, .1, .2])
        s["b"]["released"] = False
        self.assertEqual(self.history().observe(s)["F"], 0)

    def test_no_affinity_never_falls_back_to_home(self):
        h = ComponentHistory(objects(), lambda a, b: False, lambda a, b: False)
        s = states([0, 1, 2])
        for value in s.values():
            value["home"] = True
        self.assertIsNone(h.observe(s)["F"])

    def test_category_memory_is_group_mean_not_pairwise_union(self):
        h = self.history()
        first = h.observe(states([0, .1, 10]))["C"]
        second = h.observe(states([0, 10, 10.1]))["C"]
        self.assertAlmostEqual(first, second)
        self.assertAlmostEqual(second, 1/3)

    def test_category_counts_one_moved_object_or_initial_neighbours_equally(self):
        initial = states([0, .18, .24])
        moved = states([0, .18, .24])
        moved['a']['staged'] = True
        moved['a']['stage_cluster'] = 'a'
        self.assertEqual(self.history().observe(initial)['C'], 1.)
        self.assertEqual(self.history().observe(moved)['C'], 1.)

    def test_category_averages_placed_pairs(self):
        state = states([0, .1, .2])
        state["b"]["released"] = False
        self.assertAlmostEqual(self.history().observe(state)['C'], 1/3)

    def test_category_plateau_decay_and_history_after_separation(self):
        h = ComponentHistory(objects()[:2], lambda a,b: False, lambda a,b: False)
        state = {k:v for k,v in states([0, .65]).items()}
        import math
        self.assertAlmostEqual(h.observe(state)['C'], math.exp(-.65/.35))
        state['b']['pos'] = (.25, 0)
        self.assertEqual(h.observe(state)['C'], 1.)
        state['b']['pos'] = (2., 0)
        result = h.observe(state)
        self.assertEqual(result['C'], 1.)
        self.assertLess(result['subcomponents']['C_group_current']['utensil'], .02)

    def test_missing_support_excludes_unplaced_pairs(self):
        h = self.history()
        state = states([0, .1, .2])
        state['a']['support'] = None
        self.assertAlmostEqual(h.observe(state)['C'], 1/3)
        self.assertEqual(h.observe(state)['F'], 2/3)
        state['a']['support'] = 'counter'
        self.assertEqual(h.observe(state)['C'], 1.)

    def test_shared_home_does_not_merge_categories(self):
        objs = objects()
        for obj, group in zip(objs, ("utensil", "spice", "food")):
            obj["group"] = group
        h = ComponentHistory(objs, lambda a, b: False, lambda a, b: False)
        self.assertIsNone(h.observe(states([0, .1, .2]))["C"])

    def test_home_exempts_relationship_risk(self):
        h = ComponentHistory(objects(), lambda a, b: False, lambda a, b: True)
        s = states([0, .1, .2])
        self.assertEqual(h.observe(s)["S"], 0)
        for value in s.values():
            value["home"] = True
        self.assertEqual(h.observe(s)["S"], 1)

    def test_safety_gain_uses_same_normalized_score(self):
        objs = objects()
        objs[0]["hazard"] = True
        objs[1]["fragile"] = True
        h = ComponentHistory(objs, lambda a, b: False, lambda a, b: {a, b} == {"b", "c"})
        s = states([2, 0, .1])
        baseline = h.observe(s)["S"]
        gains = safety_home_gains(h.objects, s, h.clashes)
        self.assertAlmostEqual(gains["a"], 1/6)
        self.assertGreater(gains["c"], gains["a"])
        for name in s:
            projected = {**s, name: {**s[name], "home": True}}
            self.assertAlmostEqual(gains[name], h.observe(projected)["S"] - baseline)

    def test_isolated_hazard_scores_home_progress(self):
        objs = objects()
        objs[0]["hazard"] = True
        h = ComponentHistory(objs, lambda a,b: False, lambda a,b: False)
        s = states([0, 1, 2])
        self.assertEqual(h.observe(s)["S"], .5)
        s["a"]["staged"] = True
        self.assertEqual(h.observe(s)["S"], .5)
        s["a"]["home"] = True
        self.assertEqual(h.observe(s)["S"], 1)
