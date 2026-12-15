import unittest
from unittest.mock import patch
from functools import partial
from pamm.stage_semantics import stage_groups, are_mates, component_gain as raw_gain, mate_target

component_gain = partial(raw_gain, support_at=lambda p: dict(support='counter', support_z=1.))


class StageSemanticsTest(unittest.TestCase):
    def test_category_companions_are_not_storage_companions(self):
        specs = {"a": dict(group="utensil", home="drawer", asset="whisk"),
                 "b": dict(group="spice", home="drawer", asset="cinnamon"),
                 "c": dict(group="utensil", home="drawer", asset="measuring_cup")}
        self.assertFalse(are_mates(specs, "C", "a", "b"))
        self.assertTrue(are_mates(specs, "C", "a", "c"))
        self.assertNotEqual(stage_groups(specs, "C")["a"], stage_groups(specs, "C")["b"])

    def test_functional_mates_can_cross_categories_and_homes(self):
        specs = {"a": dict(group="food", home="tray", asset="bread"),
                 "b": dict(group="utensil", home="drawer", asset="knife")}
        with patch("pamm.stage_semantics.affinity", return_value=True):
            self.assertTrue(are_mates(specs, "F", "a", "b"))
            self.assertEqual(stage_groups(specs, "F")["a"], stage_groups(specs, "F")["b"])
        self.assertFalse(are_mates(specs, "G", "a", "b"))

    def test_gain_uses_actual_category_distance_not_shared_home(self):
        specs = {n: dict(name=n, group=g, home='drawer', asset=n)
                 for n, g in [('a', 'utensil'), ('b', 'spice'), ('c', 'utensil')]}
        positions = {'a': [0., 0., 1.], 'b': [1., 0., 1.], 'c': [2., 0., 1.]}
        toward_c = component_gain(specs, 'C', positions, 'a', mate_target(positions['a'], positions['c']))
        toward_b = component_gain(specs, 'C', positions, 'a', mate_target(positions['a'], positions['b']))
        self.assertGreater(toward_c, toward_b)
        self.assertEqual(component_gain(specs, 'C', positions, 'b', positions['a']), 0.)
        self.assertEqual(component_gain(specs, 'C', positions, 'a', positions['a']), 0.)

    def test_prediction_preserves_history_and_does_not_reearn_old_maximum(self):
        from pamm.preference_components import ComponentHistory
        specs = {n: dict(name=n, group='utensil', home='drawer', asset=n) for n in ('a', 'b')}
        history = ComponentHistory(list(specs.values()), lambda a,b: True, lambda a,b: False)
        history.f_peak = [2]
        history.c_peak[0] = 1.
        positions = {'a': [0., 0., 1.], 'b': [2., 0., 1.]}
        for target in ('F', 'C'):
            self.assertEqual(component_gain(specs, target, positions, 'a', [1.82, 0., 1.], history=history), 0.)
        self.assertEqual(history.f_peak, [2])
        self.assertEqual(history.c_peak, [1.])

    def test_functional_gain_crosses_homes_without_inventing_category_gain(self):
        specs = {'a': dict(name='a', group='food', home='tray', asset='bread'),
                 'b': dict(name='b', group='utensil', home='drawer', asset='knife')}
        positions = {'a': [0., 0., 1.], 'b': [2., 0., 1.]}
        with patch('pamm.stage_semantics.affinity', return_value=True):
            self.assertEqual(component_gain(specs, 'F', positions, 'a', [1.82, 0., 1.]), 1.)
            self.assertEqual(component_gain(specs, 'C', positions, 'a', [1.82, 0., 1.]), 0.)
