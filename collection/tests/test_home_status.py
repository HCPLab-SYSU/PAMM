import unittest
from types import SimpleNamespace
from pamm.home_status import classify_home, supports_object


class HomeEvidenceTest(unittest.TestCase):
    def test_ceiling_contact_is_not_support_in_either_geom_order(self):
        upward = SimpleNamespace(geom1=1, geom2=2, frame=[0, 0, 1])
        self.assertTrue(supports_object(upward, {2}))
        self.assertFalse(supports_object(upward, {1}))
        downward = SimpleNamespace(geom1=2, geom2=1, frame=[0, 0, -1])
        self.assertTrue(supports_object(downward, {2}))
        self.assertFalse(supports_object(downward, {1}))

    def test_geometry_alone_does_not_prove_home(self):
        self.assertEqual(classify_home(True, False, True, 0, 0).state, "uncertain")
        self.assertFalse(classify_home(True, True, False, 0, 0))

    def test_falling_or_sliding_inside_is_not_success(self):
        self.assertEqual(classify_home(True, True, True, .2, 0).state, "uncertain")
        self.assertFalse(classify_home(True, True, True, 0, float("nan")))

    def test_released_stable_support_passes(self):
        self.assertTrue(classify_home(True, True, True, .001, .01))
        self.assertFalse(classify_home(False, True, True, .001, .01))

    def test_resting_on_another_object_names_it(self):
        from pamm.home_status import resting_on_objects
        names = {1: 'o0_g0', 2: 'o1_g3', 3: 'stack_1_main_group_4_inner', 4: 'gripper0_pad'}
        on_o1 = SimpleNamespace(geom1=2, geom2=1, frame=[0, 0, 1])        # o1 pushes o0 up
        under = SimpleNamespace(geom1=1, geom2=2, frame=[0, 0, 1])        # o0 pushes o1 up
        drawer = SimpleNamespace(geom1=3, geom2=1, frame=[0, 0, 1])
        finger = SimpleNamespace(geom1=4, geom2=1, frame=[0, 0, 1])
        found = resting_on_objects([on_o1, under, drawer, finger], {1}, names.get, {'o0': 0, 'o1': 1}, 'o0')
        self.assertEqual(found, {'o1'})
