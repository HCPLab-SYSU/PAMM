from types import SimpleNamespace
import unittest

import numpy as np

from pamm.assist import NavAssist, CARRY_CLEARANCE, CARRY_HAND, travel_pose, tucked, hand_local


def fake_env(states, work=None, held='o0', hand=(.3, 0., 1.10)):
    """Only what the travel pose reads: base at the origin facing +x, the
    held object's bottom 0.20 m below the hand (1.10 m by default)."""
    hand = np.asarray(hand, float)
    return SimpleNamespace(
        states=states, observer=SimpleNamespace(held=held), work_surface_z=work,
        ctrl=SimpleNamespace(_obj_z_range=lambda name: (-.05, .05),
                             obj_pos=lambda name: np.zeros(3) if name == 'mobilebase0_base' else hand - [0., 0., .15]),
        env=SimpleNamespace(sim=SimpleNamespace(data=SimpleNamespace(
            get_body_xmat=lambda name: np.eye(3), get_site_xpos=lambda site: hand))))


def nav(states, work=None, held='o0'):
    assist = object.__new__(NavAssist)
    assist.params = {}
    assist.env = fake_env(states, work, held)
    return assist


class CarryHeightTest(unittest.TestCase):
    def test_objects_in_drawers_do_not_lower_the_carry_height(self):
        # Three objects already home in drawers / the sink, the fourth in hand.
        states = dict(o0=dict(support_z=None), o1=dict(support_z=.70), o2=dict(support_z=.55), o3=dict(support_z=.71))
        rest = nav(states, work=.92)._rest_world()
        bottom = rest[2] - .20
        self.assertGreaterEqual(bottom, .92 + CARRY_CLEARANCE - 1e-9)
        self.assertGreaterEqual(rest[2], .92 + CARRY_HAND - 1e-9)
        old = nav(states, work=None)._rest_world()
        self.assertLess(old[2] - .20, .92)

    def test_a_higher_live_surface_still_counts(self):
        states = dict(o0=dict(support_z=None), o1=dict(support_z=1.05))
        rest = nav(states, work=.92)._rest_world()
        self.assertGreaterEqual(rest[2] - .20, 1.05 + CARRY_CLEARANCE - 1e-9)



class TuckedTest(unittest.TestCase):
    states = dict(o0=dict(support_z=None), o1=dict(support_z=.70))

    def test_hand_at_the_travel_pose_counts_as_tucked(self):
        rest = travel_pose(fake_env(self.states, .92))
        self.assertTrue(tucked(fake_env(self.states, .92, hand=rest)))
        self.assertFalse(tucked(fake_env(self.states, .92, hand=rest - [0., 0., .10])))   # carried too low
        self.assertFalse(tucked(fake_env(self.states, .92, hand=rest + [.25, 0., 0.])))   # arm still stretched out

    def test_a_tuck_that_stopped_short_is_not_offered_again_for_the_same_grip(self):
        rest = travel_pose(fake_env(self.states, .92))
        env = fake_env(self.states, .92, hand=rest - [0., 0., .08])
        self.assertFalse(tucked(env))
        env._tucked = dict(held='o0', hand=hand_local(env))
        self.assertTrue(tucked(env))
        env.observer.held = 'o1'                       # another grip: tuck again
        self.assertFalse(tucked(env))


if __name__ == '__main__':
    unittest.main()
