import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from pamm.live_planner import LivePlanner


class LivePlannerTest(unittest.TestCase):
    def setUp(self):
        support = patch('pamm.support_relations.prediction_context',
                        return_value=dict(support_at=lambda p: dict(support='counter', support_z=1.)))
        support.start()
        self.addCleanup(support.stop)

    def planner(self, target):
        specs = {n: dict(name=n, group=g, home="drawer", asset=n)
                 for n, g in (("a", "utensil"), ("b", "spice"), ("c", "utensil"))}
        ctrl = SimpleNamespace(obj_pos=lambda name: np.array([{"a_main": 0, "b_main": 1,
            "c_main": 2, "mobilebase0_base": 0}[name], 0., 1.]))
        names = ['a_main', 'b_main', 'c_main', 'mobilebase0_base']
        ctrl.env = SimpleNamespace(sim=SimpleNamespace(
            model=SimpleNamespace(body_name2id=names.index),
            data=SimpleNamespace(qpos=np.zeros(3),body_xquat=np.tile([1., 0., 0., 0.], (4, 1)))))
        planner = LivePlanner(ctrl, specs, {}, target)
        planner.home = lambda name: False
        planner.route = lambda name: dict(cost={"a": 8., "b": 2., "c": 4.}[name])
        # These scheduling tests model blocked geometry and bounded deferral.
        planner.stage_options = lambda *args: []
        return planner

    def test_legal_component_target_is_not_vetoed_by_nominal_offset(self):
        planner = self.planner('C')
        planner.stage_options = lambda name, *args: [dict(gain=.2, target=np.array([1.,0.,1.]))] if name == 'a' else []
        with patch('pamm.stage_semantics.component_gain', return_value=0.):
            self.assertEqual(planner.next_action(), ('stage', 'a'))
        evidence = planner.decisions[-1]['stage_candidate_evidence']['a']
        self.assertEqual(evidence['nominal_gain'], 0.)
        self.assertEqual(evidence['geometry_gain'], .2)

    def test_legal_stage_is_preferred_to_a_blocked_nominal_request(self):
        planner = self.planner('C')
        planner.stage_options = lambda name, *args: [dict(gain=.01)] if name == 'a' else []
        self.assertEqual(planner.next_action(), ('stage', 'a'))

    def test_e_recomputes_costs_after_each_action(self):
        planner = self.planner("G")
        self.assertEqual(planner.next_action(), ("place", "b"))
        planner.route = lambda name: dict(cost={"a": 1., "c": 5.}[name])
        self.assertEqual(planner.next_action(), ("place", "a"))
        self.assertEqual(planner.decisions[-1]["remaining"], ["a", "c"])

    def test_c_stages_only_real_category_relations(self):
        planner = self.planner("C")
        self.assertEqual(planner.next_action(), ("stage", "c"))

    def test_f_without_affinity_does_not_invent_stage(self):
        planner = self.planner("F")
        with patch("pamm.live_planner.affinity", return_value=False):
            self.assertEqual(planner.next_action(), ("place", "b"))

    def test_rejected_stage_is_bounded_and_does_not_label_source_as_staged(self):
        planner = self.planner("C")
        self.assertEqual(planner.next_action(), ("stage", "c"))
        self.assertEqual(planner.next_action(), ("stage", "a"))
        self.assertEqual(planner.next_action(), ("place", "b"))
        self.assertEqual(planner.next_action(), ("place", "c"))
        self.assertEqual(planner.next_action(), ("place", "a"))
        self.assertIsNone(planner.next_action())

    def test_only_executor_confirmed_stage_gets_regrasp_label(self):
        planner = self.planner("C")
        self.assertEqual(planner.next_action(), ("stage", "c"))
        planner.ctrl._staged_objects = {"c"}
        self.assertEqual(planner.next_action(), ("stage", "a"))
        self.assertEqual(planner.next_action(), ("place", "b"))
        self.assertEqual(planner.next_action(), ("place_from_stage", "c"))

    def test_infeasible_objects_are_reported_not_silently_selected(self):
        planner = self.planner("G")
        planner.route = lambda name: dict(cost=None, reason="no_route")
        self.assertIsNone(planner.next_action())
        self.assertEqual(planner.decisions[-1]["remaining"], ["a", "b", "c"])

    def test_deferred_stage_retries_after_unrelated_object_is_homed(self):
        planner = self.planner('C')
        homed = set()
        planner.home = lambda name: name in homed
        for expected in ('c', 'a'):
            self.assertEqual(planner.next_action(), ('stage', expected))
            planner.report_execution(dict(fail_mode='stage_no_safe_component_target'), 0)
        self.assertEqual(planner.next_action(), ('place', 'b'))
        homed.add('b')
        planner.report_execution(dict(pick_ok=True, inside=True), 120)
        for expected in ('c', 'a'):
            self.assertEqual(planner.next_action(), ('stage', expected))
            self.assertEqual(planner.decisions[-1]['attempt'], 2)
            planner.report_execution(dict(fail_mode='stage_no_safe_component_target'), 0)
        self.assertEqual(planner.next_action(), ('place', 'c'))
        self.assertEqual(planner.next_action(), ('place', 'a'))
        self.assertIsNone(planner.next_action())

    def test_recorded_wait_without_state_change_does_not_unlock_retry(self):
        planner = self.planner('C')
        for _ in range(2):
            planner.next_action()
            planner.report_execution(dict(fail_mode='stage_no_safe_component_target'), 0)
        self.assertEqual(planner.next_action(), ('place', 'b'))
        planner.report_execution(dict(fail_mode='pick_fail'), 100)
        self.assertEqual(planner.progress_epoch, 0)
        self.assertEqual(planner.next_action(), ('place', 'c'))

    def test_unexecuted_navigation_failure_waits_for_other_real_progress(self):
        planner = self.planner('G')
        homed = set()
        planner.home = lambda name: name in homed
        self.assertEqual(planner.next_action(), ('place', 'b'))
        first_id = planner.decisions[-1]['decision_id']
        planner.report_execution(dict(fail_mode='pick_route_unavailable'), 0)
        self.assertEqual(planner.next_action(), ('place', 'c'))
        homed.add('c')
        planner.report_execution(dict(pick_ok=True, inside=True), 100)
        self.assertEqual(planner.next_action(), ('place', 'b'))
        self.assertNotEqual(first_id, planner.decisions[-1]['decision_id'])
        self.assertEqual(planner.decisions[-1]['attempt'], 2)
        planner.report_execution(dict(fail_mode='pick_route_unavailable'), 0)
        self.assertIn('b', planner.placed_attempts)

    def test_real_grasp_failure_is_not_retried_as_an_unexecuted_request(self):
        planner = self.planner('G')
        self.assertEqual(planner.next_action(), ('place', 'b'))
        planner.report_execution(dict(fail_mode='pick_fail'), 80)
        self.assertIn('b', planner.placed_attempts)

    def test_unexecuted_unsafe_preparation_is_deferred(self):
        planner = self.planner('G')
        self.assertEqual(planner.next_action(), ('place', 'b'))
        planner.report_execution(dict(fail_mode='pick_preparation_unavailable'), 0)
        self.assertNotIn('b', planner.placed_attempts)
        self.assertEqual(planner.next_action(), ('place', 'c'))

    def test_recorded_rotation_unlocks_retry_but_quaternion_sign_does_not(self):
        planner = self.planner('C')
        before = planner.state_key()
        planner.ctrl.env.sim.data.body_xquat[:] *= -1
        self.assertEqual(before, planner.state_key())
        for _ in range(2):
            planner.next_action()
            planner.report_execution(dict(fail_mode='stage_no_safe_component_target'), 0)
        self.assertEqual(planner.next_action(), ('place', 'b'))
        planner.ctrl.env.sim.data.body_xquat[3] = [.7071, 0., 0., .7071]
        planner.report_execution(dict(fail_mode='pick_route_unavailable'), 30)
        self.assertEqual(planner.progress_epoch, 1)
        self.assertEqual(planner.next_action(), ('stage', 'c'))


class StageLoopTest(LivePlannerTest):
    def placed(self, target, positions, staged=()):
        planner = self.planner(target)
        planner.ctrl.obj_pos = lambda name: np.array([positions.get(name[:-5], 0.), 0., 1.]) if name != "mobilebase0_base" else np.zeros(3)
        planner.ctrl._staged_objects = set(staged)
        return planner

    def test_mate_staged_beside_is_not_answered_by_staging_back(self):
        # a was staged 0.26 m from c (just outside 0.25): do not plan c next to a.
        planner = self.placed("C", {"a": 1.74, "b": 5., "c": 2.}, staged={"a"})
        kind, name = planner.next_action()
        self.assertNotEqual((kind, name), ("stage", "c"))
        evidence = planner.decisions[-1]["stage_candidate_evidence"]["c"]
        self.assertEqual(evidence["reason"], "mate_already_staged_beside")
        self.assertAlmostEqual(evidence["mates"][0]["distance"], .26)

    def test_far_staged_mate_still_attracts(self):
        planner = self.placed("C", {"a": 0., "b": 5., "c": 2.}, staged={"a"})
        self.assertEqual(planner.next_action(), ("stage", "c"))

    def test_untargeted_stage_with_negligible_gain_is_not_requested(self):
        planner = self.planner("C")
        with patch("pamm.stage_semantics.component_gain", return_value=.004):
            self.assertEqual(planner.next_action(), ("place", "b"))
        evidence = planner.decisions[-1]["stage_candidate_evidence"]
        self.assertEqual({e["reason"] for e in evidence.values()}, {"negligible_gain_without_target"})


class InteractivePlannerTest(unittest.TestCase):
    setUp = LivePlannerTest.setUp
    planner = LivePlannerTest.planner

    def test_interactive_plans_again_an_object_that_left_home(self):
        from pamm.live_planner import InteractivePlanner, MAX_PLACE_ATTEMPTS
        base = self.planner('G')
        planner = InteractivePlanner(base.ctrl, base.specs, {}, 'G')
        planner.route, planner.stage_options = base.route, base.stage_options
        homed = set()
        planner.home = lambda name: name in homed
        self.assertEqual(planner.next_action(), ('place', 'b'))
        homed.add('b')
        self.assertEqual(planner.next_action(), ('place', 'c'))
        homed.add('c')
        self.assertEqual(planner.next_action(), ('place', 'a'))
        homed.update({'a'})
        self.assertIsNone(planner.next_action())                 # all home: done
        homed.discard('c')                                       # c was knocked out of its home
        self.assertEqual(planner.next_action(), ('place', 'c'))
        self.assertEqual(planner.decisions[-1]['attempt'], 2)
        for _ in range(MAX_PLACE_ATTEMPTS - 2):
            self.assertEqual(planner.next_action(), ('place', 'c'))
        self.assertIsNone(planner.next_action())                 # bounded

    def test_scripted_planner_does_not_plan_a_placed_object_again(self):
        planner = self.planner('G')
        for _ in range(3):
            planner.next_action()
        self.assertIsNone(planner.next_action())
