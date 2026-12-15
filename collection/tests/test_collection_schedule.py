import unittest
from pamm.collection_schedule import (LayoutTrials, EnvironmentTrials, AugmentationTrials,
                                         EnvironmentBudget, freeze_splits)


def passed(target):
    return dict(success=True, normal_behavior=True, posterior=target, ambiguous=False)


class BudgetTest(unittest.TestCase):
    def test_e_failure_stops_layout_and_three_stop_environment(self):
        env = EnvironmentTrials()
        for _ in range(3):
            layout = env.add_layout()
            for i in range(3):
                layout.record("G", i, dict(success=False))
            self.assertIsNone(layout.next_trial())
        self.assertEqual(env.stop_reason(), "first_three_layouts_failed_G")
        with self.assertRaises(ValueError):
            env.add_layout()

    def test_two_of_three_and_pairs(self):
        layout = LayoutTrials()
        while layout.next_trial():
            target, i = layout.next_trial()
            layout.record(target, i, passed(target) if i < 2 else dict(success=False))
        self.assertEqual(len(layout.pairs()), 6)
        self.assertTrue(layout.may_augment())
        with self.assertRaises(ValueError):
            layout.record("G", 0, passed("G"))

    def test_changed_posterior_does_not_fill_augmentation_quota(self):
        trials = AugmentationTrials("F")
        for _ in range(12):
            self.assertEqual(trials.record("object", passed("C")), "C")
        self.assertEqual(trials.remaining("object"), (4, 0))
        with self.assertRaises(ValueError):
            trials.record("object", passed("F"))

    def test_candidate_budget_includes_reused_environments(self):
        budget = EnvironmentBudget(5)
        for i in range(60):
            budget.admit_candidate(i)
        self.assertTrue(budget.done())
        with self.assertRaises(ValueError):
            budget.admit_candidate(60)

    def test_global_test_rooms_never_leak_across_difficulties(self):
        splits = freeze_splits({4: list(range(25)), 5: list(range(10, 25)), 6: list(range(20, 30))})
        test = set().union(*(set(s["test"] + s["test_reserve"]) for s in splits.values()))
        for split in splits.values():
            self.assertEqual(len(split["test"]), 5)
            self.assertFalse(set(split["train"]) & test)
        self.assertEqual(freeze_splits({4: [1, 2, 3, 4]})[4]["status"], "suspended_fewer_than_five")
