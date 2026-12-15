import unittest
from pamm.runtime import freeze_execution, validate_execution


class ExecutionFreezeTest(unittest.TestCase):
    def test_changed_code_rejected_before_physics(self):
        evidence = dict(commit="abc", files_sha256={"collector": "one"})
        request = freeze_execution(dict(phase="screening"), evidence)
        validate_execution(request, evidence)
        with self.assertRaises(ValueError):
            validate_execution(request, dict(commit="abc", files_sha256={"collector": "two"}))

    def test_unfrozen_and_disallowed_queued_jobs_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_execution(dict(phase="screening"))
        with self.assertRaises(ValueError):
            validate_execution(dict(phase="full", execution={}))

    def test_behavior_overrides_are_frozen_but_gpu_assignment_is_not(self):
        evidence = dict(commit="abc", files_sha256={}, environment={"PAMM_TRAY_VARIANT": "Tray001",
                        "CUDA_VISIBLE_DEVICES": "0"})
        request = freeze_execution(dict(phase="screening"), evidence)
        evidence["environment"]["CUDA_VISIBLE_DEVICES"] = "1"
        evidence["environment"]["PAMM_COLLISION_NAV"] = "1"
        validate_execution(request, evidence)
        evidence["environment"]["PAMM_TRAY_VARIANT"] = "Tray011"
        with self.assertRaises(ValueError):
            validate_execution(request, evidence)
