import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, relative_path):
    specification = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


class ReleaseTests(unittest.TestCase):
    def test_deployment_dimensions_and_fields(self):
        contract = load_module("deployment_contract", "real_robot/scripts/deployment_contract.py")
        states = {
            "left_arm": {"qpos": list(range(7))},
            "left_ee": {"qpos": [1.2]},
            "torso": {"height": 0.7},
            "chassis": {"qvel": [0.1, -0.2]},
        }
        pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        observation = contract.observation(states, pixels, pixels)
        self.assertEqual(observation["state"].shape, (11,))
        self.assertEqual(observation["state"].dtype, np.float32)
        self.assertNotIn("color_1", observation)
        commands = contract.command_fields(np.arange(10))
        self.assertEqual(set(commands), {"left_arm", "left_ee", "chassis"})
        self.assertEqual(commands["chassis"]["qvel"], [8.0, 9.0])
        with self.assertRaises(ValueError):
            contract.command_fields(np.zeros(11))
        with self.assertRaises(ValueError):
            contract.observation(states, pixels.astype(float), pixels)

    def test_real_robot_normalization_preserves_rare_controls(self):
        safeguards = load_module("normalization_safeguards", "real_robot/scripts/normalization_safeguards.py")
        import json

        with tempfile.TemporaryDirectory() as directory:
            safeguards.ROOT = Path(directory)
            (safeguards.ROOT / "manifests").mkdir()
            for preference in ("G", "C", "F", "S"):
                path = safeguards.ROOT / "assets" / f"pi05_real_{preference}" / "real_robot" / preference
                path.mkdir(parents=True)
                stats = {"q01": [0.0, 1.0], "q99": [0.0, 1.0], "min": [-0.1, 1.0], "max": [0.2, 1.0]}
                (path / "norm_stats.json").write_text(json.dumps({"norm_stats": {"actions": stats}}))
            report = safeguards.apply()
            self.assertEqual(report["G"][0]["dimension"], 0)
            stats = json.loads((safeguards.ROOT / "assets/pi05_real_G/real_robot/G/norm_stats.json").read_text())
            self.assertEqual(stats["norm_stats"]["actions"]["q01"], [-0.1, 1.0])
            self.assertEqual(stats["norm_stats"]["actions"]["q99"], [0.2, 1.0])

if __name__ == "__main__":
    unittest.main()
