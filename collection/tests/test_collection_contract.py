import unittest
from types import SimpleNamespace

from pamm.collection_contract import tidy_objects, assert_spawned, SceneSeeds, object_seed_for


def episode(n):
    return {"objects": [{"name": f"o{i}", "group": "utensil", "home": "drawer"}
                        for i in range(n)]}


class CollectionContractTest(unittest.TestCase):
    def test_no_truncation_or_underfill(self):
        for n in (4, 5, 6):
            self.assertEqual(len(tidy_objects(episode(n), n)), n)
            for actual in (n - 1, n + 1):
                with self.assertRaisesRegex(ValueError, "exactly"):
                    tidy_objects(episode(actual), n)

    def test_background_not_counted_and_missing_spawn_rejected(self):
        ep = episode(4)
        ep["objects"].append(dict(name="background", is_distractor=True))
        tidy = tidy_objects(ep)
        env = SimpleNamespace(objects={"o0": None}, object_cfgs=[{"name": "o0"}])
        with self.assertRaisesRegex(ValueError, "Missing spawned"):
            assert_spawned(tidy, env)

    def test_food_home_cannot_fall_back(self):
        ep = episode(4)
        ep["objects"][0].update(group="food", home="sink")
        with self.assertRaisesRegex(ValueError, "tray"):
            tidy_objects(ep)

    def test_count_and_unique_names(self):
        for n in (3, 7, True, 4.0):
            with self.assertRaises(ValueError):
                tidy_objects(episode(4), n)
        ep = episode(4)
        ep["objects"][1]["name"] = "o0"
        with self.assertRaisesRegex(ValueError, "unique"):
            tidy_objects(ep)

    def test_difficulty_object_seed_ranges_disjoint(self):
        ranges = [{object_seed_for(n, i) for i in (0, 1, 99_999_999)} for n in (4, 5, 6)]
        self.assertEqual(len(set.union(*ranges)), 9)
        with self.assertRaises(ValueError):
            object_seed_for(4, 100_000_000)

    def test_streams_do_not_consume_each_other(self):
        seeds = SceneSeeds(1, 2, 3, 4)
        obj = seeds.rng("object_seed").integers(0, 100000, size=10).tolist()
        seeds.rng("robot_aug_seed").random(1000)
        self.assertEqual(obj, seeds.rng("object_seed").integers(0, 100000, size=10).tolist())

    def test_manual_collection_seed_must_belong_to_its_difficulty(self):
        from pamm.collection_contract import validate_object_seed
        for n in (4, 5, 6):
            validate_object_seed(n, object_seed_for(n, 17))
            with self.assertRaises(ValueError):
                validate_object_seed(n, object_seed_for(5 if n == 4 else 4, 17))
