import unittest
import numpy as np

from pamm.placement_geometry import separated
from pamm.scene_placement import footprint_clear, surface_candidates


class ScenePlacementTest(unittest.TestCase):
    def test_large_objects_cannot_pass_on_centre_distance_alone(self):
        a = np.array([[0.0, 0.0], [0.30, 0.20]])
        b = np.array([[0.20, 0.10], [0.50, 0.30]])
        self.assertFalse(footprint_clear(a, [b], []))

    def test_gripper_clearance_applies_to_appliances(self):
        item = np.array([[0.0, 0.0], [0.10, 0.10]])
        appliance = np.array([[0.15, -0.1], [0.6, 0.6]])
        self.assertFalse(footprint_clear(item, [], [appliance], gap=0.08))
        self.assertTrue(footprint_clear(item, [], [appliance + [0.10, 0]], gap=0.08))

    def test_large_table_sampling_includes_each_edge(self):
        class Surface:
            def get_ext_sites(self, **kwargs):
                return np.array([[x, y, 0.9] for x in (-1, 1) for y in (-0.5, 0.5)])
        points = np.asarray(surface_candidates(Surface(), np.array([0.0, 0.0])))
        self.assertTrue(np.allclose(points.min(0), [-1, -0.5]))
        self.assertTrue(np.allclose(points.max(0), [1, 0.5]))
        self.assertTrue(any(np.allclose(p, [0, -0.5]) for p in points))


if __name__ == "__main__":
    unittest.main()


class PackingTest(unittest.TestCase):
    def test_backtracks_when_first_large_object_blocks_only_small_slot(self):
        from pamm.scene_placement import pack_supported
        boxes = {"large": [np.array([[.3, 0], [.7, .2]]), np.array([[.6, 0], [1., .2]])],
                 "small": [np.array([[.2, 0], [.4, .2]])]}

        def proposals(name, occupied):
            for box in boxes[name]:
                if all(separated(box, other, .1) for other in occupied):
                    yield box.mean(0), box, [], "surface"

        result, detail = pack_supported(["large", "small"], proposals, [])
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result["large"][1], boxes["large"][1])
        self.assertEqual(detail["branches"], 3)

    def test_stage_space_failure_can_move_unrelated_source_without_changing_homes(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from pamm.scene_placement import arrange_reachable_scene
        class Surface:
            def __init__(self, name, x, size):
                self.name, self.x, self.size = name, x, size
            def get_ext_sites(self, **kw):
                return np.array([[self.x,0.,1.],[self.x+self.size,1.,1.]])
        left, home, right = Surface('left',0,2), Surface('home',3,3), Surface('right',7,1)
        fixtures = {'a':left,'b':right,'c':right,'c_tray':home}
        specs = {n:dict(name=n,asset=n,zone=0 if n=='a' else 2,home_zone=1) for n in 'abc'}
        sim = SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(28),qvel=np.zeros(24)),forward=lambda:None)
        # Only left and right are usable sources; the large home surface remains forbidden.
        env = SimpleNamespace(sim=sim,_zone_surfaces=[('left',left),('home',home),('right',right)],
            _surfaces=[('left',left),('home',home),('right',right)],
            _spec={'initial_relations':[dict(objects=['a','c'],max_distance=.3)]},
            object_cfgs=[dict(name=n,placement={'fixture':f}) for n,f in fixtures.items()])
        addresses = {n:i*7 for i,n in enumerate(fixtures)}
        ctrl = SimpleNamespace(_semantic_specs=specs,_obj_qadr=lambda n:addresses[n.removesuffix('_main')])
        observed = []
        def arrange(*args):
            assignment = {c['name']:c['placement']['fixture'].name for c in env.object_cfgs}
            observed.append(assignment)
            return (False,dict(reason='no_layout_with_required_stage_space',object='c',
                               stage_space={'rejected':1})) if len(observed)==1 else (True,{})
        for physical_failure in (False, True):
            with self.subTest(physical_failure=physical_failure):
                observed.clear()
                for cfg in env.object_cfgs:
                    cfg['placement']['fixture'] = fixtures[cfg['name']]
                def diagnosed(*args):
                    ok, detail = arrange(*args)
                    if not ok and physical_failure:
                        # Earlier complete layouts lacked space, but the final
                        # failure is pickup. Move the failed block, not b.
                        detail['reason'] = 'approach_not_verified'
                    return ok, detail
                with patch('pamm.scene_placement._arrange_reachable_scene',side_effect=diagnosed), \
                     patch('pamm.preference_tables.affinity',side_effect=lambda a,b:set([a,b])=={'a','c'}):
                    passed, evidence = arrange_reachable_scene(env,ctrl,list(specs.values()),('F','C'),lambda xy:'left')
                self.assertTrue(passed)
                # On a pickup failure move the constrained a/c block together. On a stage-space
                # failure move the unrelated blocker b instead. No tidied item can start at home.
                expected = ({'a':'left','b':'right','c':'left','c_tray':'home'} if physical_failure else
                            {'a':'left','b':'left','c':'right','c_tray':'home'})
                self.assertEqual(observed[-1], expected)
                self.assertEqual(env._zone_surfaces[1],('home',home))


class PickLaneTest(unittest.TestCase):
    def test_spaced_neighbour_can_still_block_retraction(self):
        from pamm.scene_placement import clear_pick_lane
        item = np.array([[-.05, -.05], [.05, .05]])
        neighbour = np.array([[.20, -.05], [.30, .05]])
        self.assertTrue(footprint_clear(item, [neighbour], []))
        self.assertFalse(clear_pick_lane(np.array([0., 0.]), np.array([.5, 0.]), item, [neighbour]))
        self.assertTrue(clear_pick_lane(np.array([0., 0.]), np.array([0., -.5]), item, [neighbour]))
