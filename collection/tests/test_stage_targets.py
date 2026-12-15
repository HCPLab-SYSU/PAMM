import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from pamm.stage_preflight import stage_targets


class StageTargetsTest(unittest.TestCase):
    def setUp(self):
        barriers = patch('pamm.support_relations.annotate_barriers')
        barriers.start()
        self.addCleanup(barriers.stop)

    def test_narrow_band_retains_nearby_alternative_without_extra_budget(self):
        fixture = SimpleNamespace(get_ext_sites=lambda **kw:np.array([[0.,0.,1.],[3.,1.,1.]]))
        positions = {'a':np.array([0.,0.,1.1]),'b':np.array([2.,0.,1.1])}
        env=SimpleNamespace(objects=positions,fixtures={'counter':fixture})
        ctrl=SimpleNamespace(env=env,obj_pos=lambda n:positions[n.removesuffix('_main')],
                             _obj_z_abs=lambda n:(1.,1.2))
        specs={n:dict(name=n,group='utensil',home='drawer',asset=n) for n in positions}
        rows=[(np.array([x,0.]),np.array([[x-.02,-.02],[x+.02,.02]]),
               [np.array([x,-.5])],'counter') for x in (1.78,1.81)]
        sampler=SimpleNamespace(proposals=lambda *args,**kwargs:iter(rows),diagnostics={})
        with patch('pamm.scene_placement.LayoutSampler',return_value=sampler), \
             patch('pamm.placement_geometry.object_bounds',return_value=np.array([[1.98,-.02],[2.02,.02]])), \
             patch('pamm.scene_placement.clear_pick_lane',return_value=True):
            targets=stage_targets(ctrl,specs,'C','a',['b'],positions,{},lambda p:'counter',limit=3)
            limited=stage_targets(ctrl,specs,'C','a',['b'],positions,{},lambda p:'counter',limit=1)
        self.assertEqual(len(targets),2)
        self.assertEqual(len(limited),1)
        self.assertAlmostEqual(np.linalg.norm(targets[0]['target']-targets[1]['target']),.03)

    def test_joint_packing_uses_planned_occupancy_without_moving_live_objects(self):
        fixture = SimpleNamespace(get_ext_sites=lambda **kw: np.array([[0.,0.,1.],[3.,1.,1.]]))
        live = {'a': np.array([0.,0.,1.1]), 'b': np.array([.5,0.,1.1])}
        planned = {**live, 'b': np.array([2.,0.,1.1])}
        env = SimpleNamespace(objects=live, fixtures={'counter': fixture})
        ctrl = SimpleNamespace(env=env, obj_pos=lambda n: live[n.removesuffix('_main')],
                               _obj_z_abs=lambda n: (1.,1.2))
        specs = {n:dict(name=n, group='utensil', home='drawer', asset=n) for n in live}
        bounds = {n: np.array([[-.02,-.02],[.02,.02]])+p[:2] for n,p in planned.items()}
        captured = {}
        def proposals(name, occupied, **kwargs):
            captured.update(occupied=occupied, **kwargs)
            yield np.array([1.8,0.]), np.array([[1.78,-.02],[1.82,.02]]), [np.array([1.8,-.5])], 'counter'
        sampler = SimpleNamespace(proposals=proposals, diagnostics={})
        with patch('pamm.scene_placement.clear_pick_lane',return_value=True):
            targets = stage_targets(ctrl,specs,'C','a',['b'],planned,{},lambda p:'counter',
                                    bounds_by_name=bounds, sampler=sampler)
        self.assertTrue(targets)
        np.testing.assert_array_equal(captured['occupied'][0],bounds['b'])
        np.testing.assert_array_equal(captured['nearby'][0]['position'],planned['b'])
        np.testing.assert_array_equal(live['b'],[.5,0.,1.1])

    def test_target_surface_height_and_component_gain_precede_travel(self):
        fixture = SimpleNamespace(get_ext_sites=lambda **kw: np.array([[0.,0.,1.2],[3.,1.,1.2]]))
        positions = {'a': np.array([0.,0.,1.]), 'b': np.array([2.,0.,1.3])}
        env = SimpleNamespace(objects=positions,fixtures={'counter':fixture})
        ctrl = SimpleNamespace(env=env,obj_pos=lambda n: positions[n.removesuffix('_main')],
                               _obj_z_abs=lambda n: (.9,1.1))
        specs = {n: dict(name=n,group='utensil',home='drawer',asset=n) for n in positions}
        proposals = [(np.array([x,0.]),np.array([[x-.02,-.02],[x+.02,.02]]),
                      [np.array([x,-.5])],'counter') for x in (1.,1.5,1.8)]
        sampler = SimpleNamespace(proposals=lambda *args, **kwargs: iter(proposals), diagnostics={})
        with patch('pamm.scene_placement.LayoutSampler',return_value=sampler), \
             patch('pamm.placement_geometry.object_bounds',return_value=np.array([[1.98,-.02],[2.02,.02]])), \
             patch('pamm.scene_placement.clear_pick_lane',return_value=True):
            targets = stage_targets(ctrl,specs,'C','a',['b'],positions,{},lambda p:'counter',limit=2)
        np.testing.assert_allclose(targets[0]['target'],[1.8,0.,1.3])
        self.assertGreater(targets[0]['gain'],targets[1]['gain'])
        self.assertGreater(targets[0]['travel'],targets[1]['travel'])
        self.assertEqual(len(targets),2)
        np.testing.assert_array_equal(positions['a'],[0.,0.,1.])
        with patch('pamm.scene_placement.LayoutSampler',return_value=sampler), \
             patch('pamm.placement_geometry.object_bounds',return_value=np.array([[1.98,-.02],[2.02,.02]])), \
             patch('pamm.scene_placement.clear_pick_lane',return_value=False):
            self.assertEqual(stage_targets(ctrl,specs,'C','a',['b'],positions,{},lambda p:'counter'),[])
