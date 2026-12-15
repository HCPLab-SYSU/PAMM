import unittest
from types import SimpleNamespace
import numpy as np

from pamm.source_surface_assignment import assign_sources, pack_surface, GAP
from pamm.placement_geometry import separated


class SourceSurfaceAssignmentTest(unittest.TestCase):
    @staticmethod
    def surface(name, size, xy=(0, 0), rotation=0):
        fixture = SimpleNamespace(name=name, pos=np.array([*xy, .9]), rot=rotation)
        c, sn = np.cos(rotation), np.sin(rotation)
        transform = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
        local = np.array([[-size[0]/2,-size[1]/2,0], [size[0]/2,-size[1]/2,0],
                          [-size[0]/2,size[1]/2,0], [-size[0]/2,-size[1]/2,-.1]])
        fixture.get_ext_sites = lambda **kwargs: local @ transform.T + fixture.pos
        return dict(name=name, area=float(np.prod(size)), fixture=fixture,
                    regions={'top': dict(size=size, offset=[0, 0, 0])})

    @staticmethod
    def block(zone, original, names=('a', 'b', 'c'), forbidden=()):
        return dict(zone=zone, original=original, forbidden=set(forbidden),
                    items=[dict(name=n, size=np.array([.12, .12, .15])) for n in names])

    @staticmethod
    def pack(surface, block):
        return pack_surface(surface['fixture'], surface['regions'], block['items'])

    def test_narrow_original_reassigned_as_whole_group_with_same_margins(self):
        narrow = self.surface('narrow', [.12, 1.2])
        wide = self.surface('wide', [.9, .6])
        block = self.block(0, 'narrow')
        result, report = assign_sources([block], [narrow, wide], self.pack)
        self.assertEqual(result[0]['fixture'], 'wide')
        boxes = [p['box'] for p in result[0]['packing'].values()]
        self.assertEqual(len(boxes), 3)
        self.assertTrue(all(separated(a, b, GAP) for i, a in enumerate(boxes) for b in boxes[i+1:]))
        rejected = next(row for row in report['candidates'] if row['fixture'] == 'narrow')
        self.assertEqual(rejected['objects']['a']['too_small'], 1)

    def test_two_dimensional_support_can_fit_when_one_dimensional_sum_does_not(self):
        s = self.surface('square', [.60, .60])
        b = self.block(0, 'square')
        # Old gate: 3 diagonals + two 12 cm gaps + 3 cm exceeds .60 m.
        self.assertGreater(3*np.linalg.norm([.12, .12])+.24+.03, .60)
        result, report = self.pack(s, b)
        self.assertIsNotNone(result)
        self.assertEqual(report['reason'], 'available')

    def test_original_feasible_mapping_is_preferred_and_deterministic(self):
        old = self.surface('old', [.8, .6])
        larger = self.surface('large', [2., 1.])
        block = self.block(0, 'old')
        a, _ = assign_sources([block], [larger, old], self.pack)
        b, _ = assign_sources([block], [old, larger], self.pack)
        self.assertEqual(a[0]['fixture'], 'old')
        self.assertEqual(b[0]['fixture'], 'old')
        for name in a[0]['packing']:
            np.testing.assert_array_equal(a[0]['packing'][name]['box'], b[0]['packing'][name]['box'])

    def test_home_forbidden_and_different_zones_cannot_silently_collapse(self):
        surfaces = [self.surface('home', [2, 1]), self.surface('source', [.9, .6])]
        blocks = [self.block(i, 'missing', names=(f'o{i}',), forbidden=('home',)) for i in range(2)]
        result, report = assign_sources(blocks, surfaces, self.pack)
        self.assertIsNone(result)
        self.assertEqual(report['reason'], 'no_source_assignment_found')
        self.assertEqual(sum(r['reason'] == 'own_home_surface' for r in report['candidates']), 2)
        self.assertEqual(blocks[0]['forbidden'], {'home'})

    def test_obstacles_and_reserved_tray_envelope_are_not_ignored(self):
        s = self.surface('counter', [.8, .6])
        item = self.block(0, 'counter', ('a',))['items']
        # Broad overhead appliance leaves no legal wrist/object envelope.
        obstacle = np.array([[-.4, -.3, .91], [.4, .3, 1.3]])
        self.assertIsNone(pack_surface(s['fixture'], s['regions'], item, obstacles=[obstacle])[0])
        occupied = np.array([[-.4, -.3], [.4, .3]])
        self.assertIsNone(pack_surface(s['fixture'], s['regions'], item, occupied=[occupied])[0])

    def test_rotated_surface_uses_world_envelope_and_actual_reset_regions(self):
        s = self.surface('rotated', [.7, .5], xy=(2, 3), rotation=np.pi/2)
        item = self.block(0, 'rotated', ('a',))['items']
        result, _ = self.pack(s, dict(items=item))
        box = result['a']['box']
        self.assertTrue(np.all(box[0] >= np.array([2-.25, 3-.35])+.015-1e-9))
        self.assertTrue(np.all(box[1] <= np.array([2+.25, 3+.35])-.015+1e-9))

    def test_reset_region_bigger_than_exterior_does_not_allow_overhang(self):
        s = self.surface('counter', [.6, .5])
        s['regions']['top']['size'] = [.8, .7]
        result, report = self.pack(s, self.block(0, 'counter', ('a',)))
        self.assertIsNotNone(result)
        self.assertGreater(report['objects']['a']['unsupported'], 0)
        box = result['a']['box']
        self.assertTrue(np.all(box[0] >= [-.285, -.235]))
        self.assertTrue(np.all(box[1] <= [.285, .235]))

    def test_offset_model_origin_requires_larger_envelope_than_size(self):
        s = self.surface('counter', [.45, .45])
        b = self.block(0, 'counter', ('a',))
        self.assertIsNotNone(self.pack(s, b)[0])
        b['items'][0]['horizontal_radius'] = .3
        result, report = self.pack(s, b)
        self.assertIsNone(result)
        self.assertGreater(report['objects']['a']['envelope_width'], .6)

    def test_recorded_shell_bypasses_new_admission_but_fresh_generation_does_not(self):
        import ast
        import os
        from pathlib import Path
        tree = ast.parse((Path(__file__).parents[1]/'pamm/envs/preference_tidy.py').read_text())
        task = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PreferenceTidy')
        method = next(n for n in task.body if isinstance(n,ast.FunctionDef) and n.name=='_create_objects')
        # Exercise the actual adapter method without importing MuJoCo assets.
        module = ast.Module(body=[ast.ClassDef(name='Probe',bases=[ast.Name(id='FakeKitchen',ctx=ast.Load())],
                            keywords=[],body=[method],decorator_list=[])],type_ignores=[])
        class FakeKitchen:
            def _create_objects(self):
                self.native_created=True
            def _assign_source_surfaces(self):
                self.assigned=True
        scope={'FakeKitchen':FakeKitchen,'np':np,'os':os}
        exec(compile(ast.fix_missing_locations(module),'<admission_adapter>','exec'),scope)
        for spec,meta,expected in (({}, {}, True), ({'_replay_drawer':'drawer'}, {}, False),
                                   ({}, {'object_cfgs':[]}, False)):
            env=scope['Probe']();env._spec=spec;env._ep_meta=meta
            env._create_objects()
            self.assertTrue(env.native_created)
            self.assertEqual(getattr(env,'assigned',False),expected)

    def test_budgets_do_not_claim_physical_impossibility(self):
        s = self.surface('wide', [2, 1])
        block = self.block(0, 'wide')
        packed, report = pack_surface(s['fixture'], s['regions'], block['items'], max_nodes=1)
        self.assertIsNone(packed)
        self.assertEqual(report['reason'], 'packing_budget')
        selected, report = assign_sources([block], [s], self.pack, max_nodes=0)
        self.assertIsNone(selected)
        self.assertEqual(report['reason'], 'mapping_budget')


if __name__ == '__main__':
    unittest.main()
