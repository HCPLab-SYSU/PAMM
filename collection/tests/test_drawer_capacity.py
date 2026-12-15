import unittest
from types import SimpleNamespace
import numpy as np
from pamm.drawer_pick import select_top_drawer
from pamm.capacity_packing import pack_rectangles
from pamm.placement_geometry import separated


class Drawer:
    def __init__(self, name, size, height=.78):
        self.name, self.pos = name, [0, 0, height]
        self.get_reset_regions = lambda: {'int': dict(size=size)}


class DrawerCapacityTest(unittest.TestCase):
    def test_area_before_width_and_skip_inoperable_largest(self):
        fixtures = {f.name:f for f in [Drawer('largest', [.9,.8]), Drawer('wide', [.8,.3]),
                                     Drawer('deep', [.5,.6]), Drawer('low', [2,2], .4)]}
        selected, report = select_top_drawer(fixtures, eligible=lambda f:f.name!='largest')
        self.assertEqual(selected.name, 'deep')
        self.assertEqual(report['ranked'], ['deep', 'wide'])

    def test_width_then_name_tiebreak(self):
        fixtures = {f.name:f for f in [Drawer('c', [.4,.5]), Drawer('b', [.5,.4]), Drawer('a', [.5,.4])]}
        self.assertEqual(select_top_drawer(fixtures, eligible=lambda f:True)[0].name, 'a')

    def test_joint_fit_avoids_middle_that_blocks_second_item(self):
        items = [dict(name=name, half=[.09,.09],low=[.10,.10],high=[.34,.10]) for name in ('a','b')]
        selected, report = pack_rectangles(items)
        self.assertIsNotNone(selected)
        boxes = [np.array([p-.09,p+.09]) for p in selected.values()]
        self.assertTrue(separated(*boxes,.025))

    def test_one_fits_but_two_do_not_and_real_occupant_blocks(self):
        item = dict(name='a',half=[.1,.1],low=[.1,.1],high=[.2,.2])
        self.assertIsNotNone(pack_rectangles([item])[0])
        self.assertIsNone(pack_rectangles([item,dict(item,name='b')])[0])
        self.assertIsNone(pack_rectangles([item],[np.array([[.05,.05],[.25,.25]])])[0])


if __name__ == '__main__':
    unittest.main()
