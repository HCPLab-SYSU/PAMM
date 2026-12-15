import copy
import unittest
from pamm.admitted_pose import compatible


class AdmittedContractTest(unittest.TestCase):
    def test_full_pose_and_geometry_version_must_match(self):
        current = dict(schema='s',model='m',controller='c',settings='s',position=[1,2,3],quaternion=[1,0,0,0])
        self.assertTrue(compatible(current,current))
        for field in ('model','controller','settings'):
            self.assertFalse(compatible(dict(current,**{field:'changed'}),current))
        shifted = copy.deepcopy(current)
        shifted['position'][2] += .05
        self.assertFalse(compatible(shifted,current))
        self.assertFalse(compatible(dict(current,quaternion=[.7071,0,0,.7071]),current))
        self.assertTrue(compatible(dict(current,quaternion=[-1,0,0,0]),current))
        self.assertFalse(compatible(None,current))
