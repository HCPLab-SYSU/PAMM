"""Regression for visual bounding boxes extending beyond actual collision bodies."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from pamm.motion_primitives import _obj_in_container_geometry, inside_margins, _obj_footprint_half


class HomeOutlineTest(unittest.TestCase):
    def test_same_collision_projection_drives_home_diagnostics_and_capacity(self):
        # A tapered object can fit although its rotated visual box does not.
        points=np.array([[-.13,-.12,-.05],[.13,-.02,-.05],[.04,.12,.2]])
        region=(np.zeros(3),np.array([.15,.25,.06]),np.eye(3))
        with patch('pamm.motion_primitives.live_regions',return_value=[region]), \
             patch('pamm.tray_geometry.collision_points',return_value=points):
            self.assertTrue(_obj_in_container_geometry(SimpleNamespace(), 'o0', None))
            self.assertEqual(inside_margins(None,'o0',None)['dx'], -.04)
            np.testing.assert_allclose(_obj_footprint_half(None,'o0_main',[1,0],[0,1]), [.13,.12])
        with patch('pamm.motion_primitives.live_regions',return_value=[region]), \
             patch('pamm.tray_geometry.collision_points',return_value=points+[.10,0,0]):
            self.assertFalse(_obj_in_container_geometry(None,'o0',None))

    def test_missing_outline_cannot_count_as_success(self):
        with patch('pamm.motion_primitives.live_regions',return_value=[None]), \
             patch('pamm.tray_geometry.collision_points',side_effect=ValueError('missing')):
            self.assertIsNone(_obj_in_container_geometry(None,'o0',None))

    def test_rotated_box_vertices_are_not_world_axis_bounds(self):
        from pamm.tray_geometry import collision_points
        angle=np.pi/4
        rotation=np.array([[np.cos(angle),-np.sin(angle),0],
                           [np.sin(angle),np.cos(angle),0],[0,0,1]])
        size=np.array([.15,.04,.02])
        model=SimpleNamespace(ngeom=1,geom_id2name=lambda g:'o0_collision',
            geom_contype=[1],geom_conaffinity=[1],geom_type=[6],geom_size=[size])
        data=SimpleNamespace(geom_xmat=[rotation.reshape(9)],geom_xpos=[np.zeros(3)])
        env=SimpleNamespace(sim=SimpleNamespace(model=model,data=data))
        local=collision_points(env,'o0')@rotation
        np.testing.assert_allclose(np.abs(local).max(0),size,atol=1e-12)
