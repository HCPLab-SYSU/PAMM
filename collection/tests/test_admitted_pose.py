from types import SimpleNamespace
import unittest
import numpy as np
from pamm.navigation_cost import merge_recorded_held_pose


class AdmittedPoseTest(unittest.TestCase):
    def test_restored_identity_uses_loaded_xml_and_live_physics(self):
        from pamm.admitted_pose import model_identity
        fields = ('jnt_type','jnt_qposadr','jnt_range','body_mass','geom_size',
                  'geom_contype','geom_conaffinity')
        model = SimpleNamespace(**{name:np.array([1.]) for name in fields})
        env = SimpleNamespace(sim=SimpleNamespace(model=model),
                              model=SimpleNamespace(get_xml=lambda:'admitted XML'))
        ctrl = SimpleNamespace(env=env)
        admitted = model_identity(ctrl)
        # Reconstructing a native model does not replace the Python XML tree.
        loaded = SimpleNamespace(**{name:getattr(model,name).copy() for name in fields})
        env.sim.model = loaded
        env.model.get_xml = lambda:'newly sampled, unrelated XML'
        env._mm_loaded_model_source = (loaded, 'admitted XML')
        self.assertEqual(model_identity(ctrl), admitted)
        # A different live model must not inherit the loaded source association.
        env.sim.model = model
        self.assertNotEqual(model_identity(ctrl), admitted)

    def test_restored_source_does_not_hide_physics_change(self):
        from pamm.admitted_pose import model_identity
        fields = ('jnt_type','jnt_qposadr','jnt_range','body_mass','geom_size',
                  'geom_contype','geom_conaffinity')
        model = SimpleNamespace(**{name:np.array([1.]) for name in fields})
        env = SimpleNamespace(sim=SimpleNamespace(model=model),
                              model=SimpleNamespace(get_xml=lambda:'XML'))
        ctrl = SimpleNamespace(env=env)
        original = model_identity(ctrl)
        changed = SimpleNamespace(**{name:getattr(model,name).copy() for name in fields})
        changed.geom_size *= 2
        env.sim.model = changed
        env._mm_loaded_model_source = (changed, 'XML')
        self.assertNotEqual(model_identity(ctrl), original)

    def test_pose_reuse_preserves_live_drawers_and_other_objects(self):
        names = ["robot0_joint1", "drawer_slide", "o0_joint", "o1_joint"]
        model = SimpleNamespace(njnt=4, joint_id2name=lambda j: names[j],
            jnt_qposadr=np.array([0, 1, 2, 9]), jnt_type=np.array([3, 2, 0, 0]))
        live = np.arange(16, dtype=float)
        ctrl = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(model=model,
            data=SimpleNamespace(qpos=live))), _obj_qadr=lambda _: 2)
        recorded = live+100
        merged = merge_recorded_held_pose(ctrl, "o0_main", recorded)
        self.assertEqual(merged[0], recorded[0])
        self.assertEqual(merged[1], live[1])
        np.testing.assert_array_equal(merged[2:9], recorded[2:9])
        np.testing.assert_array_equal(merged[9:], live[9:])
        np.testing.assert_array_equal(live, np.arange(16))
