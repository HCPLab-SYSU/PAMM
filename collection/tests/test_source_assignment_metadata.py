import copy
import unittest
from types import SimpleNamespace
import numpy as np

from pamm.source_assignment_metadata import record_resolved_assignments
from pamm.initial_state import identity


class SourceAssignmentMetadataTest(unittest.TestCase):
    def setup_fixture(self):
        data = SimpleNamespace(body_xpos=np.array([[1., 2., .9]]),
                               body_xquat=np.array([[1., 0., 0., 0.]]), time=.25)
        for key in ('qpos','qvel','act','ctrl','mocap_pos','mocap_quat',
                    'qacc_warmstart','qfrc_applied','xfrc_applied'):
            setattr(data,key,np.array([.1,.2]))
        env = SimpleNamespace(obj_body_id={'o0':0},
            object_cfgs=[dict(name='o0',placement={'fixture':SimpleNamespace(name='new_source')})],
            sim=SimpleNamespace(data=data,model=SimpleNamespace(njnt=1,joint_id2name=lambda i:'joint')))
        ctrl=SimpleNamespace(scene_admission={'zone_rebindings':[dict(zone=0,original='old',fixture='new_source')]})
        bootstrap=dict(policy='source_zone_supported_packing/1',assignments=[dict(object='o0',fixture='old')])
        assets=dict(variants={'o0':'exact/model.xml'},source_surface_assignment=bootstrap)
        return env,ctrl,assets

    def test_bootstrap_preserved_final_source_records_actual_pose_and_rebinding(self):
        env,ctrl,assets=self.setup_fixture()
        original=copy.deepcopy(assets['source_surface_assignment'])
        snapshot=record_resolved_assignments(env,ctrl,[{'name':'o0'}],assets,lambda xy:'new_source')
        self.assertEqual(assets['source_surface_assignment']['assignments'],original['assignments'])
        self.assertEqual(assets['source_surface_assignment']['role'],'bootstrap_before_physical_admission')
        self.assertEqual(snapshot['objects'][0]['fixture'],'new_source')
        self.assertEqual(snapshot['objects'][0]['position'],[1.,2.,.9])
        self.assertEqual(snapshot['rebindings']['zone_rebindings'][0]['original'],'old')
        ctrl.scene_admission['zone_rebindings'].clear()
        env.sim.data.body_xpos[0,0]=99
        self.assertEqual(snapshot['objects'][0]['position'],[1.,2.,.9])
        self.assertEqual(len(snapshot['rebindings']['zone_rebindings']),1)

    def test_post_augmentation_neighbour_support_is_not_hidden_by_old_config(self):
        env,ctrl,assets=self.setup_fixture()
        env.object_cfgs[0]['placement']['fixture']='new_source'
        env.sim.data.body_xpos[0]=[1.12,2.05,.9]
        snapshot=record_resolved_assignments(env,ctrl,[{'name':'o0'}],assets,lambda xy:'neighbour')
        row=snapshot['objects'][0]
        self.assertEqual(row['fixture'],'neighbour')
        self.assertEqual(row['configured_fixture'],'new_source')
        self.assertFalse(row['configured_matches_resolved'])
        self.assertEqual(row['position'],[1.12,2.05,.9])

    def test_additive_evidence_does_not_change_physics_or_initial_fingerprint(self):
        env,ctrl,assets=self.setup_fixture()
        env.rng=np.random.default_rng(9123)
        rng_before=copy.deepcopy(env.rng.bit_generator.state)
        global_rng_before=np.random.get_state()
        ctx=dict(env=env,ctrl=ctrl,assets_used=assets)
        before=identity(ctx,'room')
        native_before=copy.deepcopy(vars(env.sim.data))
        record_resolved_assignments(env,ctrl,[{'name':'o0'}],assets,lambda xy:'new_source')
        self.assertEqual(identity(ctx,'room'),before)
        for key,value in native_before.items():
            np.testing.assert_array_equal(getattr(env.sim.data,key),value)
        self.assertEqual(env.rng.bit_generator.state,rng_before)
        for before_value,after_value in zip(global_rng_before,np.random.get_state()):
            np.testing.assert_array_equal(before_value,after_value)

    def test_unresolved_support_without_assignment_metadata(self):
        env,ctrl,assets=self.setup_fixture()
        del assets['source_surface_assignment']
        del ctrl.scene_admission
        snapshot=record_resolved_assignments(env,ctrl,[{'name':'o0'}],assets,lambda xy:None)
        self.assertIsNone(snapshot['objects'][0]['fixture'])
        self.assertFalse(snapshot['objects'][0]['configured_matches_resolved'])
        self.assertEqual(snapshot['rebindings']['zone_rebindings'],[])
        self.assertNotIn('source_surface_assignment',assets)


if __name__=='__main__':
    unittest.main()
