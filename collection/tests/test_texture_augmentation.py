import unittest
from types import SimpleNamespace
import numpy as np
from pamm.texture_augmentation import material_group,texture_indices,non_texture_digest,validate_review
from pamm.collection_contract import manifest_digest

class TextureAugmentationTest(unittest.TestCase):
    def test_paired_targets_share_two_distinct_texture_conditions(self):
        self.assertEqual(texture_indices('initial'),texture_indices('initial'))
        self.assertEqual(len(set(texture_indices('initial'))),2)
        self.assertNotEqual(texture_indices('initial'),texture_indices('different'))

    def test_protected_object_and_robot_materials(self):
        for name in ['robot0_link_floor','o3_cab','c_tray_bottom','stack_door_handle','wall_backing']:
            self.assertIsNone(material_group(name))
        self.assertEqual(material_group('counter_1_counter_top'),'counter')
        self.assertEqual(material_group('stack_1_door'),'cabinet')

    def test_model_digest_excludes_only_texture_pixels(self):
        model=SimpleNamespace(tex_rgb=np.zeros(8,dtype=np.uint8),geom_pos=np.zeros((2,3)),mat_rgba=np.ones((2,4)))
        original=non_texture_digest(model);model.tex_rgb[:]=5
        self.assertEqual(original,non_texture_digest(model))
        model.geom_pos[0,0]=.01
        self.assertNotEqual(original,non_texture_digest(model))

    def test_unreviewed_or_changed_source_cannot_be_augmented(self):
        meta=dict(job_id='one',success=True)
        reviewed=dict(meta,normal_behavior=True,posterior='F',ambiguous=False,
            source_manifest_sha256=manifest_digest(meta),calibration_sha256='cal',quality_reviewer='human')
        self.assertEqual(validate_review(meta,reviewed),reviewed)
        with self.assertRaises(ValueError):validate_review(dict(meta,frames=10),reviewed)
        with self.assertRaises(ValueError):validate_review(meta,dict(reviewed,ambiguous=True))
        with self.assertRaises(ValueError):validate_review(meta,dict(reviewed,quality_reviewer=None))
