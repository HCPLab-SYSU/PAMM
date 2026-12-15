"""Frozen explicit assets must be used by the actual job-item interface."""
import os
import unittest


@unittest.skipUnless(os.environ.get('PAMM_RUN_SIM_TESTS')=='1','requires collection imports')
class ExactRequestTest(unittest.TestCase):
    def test_explicit_variant_overrides_random_category(self):
        from collection.scripts.collect_v11 import make_item
        from pamm.collection_contract import SceneSeeds
        episode=dict(objects=[dict(name='o'+str(i),group='utensil',home='drawer',zone=0,
            home_zone=1,asset='peeler',asset_variant='lightwheel/peeler/Peeler002/model.xml') for i in range(4)])
        item=make_item(episode,4,SceneSeeds(1,8),'C')
        self.assertEqual(set(item['obj_assets'].values()),{'peeler'})
        self.assertEqual(set(item['obj_variants'].values()),{'lightwheel/peeler/Peeler002/model.xml'})
