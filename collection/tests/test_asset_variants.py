import unittest
from unittest.mock import Mock, patch
from pamm.asset_variants import sample_allowed


class NativeVariantSamplingTest(unittest.TestCase):
    def test_allowed_variant_does_not_consume_an_extra_sample(self):
        result = ({"scale": .75}, {"mjcf_path": "allowed.xml"})
        sample = Mock(return_value=result)
        with patch("pamm.asset_variants.blocked_variants", return_value={"blocked.xml"}), \
                patch("pamm.asset_variants.allowed_variants", return_value={"allowed.xml"}), \
                patch("pamm.asset_variants.variant_key", side_effect=lambda p: p):
            self.assertEqual(sample_allowed(sample, "tupperware"), result)
        sample.assert_called_once_with("tupperware")

    def test_rejected_variant_is_resampled_with_native_parameters(self):
        accepted = ({"scale": [.7, .8, .9]}, {"mjcf_path": "allowed.xml"})
        sample = Mock(side_effect=[({}, {"mjcf_path": "blocked.xml"}), accepted])
        with patch("pamm.asset_variants.blocked_variants", return_value={"blocked.xml"}), \
                patch("pamm.asset_variants.allowed_variants", return_value={"allowed.xml"}), \
                patch("pamm.asset_variants.variant_key", side_effect=lambda p: p):
            self.assertEqual(sample_allowed(sample, "tupperware", rotate_upright=False), accepted)
        self.assertEqual(sample.call_count, 2)
        sample.assert_called_with("tupperware", rotate_upright=False)

    def test_unmeasured_variant_is_rejected_even_when_not_blacklisted(self):
        accepted = ({}, {"mjcf_path": "keep.xml"})
        sample = Mock(side_effect=[({}, {"mjcf_path": "pending.xml"}), accepted])
        with patch("pamm.asset_variants.blocked_variants", return_value=set()), \
                patch("pamm.asset_variants.allowed_variants", return_value={"keep.xml"}), \
                patch("pamm.asset_variants.variant_key", side_effect=lambda p: p):
            self.assertEqual(sample_allowed(sample, "tupperware"), accepted)
        self.assertEqual(sample.call_count, 2)

    def test_explicit_pending_variant_fails_without_silent_substitution(self):
        sample = Mock(return_value=({}, {"mjcf_path": "pending.xml"}))
        with patch("pamm.asset_variants.blocked_variants", return_value=set()), \
                patch("pamm.asset_variants.allowed_variants", return_value={"keep.xml"}), \
                patch("pamm.asset_variants.variant_key", side_effect=lambda p: p):
            with self.assertRaisesRegex(ValueError, "Explicit variant"):
                sample_allowed(sample, "pending.xml")
        sample.assert_called_once()


if __name__ == "__main__":
    unittest.main()
