import unittest

import numpy as np

from prepare import compute_norm_stats, prepare


class NormalizationTests(unittest.TestCase):
    def test_preference_is_validated_before_reading_data(self):
        with self.assertRaises(ValueError):
            prepare('E')

    def test_rare_nonzero_actions_have_bounded_targets(self):
        values = np.zeros((1000, 2))
        values[-1] = [0.25, -0.125]
        stats, audit = compute_norm_stats(values)
        self.assertEqual(audit['minmax_fallback_dimensions'], [0, 1])
        self.assertEqual(stats['q01'], [0, -0.125])
        self.assertEqual(stats['q99'], [0.25, 0])
        self.assertLessEqual(max(audit['normalized_max_abs']), 1)

    def test_constant_actions_keep_original_quantiles(self):
        values = np.tile([0, 1], (1000, 1))
        stats, audit = compute_norm_stats(values)
        self.assertEqual(audit['minmax_fallback_dimensions'], [])
        self.assertEqual(stats['q01'], [0, 1])
        self.assertEqual(stats['q99'], [0, 1])

    def test_regular_dimensions_keep_original_statistics(self):
        values = np.random.default_rng(42).normal(size=(1000, 3))
        stats, audit = compute_norm_stats(values)
        self.assertEqual(audit['minmax_fallback_dimensions'], [])
        np.testing.assert_array_equal(stats['q01'], np.quantile(values, .01, axis=0))
        np.testing.assert_array_equal(stats['q99'], np.quantile(values, .99, axis=0))
        np.testing.assert_array_equal(stats['mean'], values.mean(0))
        np.testing.assert_array_equal(stats['std'], values.std(0))

    def test_normalization_round_trip_preserves_rare_actions(self):
        values = np.zeros((1000, 2))
        values[-1] = [.25, -.125]
        stats, _ = compute_norm_stats(values)
        lower, upper = np.asarray(stats['q01']), np.asarray(stats['q99'])
        normalized = (values - lower) / (upper - lower + 1e-6) * 2 - 1
        restored = (normalized + 1) / 2 * (upper - lower + 1e-6) + lower
        np.testing.assert_allclose(restored, values, atol=1e-15)


if __name__ == '__main__':
    unittest.main()
