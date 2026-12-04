import unittest

import numpy as np

from repr_fm.datasets import ANISOTROPIC_MEANS, ring_means, sample_dataset
from repr_fm.metrics import (
    QualityEvaluator, region_labels, region_probabilities, sliced_wasserstein,
)


class MetricTests(unittest.TestCase):
    def test_identity_permutation_and_known_translation(self):
        points = np.random.default_rng(42).normal(size=(20, 2))
        self.assertEqual(sliced_wasserstein(points, points[::-1]), 0)
        directions = np.eye(2)
        # Both coordinate projections translate by 3 and 4: sqrt((3²+4²)/2).
        self.assertAlmostEqual(sliced_wasserstein(points, points + [3, 4], directions=directions),
                               np.sqrt(12.5), places=12)
        self.assertAlmostEqual(sliced_wasserstein(points, points + [3, 4]),
                               sliced_wasserstein(points + [3, 4], points), places=12)

    def test_unequal_empirical_counts_exact_quantiles(self):
        x_direction = np.array([[1.0], [0.0]])
        self.assertAlmostEqual(sliced_wasserstein([[0, 0]], [[0, 0], [2, 0]], directions=x_direction),
                               np.sqrt(2), places=12)
        # P={0,2}, Q={0,0,2}: the quantiles differ on exactly 1/6 of [0,1].
        self.assertAlmostEqual(sliced_wasserstein([[0, 0], [2, 0]], [[0, 0], [0, 0], [2, 0]],
                                                 directions=x_direction), np.sqrt(4 / 6), places=12)
        self.assertEqual(sliced_wasserstein([[1, 2]], [[1, 2]] * 7), 0)

    def test_gaussian_regions_include_centers_and_exclude_far_points(self):
        np.testing.assert_array_equal(region_labels(ring_means(), "gaussian_ring"), np.arange(8))
        np.testing.assert_array_equal(region_labels(ANISOTROPIC_MEANS, "anisotropic_mixture"), [0, 1])
        self.assertEqual(region_labels([[0, 0]], "gaussian_ring")[0], 8)
        self.assertEqual(region_labels([[100, 100]], "anisotropic_mixture")[0], 2)
        np.testing.assert_allclose(region_probabilities(ring_means(), "gaussian_ring"), [1 / 8] * 8 + [0])

    def test_moon_regions_use_semicircles_including_endpoint_distance(self):
        points = [[-0.5, 0.75], [0.5, -0.75], [-1.5, -0.25], [1.5, 0.25], [-0.5, -1.25], [10, 10]]
        # A point on the wrong half of the full circle must not enter that arc's tube.
        np.testing.assert_array_equal(region_labels(points, "two_moons"), [0, 1, 0, 1, 2, 2])

    def test_collapse_and_outside_mass_are_penalized(self):
        evaluator = QualityEvaluator("gaussian_ring", ring_means())
        identity = evaluator.evaluate(ring_means())
        self.assertEqual(identity["swd2"], 0)
        self.assertEqual(identity["region_tv"], 0)
        collapsed = evaluator.evaluate(np.repeat(ring_means()[:1], 8, axis=0))
        self.assertAlmostEqual(collapsed["region_tv"], 7 / 8)
        outside = evaluator.evaluate(np.zeros((8, 2)))
        self.assertEqual(outside["region_tv"], 1)
        self.assertEqual(outside["outside_probability"], 1)
        self.assertGreater(outside["swd2"], 1)

    def test_sample_metrics_are_reproducible_and_probabilities_sum_to_one(self):
        reference = sample_dataset("two_moons", 1000, seed=1).points
        generated = sample_dataset("two_moons", 700, seed=2).points
        first = QualityEvaluator("two_moons", reference, seed=3).evaluate(generated)
        second = QualityEvaluator("two_moons", reference, seed=3).evaluate(generated)
        self.assertEqual(first, second)
        self.assertAlmostEqual(sum(first["region_probabilities"]), 1)
        self.assertGreater(first["swd2"], 0)
        self.assertEqual(first["n_generated"], 700)
        self.assertEqual(first["n_reference"], 1000)

    def test_invalid_inputs(self):
        for value in ([], [[np.nan, 0]], [[0, np.inf]], [1, 2], [[1, 2, 3]]):
            with self.assertRaises(ValueError):
                sliced_wasserstein(value, [[0, 0]])
        with self.assertRaises(ValueError):
            sliced_wasserstein([[0, 0]], [[0, 0]], n_projections=0)
        with self.assertRaises(ValueError):
            sliced_wasserstein([[0, 0]], [[0, 0]], directions=np.array([[2.0], [0.0]]))


if __name__ == "__main__":
    unittest.main()
