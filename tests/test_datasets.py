"""Check reproducibility and distribution properties against known parameters."""

import unittest

import numpy as np

from repr_fm.datasets import DATASET_NAMES, dataset_parameters, sample_dataset


class DatasetTests(unittest.TestCase):
    def test_seed_shapes_and_empty_sample(self):
        for name in DATASET_NAMES:
            with self.subTest(name=name):
                first = sample_dataset(name, 100, seed=7)
                second = sample_dataset(name, 100, seed=7)
                np.testing.assert_array_equal(first.points, second.points)
                np.testing.assert_array_equal(first.labels, second.labels)
                self.assertEqual(first.points.shape, (100, 2))
                self.assertEqual(first.labels.shape, (100,))
                self.assertTrue(np.isfinite(first.points).all())
                self.assertFalse(np.array_equal(first.points, sample_dataset(name, 100, seed=8).points))
                self.assertEqual(sample_dataset(name, 0).points.shape, (0, 2))

    def test_gaussian_component_moments(self):
        for name in DATASET_NAMES[:2]:
            sample = sample_dataset(name, 120_000, seed=123)
            parameters = dataset_parameters(name)
            for label, (mean, covariance, weight) in enumerate(zip(
                parameters["means"], parameters["covariances"], parameters["weights"]
            )):
                with self.subTest(name=name, label=label):
                    points = sample.points[sample.labels == label]
                    self.assertAlmostEqual(len(points) / len(sample.points), weight, delta=0.005)
                    np.testing.assert_allclose(points.mean(axis=0), mean, atol=0.015)
                    np.testing.assert_allclose(np.cov(points.T), covariance, atol=0.015)

    def test_moon_moments(self):
        sample = sample_dataset("two_moons", 120_000, seed=123)
        # E[cos(theta)] = 0; E[sin(theta)] = 2/pi for a uniform angle.
        for label, mean in enumerate([[-0.5, 2 / np.pi - 0.25], [0.5, 0.25 - 2 / np.pi]]):
            points = sample.points[sample.labels == label]
            np.testing.assert_allclose(points.mean(axis=0), mean, atol=0.012)
            expected_covariance = np.diag([0.5 + 0.08**2, 0.5 - (2 / np.pi)**2 + 0.08**2])
            np.testing.assert_allclose(np.cov(points.T), expected_covariance, atol=0.012)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            sample_dataset("unknown", 10)
        for n in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                sample_dataset("two_moons", n)


if __name__ == "__main__":
    unittest.main()
