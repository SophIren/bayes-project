import unittest

import numpy as np

from repr_fm.datasets import DATASET_NAMES, sample_dataset
from repr_fm.transforms import (
    HighFrequencyShear, Identity, LinearStretch, NonlinearShear, fit_representation,
    default_transforms, reconstruction_metrics, stress_points,
)


class TransformTests(unittest.TestCase):
    def test_known_values(self):
        points = np.array([[0, 1], [np.pi / 4, -2], [-np.pi / 4, 3]])
        np.testing.assert_array_equal(Identity().encode(points), points)
        np.testing.assert_allclose(LinearStretch().encode(points),
                                   [[0, 1], [6 * np.pi / 4, -2], [-6 * np.pi / 4, 3]])
        np.testing.assert_allclose(LinearStretch().decode([[12, -3]]), [[2, -3]])
        np.testing.assert_allclose(NonlinearShear().encode(points),
                                   [[0, 1], [np.pi / 4, -0.5], [-np.pi / 4, 1.5]])
        np.testing.assert_allclose(NonlinearShear().decode([[np.pi / 4, 5]]), [[np.pi / 4, 3.5]])

    def test_both_inverses_on_each_distribution_and_stress_points(self):
        cases = {name: sample_dataset(name, 2048, seed=17).points for name in DATASET_NAMES}
        cases["stress"] = stress_points()
        for name, points in cases.items():
            for transform in (*default_transforms(), HighFrequencyShear(), LinearStretch(0.3), NonlinearShear(-2.0, 0.7)):
                for dtype in (np.float32, np.float64):
                    with self.subTest(dataset=name, transform=transform, dtype=dtype):
                        result = reconstruction_metrics(transform, points.astype(dtype))
                        self.assertTrue(result["decode_encode"]["passed"])
                        self.assertTrue(result["encode_decode"]["passed"])

    def test_input_ownership_shapes_and_dtype(self):
        for transform in default_transforms():
            for dtype in (np.float32, np.float64):
                for shape in ((2,), (0, 2), (5, 2), (2, 3, 2)):
                    points = np.ones(shape, dtype=dtype)
                    original = points.copy()
                    points.setflags(write=False)
                    for method in (transform.encode, transform.decode):
                        result = method(points)
                        self.assertEqual(result.dtype, dtype)
                        self.assertEqual(result.shape, shape)
                        self.assertFalse(np.shares_memory(result, points))
                        np.testing.assert_array_equal(points, original)

    def test_zca_uses_full_covariance_and_removes_positive_stretch_up_to_rotation(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(500, 2)) @ [[1, 2], [0, 0.3]] + [8, -3]
        held_out = train[:40] + [4, -2]
        identity = fit_representation("identity", "zca", train)
        stretch = fit_representation("linear_stretch", "zca", train)
        for transform in (identity, stretch):
            white = transform.encode(train)
            np.testing.assert_allclose(white.mean(axis=0), 0, atol=1e-12)
            np.testing.assert_allclose(np.cov(white.T), np.eye(2), atol=1e-12)
            np.testing.assert_allclose(transform.decode(transform.encode(held_out)), held_out)
        # One global orthogonal map takes every whitened point to its paired counterpart.
        q = np.linalg.lstsq(identity.encode(train), stretch.encode(train), rcond=None)[0]
        np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(identity.encode(held_out) @ q, stretch.encode(held_out))

    def test_zca_requires_full_rank_training_covariance(self):
        for train in (np.ones((2, 2)), np.ones((10, 2)), [[1, 1], [2, 2], [3, 3]]):
            with self.assertRaises(ValueError):
                fit_representation("identity", "zca", train)

    def test_invalid_inputs_and_parameters(self):
        for transform in default_transforms():
            for value in (1, [1, 2, 3], [[np.nan, 0]], [[0, np.inf]], [[1j, 0]]):
                with self.assertRaises(ValueError):
                    transform.encode(value)
                with self.assertRaises(ValueError):
                    transform.decode(value)
        for scale in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                LinearStretch(scale)
        with self.assertRaises(ValueError):
            NonlinearShear(amplitude=np.inf)
        with self.assertRaises(ValueError):
            NonlinearShear(frequency=np.nan)


if __name__ == "__main__":
    unittest.main()
