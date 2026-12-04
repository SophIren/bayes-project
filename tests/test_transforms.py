import unittest

import numpy as np

from repr_fm.datasets import DATASET_NAMES, sample_dataset
from repr_fm.transforms import (
    Identity, LinearStretch, NonlinearShear,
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
            for transform in (*default_transforms(), LinearStretch(0.3), NonlinearShear(-2.0, 0.7)):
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
