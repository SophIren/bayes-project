"""Distribution metrics in original coordinates; no fitted evaluation regions.

SWD2 is sqrt(mean_direction(W2(projected empirical measures)**2)).
Definition: https://pythonot.github.io/gen_modules/ot.sliced.html
Equal sample weights; unequal sample counts are integrated exactly in 1D,
without interpolation, resampling, or dropping points.
"""

from __future__ import annotations

import numpy as np

from repr_fm.datasets import MOON_NOISE_STD, dataset_parameters


def _points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Metrics require finite nonempty arrays of shape (N, 2)")
    return points


def projection_directions(n: int = 128, seed: int = 123) -> np.ndarray:
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError("Number of projections must be a positive integer")
    angles = np.random.default_rng(seed).uniform(0, 2 * np.pi, n)
    return np.stack((np.cos(angles), np.sin(angles)))


def _project_sorted(points: np.ndarray, directions: np.ndarray) -> np.ndarray:
    # Avoid a large BLAS thread pool for a matrix product with just 2 features.
    return np.sort(points[:, :1] * directions[0] + points[:, 1:] * directions[1], axis=0)


def _swd_sorted(first: np.ndarray, second: np.ndarray) -> float:
    n, m = len(first), len(second)
    if n == m:
        return float(np.sqrt(np.mean((first - second)**2)))
    # Empirical quantiles are constant between the union of both CDF grids.
    edges = np.unique(np.concatenate(([0.0], np.arange(1, n + 1) / n, np.arange(1, m + 1) / m)))
    midpoints = (edges[:-1] + edges[1:]) / 2
    first_indices = np.minimum((midpoints * n).astype(int), n - 1)
    second_indices = np.minimum((midpoints * m).astype(int), m - 1)
    errors = (first[first_indices] - second[second_indices])**2
    return float(np.sqrt(np.mean(np.sum(errors * np.diff(edges)[:, None], axis=0))))


def sliced_wasserstein(
    first: np.ndarray, second: np.ndarray, *, n_projections: int = 128,
    seed: int = 123, directions: np.ndarray | None = None,
) -> float:
    first, second = _points(first), _points(second)
    if directions is None:
        directions = projection_directions(n_projections, seed)
    directions = np.asarray(directions, dtype=np.float64)
    if (directions.ndim != 2 or directions.shape[0] != 2 or directions.shape[1] == 0
            or not np.isfinite(directions).all()
            or not np.allclose(np.linalg.norm(directions, axis=0), 1, atol=1e-7, rtol=0)):
        raise ValueError("directions must have shape (2, K) with finite unit columns")
    return _swd_sorted(_project_sorted(first, directions), _project_sorted(second, directions))


def region_specification(dataset: str) -> dict:
    parameters = dataset_parameters(dataset)
    if dataset == "two_moons":
        return {
            "type": "semicircle_tubes", "radius": 3 * MOON_NOISE_STD,
            "centers": [[-0.5, -0.25], [0.5, 0.25]], "arc_radius": 1.0,
            "orientations": ["upper", "lower"], "labels": ["arc_0", "arc_1", "outside"],
            "assignment": "nearest arc if distance <= radius; otherwise outside",
        }
    return {
        "type": "mahalanobis_balls", "mahalanobis_radius": 3.0,
        "means": parameters["means"], "covariances": parameters["covariances"],
        "labels": [f"mode_{i}" for i in range(len(parameters["means"]))] + ["outside"],
        "assignment": "minimum squared Mahalanobis distance if <= 9; otherwise outside",
    }


def _semicircle_distance(points: np.ndarray, center: np.ndarray, upper: bool) -> np.ndarray:
    relative = points - center
    radial = np.abs(np.linalg.norm(relative, axis=1) - 1)
    endpoint = np.minimum(np.linalg.norm(relative - [1, 0], axis=1),
                          np.linalg.norm(relative + [1, 0], axis=1))
    valid_half = relative[:, 1] >= 0 if upper else relative[:, 1] <= 0
    return np.where(valid_half, radial, endpoint)


def region_labels(points: np.ndarray, dataset: str) -> np.ndarray:
    """Disjoint fixed regions, with the last label reserved for outside mass."""
    points = _points(points)
    spec = region_specification(dataset)
    if spec["type"] == "semicircle_tubes":
        scores = np.stack([_semicircle_distance(points, np.array(center), upper=(i == 0))
                           for i, center in enumerate(spec["centers"])], axis=1)
        threshold = spec["radius"]
    else:
        difference = points[:, None, :] - np.array(spec["means"])[None, :, :]
        inverse_covariance = np.linalg.inv(np.array(spec["covariances"]))
        scores = np.einsum("nki,kij,nkj->nk", difference, inverse_covariance, difference)
        threshold = spec["mahalanobis_radius"]**2
    closest = scores.argmin(axis=1)
    return np.where(scores[np.arange(len(points)), closest] <= threshold, closest, scores.shape[1])


def region_probabilities(points: np.ndarray, dataset: str) -> np.ndarray:
    labels = region_labels(points, dataset)
    return np.bincount(labels, minlength=len(region_specification(dataset)["labels"])) / len(labels)


class QualityEvaluator:
    """Reuse a held-out reference and projection directions across every condition."""

    def __init__(self, dataset: str, reference: np.ndarray, *, n_projections: int = 128, seed: int = 123):
        self.dataset = dataset
        self.reference = _points(reference).copy()
        self.directions = projection_directions(n_projections, seed)
        self.sorted_reference = _project_sorted(self.reference, self.directions)
        self.specification = region_specification(dataset)
        self.reference_probabilities = region_probabilities(self.reference, dataset)

    def evaluate(self, generated: np.ndarray) -> dict:
        generated = _points(generated)
        probabilities = region_probabilities(generated, self.dataset)
        error = np.abs(probabilities - self.reference_probabilities)
        return {
            "swd2": _swd_sorted(_project_sorted(generated, self.directions), self.sorted_reference),
            "region_tv": float(error.sum() / 2),
            "region_max_abs_error": float(error.max()),
            "outside_probability": float(probabilities[-1]),
            "region_probabilities": probabilities.tolist(),
            "reference_probabilities": self.reference_probabilities.tolist(),
            "reference_probability_se": np.sqrt(
                self.reference_probabilities * (1 - self.reference_probabilities) / len(self.reference)
            ).tolist(),
            "region_labels": self.specification["labels"],
            "n_generated": len(generated), "n_reference": len(self.reference),
        }
