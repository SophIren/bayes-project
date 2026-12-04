"""Known 2D distributions; no normalization or fitted preprocessing.

Run ``python -m repr_fm.datasets`` to save independent splits and a preview.
All mixture labels are sampled independently with equal probabilities.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


DATASET_NAMES = ("gaussian_ring", "anisotropic_mixture", "two_moons")
RING_RADIUS = 3.0
RING_STD = 0.25
ANISOTROPIC_MEANS = np.array([[-2.0, 0.0], [2.0, 0.0]])
ANISOTROPIC_STDS = np.array([0.85, 0.18])
ANISOTROPIC_ANGLES = np.array([np.pi / 4, -np.pi / 4])
MOON_NOISE_STD = 0.08


@dataclass(frozen=True)
class Sample:
    """Points of shape (n, 2), and ground-truth component labels (n,)."""

    points: NDArray[np.float64]
    labels: NDArray[np.int64]


def ring_means() -> NDArray[np.float64]:
    angles = np.arange(8) * (2 * np.pi / 8)
    return RING_RADIUS * np.column_stack((np.cos(angles), np.sin(angles)))


def anisotropic_factors() -> NDArray[np.float64]:
    """Matrices A_k such that covariance of component k is A_k A_k.T."""
    factors = []
    for angle in ANISOTROPIC_ANGLES:
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        factors.append(rotation @ np.diag(ANISOTROPIC_STDS))
    return np.stack(factors)


def sample_dataset(
    name: str,
    n: int,
    *,
    seed: int | np.random.SeedSequence | None = 0,
) -> Sample:
    """Draw iid points. A fixed seed reproduces both points and labels.

    ``two_moons`` samples uniform arc angles, then adds independent isotropic
    Gaussian noise. Labels identify arcs, not Gaussian mixture components.
    """
    if name not in DATASET_NAMES:
        raise ValueError(f"Unknown dataset {name!r}; choose from {DATASET_NAMES}")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    labels = rng.integers(8 if name == "gaussian_ring" else 2, size=n)

    if name == "gaussian_ring":
        points = ring_means()[labels] + RING_STD * rng.standard_normal((n, 2))
    elif name == "anisotropic_mixture":
        noise = rng.standard_normal((n, 2))
        points = ANISOTROPIC_MEANS[labels] + np.einsum(
            "nij,nj->ni", anisotropic_factors()[labels], noise
        )
    else:
        theta = rng.uniform(0, np.pi, size=n)
        # Center the conventional two-moons construction at its population mean.
        points = np.column_stack((np.cos(theta) - 0.5, np.sin(theta) - 0.25))
        lower = labels == 1
        points[lower, 0] = 0.5 - np.cos(theta[lower])
        points[lower, 1] = 0.25 - np.sin(theta[lower])
        points += MOON_NOISE_STD * rng.standard_normal((n, 2))

    return Sample(points=points, labels=labels)


def dataset_parameters(name: str) -> dict:
    """Serializable specification of the actual distribution, including noise."""
    if name == "gaussian_ring":
        return {
            "family": "gaussian_mixture",
            "weights": [1 / 8] * 8,
            "means": ring_means().tolist(),
            "covariances": np.tile(np.eye(2) * RING_STD**2, (8, 1, 1)).tolist(),
        }
    if name == "anisotropic_mixture":
        factors = anisotropic_factors()
        return {
            "family": "gaussian_mixture",
            "weights": [0.5, 0.5],
            "means": ANISOTROPIC_MEANS.tolist(),
            "covariances": (factors @ factors.transpose(0, 2, 1)).tolist(),
        }
    if name == "two_moons":
        return {
            "family": "noisy_uniform_semicircles",
            "weights": [0.5, 0.5],
            "theta_distribution": "Uniform(0, pi)",
            "arc_0": "(cos(theta) - 0.5, sin(theta) - 0.25)",
            "arc_1": "(0.5 - cos(theta), 0.25 - sin(theta))",
            "noise_covariance": (np.eye(2) * MOON_NOISE_STD**2).tolist(),
        }
    raise ValueError(f"Unknown dataset {name!r}")


def save_preview(samples: dict[str, Sample], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = ("8 Gaussian modes", "2 anisotropic Gaussians", "Two noisy moons")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, name, title in zip(axes, DATASET_NAMES, titles):
        sample = samples[name]
        ax.scatter(
            sample.points[:, 0], sample.points[:, 1], c=sample.labels,
            cmap="tab10", vmin=0, vmax=9, s=3, alpha=0.45, linewidths=0,
        )
        ax.set(title=title, xlabel="$x_1$", ylabel="$x_2$", xlim=(-4.5, 4.5), ylim=(-4.5, 4.5))
        ax.set_aspect("equal")
        ax.grid(alpha=0.15)
    fig.suptitle("Independent target samples in original coordinates (colors = components)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def generate_datasets(
    output: Path, *, seed: int = 42, train_size: int = 20_000,
    validation_size: int = 5_000, test_size: int = 10_000,
) -> dict[str, Sample]:
    """Save all target distributions and return test previews (also used by the pipeline)."""
    sizes = {"train": train_size, "validation": validation_size, "test": test_size}
    if any(not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in sizes.values()):
        raise ValueError("Split sizes must be positive integers")
    dataset_seeds = np.random.SeedSequence(seed).spawn(len(DATASET_NAMES))
    output.mkdir(parents=True, exist_ok=True)
    previews = {}
    metadata = {
        "seed": seed,
        "numpy_version": np.__version__,
        "dtype": "float64",
        "preprocessing": "none",
        "split_sizes": sizes,
        "datasets": {},
    }
    for name, dataset_seed in zip(DATASET_NAMES, dataset_seeds):
        arrays = {}
        split_metadata = {}
        for split, split_seed in zip(sizes, dataset_seed.spawn(len(sizes))):
            sample = sample_dataset(name, sizes[split], seed=split_seed)
            arrays[f"{split}_points"] = sample.points
            arrays[f"{split}_labels"] = sample.labels
            split_metadata[split] = {"spawn_key": list(split_seed.spawn_key)}
            if split == "test":
                previews[name] = Sample(sample.points[:5_000], sample.labels[:5_000])
        path = output / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        metadata["datasets"][name] = {"parameters": dataset_parameters(name), "splits": split_metadata}
        print(f"Saved {path}: {sizes}")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return previews


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-size", type=positive_int, default=20_000)
    parser.add_argument("--validation-size", type=positive_int, default=5_000)
    parser.add_argument("--test-size", type=positive_int, default=10_000)
    parser.add_argument("--output", type=Path, default=Path("data/generated"))
    parser.add_argument("--plot", type=Path, default=Path("artifacts/datasets.png"))
    args = parser.parse_args()
    previews = generate_datasets(args.output, seed=args.seed, train_size=args.train_size,
                                 validation_size=args.validation_size, test_size=args.test_size)
    save_preview(previews, args.plot)
    print(f"Saved preview: {args.plot}")


if __name__ == "__main__":
    main()
