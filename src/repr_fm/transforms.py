"""Fixed analytic bijections of R^2, shared across all target distributions.

The optional ZCA stage is fitted after applying a fixed representation.
Run ``python -m repr_fm.transforms`` after generating the datasets.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from repr_fm.datasets import DATASET_NAMES


def _points(values: ArrayLike) -> NDArray:
    points = np.asarray(values)
    if points.ndim < 1 or points.shape[-1] != 2:
        raise ValueError("Expected points with shape (..., 2)")
    if points.dtype not in (np.dtype("float32"), np.dtype("float64")):
        if points.dtype.kind not in "iuf":
            raise ValueError("Points must be real numbers")
        points = points.astype(np.float64)
    if not np.isfinite(points).all():
        raise ValueError("Points must be finite")
    return points


@dataclass(frozen=True)
class Identity:
    """E(x) = x; D(z) = z. Jacobian determinant: 1."""

    name: ClassVar[str] = "identity"

    def encode(self, points: ArrayLike) -> NDArray:
        return _points(points).copy()

    def decode(self, points: ArrayLike) -> NDArray:
        return _points(points).copy()


@dataclass(frozen=True)
class LinearStretch:
    """E(x) = (scale*x1, x2); D(z) = (z1/scale, z2).

    Jacobian determinant: scale > 0, so the map is globally invertible.
    """

    scale: float = 6.0
    name: ClassVar[str] = "linear_stretch"

    def __post_init__(self) -> None:
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("scale must be finite and positive")

    def encode(self, points: ArrayLike) -> NDArray:
        result = _points(points).copy()
        result[..., 0] *= self.scale
        return result

    def decode(self, points: ArrayLike) -> NDArray:
        result = _points(points).copy()
        result[..., 0] /= self.scale
        return result


@dataclass(frozen=True)
class NonlinearShear:
    """E(x) = (x1, x2 + amplitude*sin(frequency*x1)).

    D(z) = (z1, z2 - amplitude*sin(frequency*z1)). Its triangular Jacobian
    has diagonal (1, 1), hence determinant 1 everywhere. No root finding
    or restriction to the support of a dataset is required for inversion.
    """

    amplitude: float = 1.5
    frequency: float = 2.0
    name: ClassVar[str] = "nonlinear_shear"

    def __post_init__(self) -> None:
        if not np.isfinite(self.amplitude) or not np.isfinite(self.frequency):
            raise ValueError("amplitude and frequency must be finite")

    def encode(self, points: ArrayLike) -> NDArray:
        result = _points(points).copy()
        result[..., 1] += self.amplitude * np.sin(self.frequency * result[..., 0])
        return result

    def decode(self, points: ArrayLike) -> NDArray:
        result = _points(points).copy()
        result[..., 1] -= self.amplitude * np.sin(self.frequency * result[..., 0])
        return result


@dataclass(frozen=True)
class HighFrequencyShear(NonlinearShear):
    """Same amplitude as the main shear, with three times its frequency."""

    frequency: float = 6.0
    name: ClassVar[str] = "high_frequency_shear"


Transform = Identity | LinearStretch | NonlinearShear
REPRESENTATION_NAMES = (Identity.name, LinearStretch.name, NonlinearShear.name, HighFrequencyShear.name)
PREPROCESSING = ("raw", "zca")


@dataclass(frozen=True)
class Whitened:
    """A fixed representation followed by training-set ZCA whitening."""

    base: Transform
    mean: NDArray
    whiten: NDArray
    unwhiten: NDArray

    @property
    def name(self) -> str:
        return f"{self.base.name}__zca"

    def encode(self, points: ArrayLike) -> NDArray:
        x = _points(points)
        z = self.base.encode(x.astype(np.float64, copy=False))
        return ((z - self.mean) @ self.whiten).astype(x.dtype, copy=False)

    def decode(self, points: ArrayLike) -> NDArray:
        y = _points(points)
        z = y @ self.unwhiten + self.mean
        return self.base.decode(z).astype(y.dtype, copy=False)


def fit_representation(name: str, preprocessing: str, train: NDArray) -> Transform | Whitened:
    base = get_transform(name)
    if preprocessing == "raw":
        return base
    if preprocessing != "zca":
        raise ValueError(f"Unknown preprocessing {preprocessing!r}")
    z = base.encode(np.asarray(train, dtype=np.float64))
    if z.ndim != 2 or len(z) < 3:
        raise ValueError("2D whitening needs at least three non-collinear training points")
    mean = z.mean(axis=0)
    eigenvalues, basis = np.linalg.eigh(np.cov(z, rowvar=False, ddof=1))
    if eigenvalues[0] <= 2 * np.finfo(np.float64).eps * eigenvalues[-1]:
        raise ValueError("Whitening needs a full-rank training covariance")
    scales = np.sqrt(eigenvalues)
    return Whitened(base, mean, (basis / scales) @ basis.T, (basis * scales) @ basis.T)


def representation_spec(transform: Transform | Whitened) -> dict:
    if isinstance(transform, Whitened):
        return {**representation_spec(transform.base), "zca": {
            "mean": transform.mean.tolist(), "whiten": transform.whiten.tolist(),
            "unwhiten": transform.unwhiten.tolist(),
        }}
    return {"name": transform.name, "parameters": asdict(transform)}


def restore_representation(spec: dict) -> Transform | Whitened:
    base = get_transform(spec["name"], spec["parameters"])
    if "zca" in spec:
        return Whitened(base, **{key: np.asarray(value, dtype=np.float64)
                                for key, value in spec["zca"].items()})
    return base


def default_transforms() -> tuple[Transform, ...]:
    return Identity(), LinearStretch(), NonlinearShear()


def get_transform(name: str, parameters: dict | None = None) -> Transform:
    """Construct a representation, including one described by a checkpoint."""
    classes = {cls.name: cls for cls in (Identity, LinearStretch, NonlinearShear, HighFrequencyShear)}
    if name not in classes:
        raise ValueError(f"Unknown transform {name!r}; choose from {tuple(classes)}")
    return classes[name](**(parameters or {}))


def reconstruction_metrics(transform: Transform | Whitened, points: ArrayLike) -> dict:
    """Check both round trips with absolute tolerances in the current dtype.

    The same points serve as arbitrary x and arbitrary z. Thus the second
    check does not only test encoded points from the data distribution.
    """
    points = _points(points)
    if points.size == 0:
        raise ValueError("Reconstruction metrics require nonempty points")
    tolerance = 1e-5 if points.dtype == np.float32 else 1e-12
    result = {"dtype": str(points.dtype), "n_points": int(points.size // 2), "atol": tolerance}
    for direction, recovered in (
        ("decode_encode", transform.decode(transform.encode(points))),
        ("encode_decode", transform.encode(transform.decode(points))),
    ):
        # Accumulate squared errors in float64 even for float32 round trips.
        difference = recovered.astype(np.float64) - points.astype(np.float64)
        maximum = float(np.max(np.abs(difference)))
        rmse = float(np.sqrt(np.mean(difference**2)))
        passed = bool(np.isfinite(difference).all() and maximum <= tolerance)
        result[direction] = {"max_abs_error": maximum, "rmse": rmse, "passed": passed}
        if not passed:
            raise AssertionError(f"{transform.name}: {direction} error {maximum} exceeds {tolerance}")
    return result


def stress_points() -> NDArray:
    """A grid and Gaussian probes well outside the typical target support."""
    axis = np.linspace(-12, 12, 101)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    random = np.random.default_rng(2026).normal(0, 8, size=(10_000, 2))
    return np.concatenate((grid, random, [[0, 0], [1e-8, -1e-8]]))


def save_preview(samples: dict[str, tuple[NDArray, NDArray]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    transforms = default_transforms()
    titles = ("Identity / original", "Linear stretch (s = 6)", "Nonlinear shear (a = 1.5, b = 2)")
    row_names = ("8 Gaussian modes", "2 anisotropic Gaussians", "Two noisy moons")
    fig, axes = plt.subplots(3, 3, figsize=(12, 11), constrained_layout=True)
    for row, name, row_name in zip(axes, DATASET_NAMES, row_names):
        points, labels = samples[name]
        for ax, transform, title in zip(row, transforms, titles):
            encoded = transform.encode(points)
            ax.scatter(encoded[:, 0], encoded[:, 1], c=labels, cmap="tab10",
                       vmin=0, vmax=9, s=2, alpha=0.45, linewidths=0)
            # Keep units equal in both directions so stretching stays visible.
            lower, upper = encoded.min(axis=0), encoded.max(axis=0)
            center = (lower + upper) / 2
            half_span = max(float(np.max(upper - lower)) * 0.55, 0.5)
            ax.set(xlim=(center[0] - half_span, center[0] + half_span),
                   ylim=(center[1] - half_span, center[1] + half_span),
                   xlabel="$z_1$", ylabel="$z_2$", title=title)
            ax.set_aspect("equal")
            ax.grid(alpha=0.15)
        row[0].set_ylabel(f"{row_name}\n$z_2$")
    fig.suptitle("Fixed invertible representations (equal axis units within each panel)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--output", type=Path, default=Path("data/representations"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/reconstruction.json"))
    parser.add_argument("--plot", type=Path, default=Path("artifacts/representations.png"))
    args = parser.parse_args()
    # Validate presence of all inputs before creating outputs.
    for name in DATASET_NAMES:
        if not (args.data_dir / f"{name}.npz").is_file():
            parser.error(f"Missing {name}.npz in {args.data_dir}; run python -m repr_fm.datasets first")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "numpy_version": np.__version__,
        "source_directory": str(args.data_dir),
        "transforms": {t.name: asdict(t) for t in default_transforms()},
        "stress_test": {},
        "datasets": {},
    }
    metadata_path = args.data_dir / "metadata.json"
    if metadata_path.is_file():
        report["source_metadata"] = json.loads(metadata_path.read_text())
    probes = stress_points()
    for transform in default_transforms():
        report["stress_test"][transform.name] = {
            np.dtype(dtype).name: reconstruction_metrics(transform, probes.astype(dtype))
            for dtype in (np.float64, np.float32)
        }
    previews = {}
    for name in DATASET_NAMES:
        report["datasets"][name] = {}
        with np.load(args.data_dir / f"{name}.npz", allow_pickle=False) as data:
            previews[name] = (data["test_points"][:3_000], data["test_labels"][:3_000])
            for transform in default_transforms():
                arrays, checks = {}, {}
                for split in ("train", "validation", "test"):
                    points = data[f"{split}_points"]
                    arrays[f"{split}_points"] = transform.encode(points)
                    arrays[f"{split}_labels"] = data[f"{split}_labels"]
                    checks[split] = {
                        np.dtype(dtype).name: reconstruction_metrics(transform, points.astype(dtype))
                        for dtype in (np.float64, np.float32)
                    }
                report["datasets"][name][transform.name] = checks
                np.savez_compressed(args.output / f"{name}__{transform.name}.npz", **arrays)
                max_error = max(checks[s]["float64"]["decode_encode"]["max_abs_error"] for s in checks)
                print(f"PASS {name:22s} {transform.name:16s} max reconstruction error (float64): {max_error:.3e}")
    report["all_passed"] = True
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save_preview(previews, args.plot)
    print(f"Both round trips passed in float32/float64, including {len(probes)} stress points.")
    print(f"Report: {args.report}; preview: {args.plot}; encoded data: {args.output}")


if __name__ == "__main__":
    main()
