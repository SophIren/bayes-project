"""Noninteractive diagnostic plots for training and decoded generation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_history(history: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot([row["step"] for row in history[1:]], [row["train_loss"] for row in history[1:]],
            label="Train (interval mean)")
    ax.plot([row["step"] for row in history], [row["validation_loss"] for row in history],
            label="Validation (fixed probes)")
    ax.set(xlabel="Optimizer steps", ylabel="CFM squared velocity error", title="Training diagnostics")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_samples(target: np.ndarray, generated: np.ndarray, path: Path, *, title: str) -> None:
    """Use identical axes and show all plotted outliers; never silently clip tails."""
    target, generated = target[:5000], generated[:5000]
    combined = np.concatenate((target, generated))
    lower, upper = combined.min(axis=0), combined.max(axis=0)
    center = (lower + upper) / 2
    radius = max(float(np.max(upper - lower)) * 0.55, 0.5)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), constrained_layout=True)
    for ax, points, label in zip(axes, (target, generated), ("Target (test)", "Generated (decoded)")):
        ax.scatter(points[:, 0], points[:, 1], s=3, alpha=0.4, linewidths=0)
        ax.set(title=label, xlabel="$x_1$", ylabel="$x_2$",
               xlim=(center[0] - radius, center[0] + radius),
               ylim=(center[1] - radius, center[1] + radius))
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
    fig.suptitle(title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _condition_labels(rows: list[dict]) -> list[dict]:
    return [{**row, "representation": f"{row['representation'].replace('_', ' ')} ({row.get('preprocessing', 'raw').upper()})"}
            for row in rows]


def plot_metric_summary(summary: list[dict], baselines: list[dict], path: Path) -> None:
    datasets = list(dict.fromkeys(row["dataset"] for row in summary))
    representations = list(dict.fromkeys(row["representation"] for row in summary))
    settings = list(dict.fromkeys((r.get("preprocessing", "raw"), r["sampler_steps"]) for r in summary))
    resolutions = sorted({steps for _, steps in settings})
    colors = {"raw": "#416894", "zca": "#c76a38"}
    fig, axes = plt.subplots(2, len(datasets), squeeze=False,
                             figsize=(max(5, len(representations) * 1.65) * len(datasets), 8),
                             constrained_layout=True)
    for column, dataset in enumerate(datasets):
        for ax, metric, ylabel in zip(axes[:, column], ("swd2", "region_tv"), ("SWD₂", "Region TV")):
            width = 0.8 / len(settings)
            for index, (preprocessing, resolution) in enumerate(settings):
                rows = [next(row for row in summary if row["dataset"] == dataset and row["representation"] == rep
                             and row.get("preprocessing", "raw") == preprocessing and row["sampler_steps"] == resolution)
                        for rep in representations]
                positions = np.arange(len(representations)) + (index - (len(settings) - 1) / 2) * width
                ax.bar(positions, [row[f"{metric}_mean"] for row in rows], width=width,
                       yerr=[row[f"{metric}_std"] for row in rows], capsize=3, color=colors[preprocessing],
                       hatch="/" * resolutions.index(resolution), edgecolor="white", linewidth=0.4,
                       label=f"{preprocessing.upper()}, {resolution} steps")
            reference = [row[metric] for row in baselines if row["dataset"] == dataset]
            mean = float(np.mean(reference))
            std = float(np.std(reference, ddof=1)) if len(reference) > 1 else 0.0
            ax.axhline(mean, color="black", linestyle="--", linewidth=1, label="Independent target samples")
            ax.axhspan(max(0, mean - std), mean + std, color="gray", alpha=0.15)
            ax.set(title=dataset, ylabel=ylabel, xticks=np.arange(len(representations)),
                   xticklabels=[rep.replace("_", " ") for rep in representations], ylim=(0, None))
            ax.tick_params(axis="x", labelrotation=12, labelsize=8)
            ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Quality in original coordinates\nSeed mean ± sample SD; lower is better", fontsize=13)
    sizes = {(row["n_generated"], row["n_reference"]) for row in baselines}
    repeats = {sum(row["dataset"] == dataset for row in baselines) for dataset in datasets}
    if len(sizes) == 1 and len(repeats) == 1:
        n_draw, n_test = next(iter(sizes))
        fig.supxlabel(
            f"Dashed line: mean of {next(iter(repeats))} fresh IID target draws (n={n_draw:,} each)\n"
            f"vs one shared test set (n={n_test:,}). Gray band: ±1 sample SD.\n"
            "All points used; test set shared across repeats.",
            fontsize=9,
        )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_region_probabilities(rows: list[dict], path: Path) -> None:
    rows = _condition_labels(rows)
    representations = list(dict.fromkeys(row["representation"] for row in rows))
    labels = rows[0]["region_labels"]
    x = np.arange(len(labels))
    width = 0.8 / (len(representations) + 1)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 4.5), constrained_layout=True)
    ax.bar(x - len(representations) * width / 2, rows[0]["reference_probabilities"], width=width,
           yerr=rows[0]["reference_probability_se"], capsize=2, label="Target test ± binomial SE", color="gray")
    for index, rep in enumerate(representations, start=1):
        values = np.array([row["region_probabilities"] for row in rows if row["representation"] == rep])
        std = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(len(labels))
        ax.bar(x + (index - len(representations) / 2) * width, values.mean(axis=0),
               width=width, yerr=std, capsize=2, label=rep)
    ax.set(xticks=x, xticklabels=labels, ylabel="Probability", ylim=(0, None),
           title=f"{rows[0]['dataset']}: fixed regions / {rows[0]['sampler_steps']} steps / seed mean ± SD")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_comparison_grid(target: np.ndarray, rows: list[dict], root: Path, path: Path) -> None:
    representations = list(dict.fromkeys(row["representation"] for row in rows))
    settings = list(dict.fromkeys((row["seed"], row.get("preprocessing", "raw")) for row in rows))
    settings.sort(key=lambda pair: pair[0])
    previews = {}
    for row in rows:
        with np.load(root / row["samples_file"], allow_pickle=False) as data:
            previews[row["seed"], row.get("preprocessing", "raw"), row["representation"]] = data["decoded_points"][:2000]
    target = target[:2000]
    combined = np.concatenate([target, *previews.values()])
    lower, upper = combined.min(axis=0), combined.max(axis=0)
    center, radius = (upper + lower) / 2, max(float(np.max(upper - lower)) * 0.55, 0.5)
    fig, axes = plt.subplots(len(settings), len(representations) + 1, squeeze=False,
                             figsize=(3.3 * (len(representations) + 1), 3.2 * len(settings)),
                             constrained_layout=True)
    ring_centers = ()
    if rows[0]["dataset"] == "gaussian_ring":
        from repr_fm.datasets import RING_STD, ring_means
        from repr_fm.metrics import region_specification

        ring_centers = ring_means()
        radius_region = region_specification("gaussian_ring")["mahalanobis_radius"] * RING_STD
    for index, (seed, preprocessing) in enumerate(settings):
        for column, rep in enumerate(["target", *representations]):
            ax = axes[index, column]
            points = target if rep == "target" else previews[seed, preprocessing, rep]
            ax.scatter(points[:, 0], points[:, 1], s=2, alpha=0.4, linewidths=0)
            for mode in ring_centers:
                ax.add_patch(plt.Circle(mode, radius_region, fill=False, edgecolor="#62676b",
                                        linewidth=0.55, linestyle="--"))
            ax.set(xlim=(center[0] - radius, center[0] + radius),
                   ylim=(center[1] - radius, center[1] + radius))
            ax.set_aspect("equal")
            ax.grid(alpha=0.15)
            if index == 0:
                ax.set_title("Target test" if rep == "target" else rep.replace("_", " "), fontsize=10)
            if column == 0:
                ax.set_ylabel(f"seed {seed} / {preprocessing.upper()}\n$x_2$")
            if index == len(settings) - 1:
                ax.set_xlabel("$x_1$")
            if rep != "target":
                row = next(r for r in rows if r["seed"] == seed and r.get("preprocessing", "raw") == preprocessing
                           and r["representation"] == rep)
                ax.text(0.02, 0.98, f"SWD2={row['swd2']:.3f}\nTV={row['region_tv']:.3f}",
                        transform=ax.transAxes, va="top", fontsize=8,
                        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
    fig.suptitle(f"{rows[0]['dataset']}: decoded samples / {rows[0]['sampler_steps']} sampler steps")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_training_coordinates(sample, transforms: dict, path: Path) -> None:
    """Compare base and ZCA coordinates of the same labeled held-out points."""
    fig, axes = plt.subplots(2, len(transforms), squeeze=False,
                             figsize=(3.6 * len(transforms), 6.4), constrained_layout=True)
    for col, (name, fitted) in enumerate(transforms.items()):
        for row, transform in enumerate((fitted.base, fitted)):
            ax = axes[row, col]
            z = transform.encode(sample.points[:2000])
            ax.scatter(*z.T, c=sample.labels[:len(z)], cmap="tab10", vmin=0, vmax=9,
                       s=3, alpha=0.5, linewidths=0)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set(xlabel="$z_1$", ylabel="$z_2$")
            if row == 0:
                ax.set_title(name.replace("_", " "))
            if col == 0:
                ax.set_ylabel(("Raw" if row == 0 else "ZCA") + "\n$z_2$")
    fig.suptitle("Coordinates seen by the generator")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_fixed_regions(previews: dict, path: Path) -> None:
    from repr_fm.metrics import region_labels, region_specification

    fig, axes = plt.subplots(1, len(previews), squeeze=False,
                             figsize=(5 * len(previews), 4.5), constrained_layout=True)
    for ax, (dataset, sample) in zip(axes[0], previews.items()):
        points = sample.points[:3000]
        ax.scatter(points[:, 0], points[:, 1], s=2, alpha=0.25)
        lower, upper = points.min(axis=0), points.max(axis=0)
        center = (upper + lower) / 2
        radius = max(float(np.max(upper - lower)) * 0.6, 0.5)
        xx, yy = np.meshgrid(np.linspace(center[0] - radius, center[0] + radius, 220),
                             np.linspace(center[1] - radius, center[1] + radius, 220))
        assignments = region_labels(np.column_stack((xx.ravel(), yy.ravel())), dataset).reshape(xx.shape)
        for label in range(len(region_specification(dataset)["labels"]) - 1):
            ax.contour(xx, yy, (assignments == label).astype(float), levels=[0.5],
                       colors="black", linewidths=0.8)
        ax.set(title=dataset, xlabel="$x_1$", ylabel="$x_2$")
        ax.set_aspect("equal")
    fig.suptitle("Fixed evaluation regions; all remaining mass belongs to 'outside'")
    fig.savefig(path, dpi=160)
    plt.close(fig)
