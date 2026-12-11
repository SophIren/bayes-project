"""One-command experiment: data, inverse checks, training, sampling, metrics, plots.

Default: 3 datasets x 3 representations x 3 training seeds; 400 Heun steps.
Optional paired comparison of raw and train-whitened representations in original coordinates.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from repr_fm.datasets import DATASET_NAMES, generate_datasets, positive_int, sample_dataset, save_preview
from repr_fm.flow_matching import TrainingConfig, generate_samples, load_checkpoint
from repr_fm.metrics import QualityEvaluator, region_specification
from repr_fm.plots import (
    plot_comparison_grid, plot_fixed_regions, plot_metric_summary, plot_region_probabilities,
    plot_training_coordinates,
)
from repr_fm.train import train_run
from repr_fm.transforms import (
    PREPROCESSING, REPRESENTATION_NAMES, default_transforms, fit_representation, get_transform,
    reconstruction_metrics, representation_spec,
    save_preview as save_representation_preview, stress_points,
)


SCALAR_METRICS = ("swd2", "region_tv", "region_max_abs_error", "outside_probability")


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    # Nested per-region values are exported separately and retained in JSON.
    fields = [key for key, value in rows[0].items() if not isinstance(value, (list, dict))]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aggregate_results(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        key = (row["dataset"], row["representation"], row.get("preprocessing", "raw"), row["sampler_steps"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (dataset, representation, preprocessing, resolution), group in groups.items():
        record = {"dataset": dataset, "representation": representation,
                  "preprocessing": preprocessing, "sampler_steps": resolution, "n_seeds": len(group)}
        for metric in SCALAR_METRICS:
            values = np.array([row[metric] for row in group])
            record[f"{metric}_mean"] = float(values.mean())
            record[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary.append(record)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New/empty result directory; default: timestamp under runs/")
    parser.add_argument("--datasets", nargs="+", choices=DATASET_NAMES, default=list(DATASET_NAMES))
    parser.add_argument("--representations", nargs="+", choices=REPRESENTATION_NAMES,
                        default=[t.name for t in default_transforms()])
    parser.add_argument("--preprocessing", nargs="+", choices=PREPROCESSING, default=["raw"],
                        help="Run raw and/or train-set ZCA whitening for every representation")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--sampling-seed", type=int, default=123)
    parser.add_argument("--train-size", type=positive_int, default=20_000)
    parser.add_argument("--validation-size", type=positive_int, default=5_000)
    parser.add_argument("--test-size", type=positive_int, default=10_000)
    parser.add_argument("--steps", type=positive_int, default=5000)
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--width", type=positive_int, default=64)
    parser.add_argument("--hidden-layers", type=positive_int, default=3)
    parser.add_argument("--log-every", type=positive_int, default=500)
    parser.add_argument("--validation-probes", type=positive_int, default=4096)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--num-samples", type=positive_int, default=10_000)
    parser.add_argument("--sampler-steps", nargs="+", type=positive_int, default=[400])
    parser.add_argument("--solver", choices=("euler", "heun"), default="heun")
    parser.add_argument("--sampling-batch-size", type=positive_int, default=2048)
    parser.add_argument("--projections", type=positive_int, default=128)
    return parser


def run_experiment(args: argparse.Namespace) -> Path:
    for name in ("datasets", "representations", "preprocessing", "seeds", "sampler_steps"):
        values = getattr(args, name)
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{name} must be nonempty and contain no duplicates")
    if args.data_seed < 0 or not 0 <= args.sampling_seed < 2**63 - 1:
        raise ValueError("data_seed must be nonnegative and sampling_seed must be in [0, 2**63 - 2]")
    config = TrainingConfig(
        steps=args.steps, batch_size=args.batch_size, learning_rate=args.learning_rate,
        width=args.width, hidden_layers=args.hidden_layers, seed=args.seeds[0],
        log_every=args.log_every, validation_size=args.validation_probes,
        device=args.device, threads=args.threads, grad_clip=args.grad_clip,
    )
    configs = [replace(config, seed=seed) for seed in args.seeds]
    resolutions = sorted(args.sampler_steps)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    root = (args.output or Path("runs") / f"experiment_{timestamp}").resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {root}")
    root.mkdir(parents=True, exist_ok=True)
    plots = root / "plots"
    plots.mkdir()
    manifest = {
        "status": "running", "format_version": 2,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "output": str(root), "training_template": asdict(config),
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "quality_coordinates": "original", "preprocessing": args.preprocessing,
        "metric": "SWD2: sqrt(mean projected squared W2), uniform random unit directions",
        "error_bars": "sample standard deviation across training seeds; not confidence intervals",
        "baseline": "independent target draws vs the same held-out test; finite-sample reference, not a bound",
        "baseline_sampling": {
            "label": "Independent target samples",
            "test_size": args.test_size, "test_data_seed": args.data_seed,
            "test_spawn_key": "[dataset_index, 2] under SeedSequence(test_data_seed)",
            "n_fresh_draws_per_dataset": len(configs), "points_per_draw": args.num_samples,
            "draw_seed_entropy": [args.sampling_seed, 1000, "dataset_index", "training_seed"],
            "sampling": "IID directly from the known distribution; random component counts; no subsampling",
            "test_reuse": "one fixed test set per dataset shared across all repeats and models",
            "projection_seed": args.sampling_seed + 1, "n_projections": args.projections,
        },
        "completed_training_runs": 0,
    }
    write_json(root / "experiment.json", manifest)
    print(f"Experiment output: {root}", flush=True)
    try:
        data_dir = root / "data"
        previews = generate_datasets(data_dir, seed=args.data_seed, train_size=args.train_size,
                                     validation_size=args.validation_size, test_size=args.test_size)
        save_preview(previews, plots / "datasets.png")
        save_representation_preview({name: (sample.points, sample.labels) for name, sample in previews.items()},
                                    plots / "representations.png")
        plot_fixed_regions({name: previews[name] for name in args.datasets}, plots / "fixed_regions.png")
        write_json(root / "regions.json", {name: region_specification(name) for name in args.datasets})
        probes = stress_points()
        reconstruction = {"stress": {}, "datasets": {}}
        for rep in args.representations:
            transform = get_transform(rep)
            reconstruction["stress"][rep] = {
                np.dtype(dtype).name: reconstruction_metrics(transform, probes.astype(dtype))
                for dtype in (np.float64, np.float32)
            }
        whitening_checks = {}
        for dataset in args.datasets:
            reconstruction["datasets"][dataset] = {}
            fitted = {}
            with np.load(data_dir / f"{dataset}.npz", allow_pickle=False) as data:
                for rep in args.representations:
                    reconstruction["datasets"][dataset][rep] = {
                        split: {np.dtype(dtype).name: reconstruction_metrics(
                            get_transform(rep), data[f"{split}_points"].astype(dtype)
                        ) for dtype in (np.float64, np.float32)}
                        for split in ("train", "validation", "test")
                    }
                    if "zca" in args.preprocessing:
                        train = data["train_points"]
                        transform = fit_representation(rep, "zca", train)
                        fitted[rep] = transform
                        white = transform.encode(train)
                        mean, cov = white.mean(axis=0), np.cov(white, rowvar=False)
                        np.testing.assert_allclose(mean, 0, atol=1e-10)
                        np.testing.assert_allclose(cov, np.eye(2), atol=1e-10, rtol=0)
                        whitening_checks.setdefault(dataset, {})[rep] = {
                            "fit_split": "train", "n_fit": len(train), **representation_spec(transform),
                            "train_covariance_before": np.cov(transform.base.encode(train), rowvar=False).tolist(),
                            "train_mean_after": mean.tolist(), "train_covariance_after": cov.tolist(),
                            "round_trips": {
                                split: {np.dtype(dtype).name: reconstruction_metrics(
                                    transform, data[f"{split}_points"].astype(dtype))
                                    for dtype in (np.float64, np.float32)}
                                for split in ("train", "validation", "test")
                            },
                            "stress_float64": reconstruction_metrics(transform, probes),
                        }
            if fitted:
                plot_training_coordinates(previews[dataset], fitted, plots / f"coordinates_{dataset}.png")
        if whitening_checks:
            write_json(root / "whitening.json", whitening_checks)
        write_json(root / "reconstruction.json", reconstruction)
        print("Inverse checks passed for all selected conditions, splits, dtypes and stress points.", flush=True)

        results, baselines, resolution_checks = [], [], []
        references_dir = root / "references"
        references_dir.mkdir()
        for dataset in args.datasets:
            with np.load(data_dir / f"{dataset}.npz", allow_pickle=False) as data:
                target = data["test_points"]
            evaluator = QualityEvaluator(dataset, target, n_projections=args.projections, seed=args.sampling_seed + 1)
            np.save(references_dir / f"{dataset}__directions.npy", evaluator.directions)
            for training_config in configs:
                entropy = [args.sampling_seed, 1000, DATASET_NAMES.index(dataset), training_config.seed]
                independent = sample_dataset(dataset, args.num_samples, seed=np.random.SeedSequence(entropy)).points
                np.savez_compressed(references_dir / f"{dataset}__seed{training_config.seed}.npz", points=independent)
                baselines.append({"dataset": dataset, "seed": training_config.seed,
                                  "seed_entropy": entropy, **evaluator.evaluate(independent)})
            for rep, preprocessing in product(args.representations, args.preprocessing):
                condition = rep if preprocessing == "raw" else f"{rep}__zca"
                for training_config in configs:
                    run_dir = root / "models" / dataset / condition / f"seed{training_config.seed}"
                    train_run(dataset, rep, training_config, data_dir=data_dir, output=run_dir,
                              preprocessing=preprocessing)
                    # Sampling uses saved weights, not a separate in-memory training model.
                    model, transform, checkpoint = load_checkpoint(run_dir / "checkpoint.pt", device=args.device)
                    first_points, first_metrics = None, None
                    for resolution in resolutions:
                        encoded = generate_samples(model, n=args.num_samples, seed=args.sampling_seed,
                                                   steps=resolution, solver=args.solver,
                                                   batch_size=args.sampling_batch_size)
                        decoded = transform.decode(encoded.astype(np.float64))
                        samples_path = run_dir / f"samples_{resolution}.npz"
                        np.savez_compressed(samples_path, encoded_points=encoded, decoded_points=decoded)
                        metrics = evaluator.evaluate(decoded)
                        row = {
                            "dataset": dataset, "representation": rep, "preprocessing": preprocessing,
                            "seed": training_config.seed,
                            "sampler_steps": resolution, "solver": args.solver,
                            "sampling_seed": args.sampling_seed,
                            "function_evaluations_per_trajectory": resolution * (2 if args.solver == "heun" else 1),
                            "training_steps": training_config.steps,
                            "parameter_count": checkpoint["metadata"]["stats"]["parameter_count"],
                            "checkpoint_file": str((run_dir / "checkpoint.pt").relative_to(root)),
                            "samples_file": str(samples_path.relative_to(root)), **metrics,
                        }
                        results.append(row)
                        write_json(run_dir / f"metrics_{resolution}.json", row)
                        print(f"  {resolution} sampler steps: SWD2={metrics['swd2']:.5f}; "
                              f"region TV={metrics['region_tv']:.5f}; outside={metrics['outside_probability']:.4f}",
                              flush=True)
                        if first_points is None:
                            first_points, first_metrics = decoded, metrics
                        else:
                            resolution_checks.append({
                                "dataset": dataset, "representation": rep, "preprocessing": preprocessing,
                                "seed": training_config.seed,
                                "coarse_steps": resolutions[0], "fine_steps": resolution,
                                "swd2_delta_fine_minus_coarse": metrics["swd2"] - first_metrics["swd2"],
                                "region_tv_delta_fine_minus_coarse": metrics["region_tv"] - first_metrics["region_tv"],
                                "paired_sample_rmse": float(np.sqrt(np.mean(np.sum((decoded - first_points)**2, axis=1)))),
                            })
                    manifest["completed_training_runs"] += 1
                    write_json(root / "experiment.json", manifest)
                    write_json(root / "metrics.json", {"runs": results, "target_baselines": baselines,
                                                       "resolution_checks": resolution_checks})
                    write_csv(root / "metrics.csv", results)

        summary = aggregate_results(results)
        write_json(root / "summary.json", summary)
        write_csv(root / "summary.csv", summary)
        write_csv(root / "target_baselines.csv", baselines)
        write_csv(root / "sampler_resolution.csv", resolution_checks)
        region_rows = []
        for row in results:
            for index, label in enumerate(row["region_labels"]):
                region_rows.append({
                    "dataset": row["dataset"], "representation": row["representation"],
                    "preprocessing": row["preprocessing"], "seed": row["seed"],
                    "sampler_steps": row["sampler_steps"], "region": label,
                    "target_probability": row["reference_probabilities"][index],
                    "generated_probability": row["region_probabilities"][index],
                    "absolute_error": abs(row["reference_probabilities"][index] - row["region_probabilities"][index]),
                })
        write_csv(root / "region_probabilities.csv", region_rows)
        plot_metric_summary(summary, baselines, plots / "quality_summary.png")
        for dataset in args.datasets:
            with np.load(data_dir / f"{dataset}.npz", allow_pickle=False) as data:
                target = data["test_points"]
            for resolution in resolutions:
                rows = [row for row in results if row["dataset"] == dataset and row["sampler_steps"] == resolution]
                plot_region_probabilities(rows, plots / f"regions_{dataset}_{resolution}.png")
                plot_comparison_grid(target, rows, root, plots / f"samples_{dataset}_{resolution}.png")
        manifest["status"] = "complete"
        manifest["evaluation_count"] = len(results)
        write_json(root / "experiment.json", manifest)
        print(f"Completed {manifest['completed_training_runs']} trainings "
              f"and {len(results)} evaluations. Results: {root}", flush=True)
        return root
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        write_json(root / "experiment.json", manifest)
        raise


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        run_experiment(args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
