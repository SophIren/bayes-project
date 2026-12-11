"""Train a fixed-budget flow-matching generator on one dataset/representation."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from repr_fm.datasets import DATASET_NAMES, positive_int
from repr_fm.flow_matching import TrainingConfig, fit, save_checkpoint
from repr_fm.transforms import PREPROCESSING, REPRESENTATION_NAMES, fit_representation, representation_spec


def train_run(
    dataset: str, representation: str, config: TrainingConfig, *, data_dir: Path,
    output: Path, verbose: bool = True, preprocessing: str = "raw",
) -> None:
    """The same training procedure for the standalone CLI and the experiment runner."""
    source = data_dir / f"{dataset}.npz"
    if not source.is_file():
        raise ValueError(f"Missing {source}; generate datasets first")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}; choose another output")
    with np.load(source, allow_pickle=False) as data:
        original = data["train_points"]
        transform = fit_representation(representation, preprocessing, original)
        train = transform.encode(original)
        validation = transform.encode(data["validation_points"])
    metadata = {
        "dataset": dataset,
        "source_file": str(source.resolve()),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "representation": representation_spec(transform),
        "training_config": asdict(config),
        "preprocessing": preprocessing,
        "checkpoint_selection": "final_fixed_budget",
        "rng_streams": {"initialization": config.seed, "training": config.seed + 1,
                        "validation": config.seed + 2},
    }
    source_metadata = data_dir / "metadata.json"
    if source_metadata.is_file():
        metadata["source_metadata"] = json.loads(source_metadata.read_text())
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Training {dataset} / {transform.name} on {config.device}; seed={config.seed}", flush=True)
    model, history, stats = fit(train, validation, config, verbose=verbose)
    metadata["stats"] = stats
    (output / "config.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    (output / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
    save_checkpoint(output / "checkpoint.pt", model, transform, config, metadata=metadata)
    from repr_fm.plots import plot_history

    plot_history(history, output / "loss.png")
    print(f"Saved {output / 'checkpoint.pt'}; {stats['parameter_count']} parameters; "
          f"training took {stats['training_seconds']:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="gaussian_ring")
    parser.add_argument("--representation", choices=REPRESENTATION_NAMES, default="identity")
    parser.add_argument("--preprocessing", choices=PREPROCESSING, default="raw")
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=positive_int, default=5000)
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--width", type=positive_int, default=64)
    parser.add_argument("--hidden-layers", type=positive_int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=positive_int, default=250)
    parser.add_argument("--validation-size", type=positive_int, default=4096)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    args = parser.parse_args()
    try:
        config = TrainingConfig(**{key: getattr(args, key) for key in TrainingConfig.__dataclass_fields__})
    except ValueError as error:
        parser.error(str(error))
    suffix = "__zca" if args.preprocessing == "zca" else ""
    output = args.output or Path("runs") / f"{args.dataset}__{args.representation}{suffix}__seed{args.seed}"
    try:
        train_run(args.dataset, args.representation, config, data_dir=args.data_dir, output=output,
                  preprocessing=args.preprocessing)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
