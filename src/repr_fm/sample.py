"""Generate and decode samples from a saved flow-matching model."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from repr_fm.datasets import positive_int
from repr_fm.flow_matching import generate_samples, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-samples", type=positive_int, default=10_000)
    parser.add_argument("--sampler-steps", type=positive_int, default=400)
    parser.add_argument("--solver", choices=("euler", "heun"), default="heun")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batch-size", type=positive_int, default=2048)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seed < 0 or args.seed >= 2**63:
        parser.error("seed must be between 0 and 2**63 - 1")
    output = args.output or args.checkpoint.parent / f"samples_seed{args.seed}_{args.solver}_{args.sampler_steps}"
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output directory is not empty: {output}; choose another --output")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(args.device == "cpu")
    model, transform, checkpoint = load_checkpoint(args.checkpoint, device=args.device)
    encoded = generate_samples(model, n=args.num_samples, seed=args.seed,
                               steps=args.sampler_steps, solver=args.solver, batch_size=args.batch_size)
    # Decode in float64 to avoid adding unnecessary float32 cancellation error.
    decoded = transform.decode(encoded.astype(np.float64))
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "samples.npz", encoded_points=encoded, decoded_points=decoded)
    metadata = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "dataset": checkpoint["metadata"].get("dataset"),
        "representation": checkpoint["representation"],
        "seed": args.seed, "num_samples": args.num_samples,
        "solver": args.solver, "sampler_steps": args.sampler_steps,
        "function_evaluations_per_trajectory": args.sampler_steps * (2 if args.solver == "heun" else 1),
        "batch_size": args.batch_size, "device": args.device, "threads": args.threads,
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
    }
    target_path = args.data_dir / f"{metadata['dataset']}.npz"
    if target_path.is_file():
        from repr_fm.plots import plot_samples

        with np.load(target_path, allow_pickle=False) as data:
            target = data["test_points"]
        plot_samples(target, decoded, output / "samples.png",
                     title=f"{metadata['dataset']} / {transform.name} / {args.solver}, {args.sampler_steps} steps")
        metadata["plot_target_file"] = str(target_path.resolve())
        metadata["plot_target_sha256"] = hashlib.sha256(target_path.read_bytes()).hexdigest()
    else:
        print(f"Target file {target_path} not found; generated samples saved without a comparison plot")
    (output / "sampling.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.num_samples} decoded samples to {output}")


if __name__ == "__main__":
    main()
