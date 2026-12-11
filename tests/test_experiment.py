import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from repr_fm.experiment import build_parser, run_experiment
from repr_fm.flow_matching import load_checkpoint
from repr_fm.transforms import get_transform


class ExperimentTests(unittest.TestCase):
    def test_end_to_end_multiple_seeds_representations_and_resolutions(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "experiment"
            args = build_parser().parse_args([
                "--output", str(output), "--datasets", "two_moons", "--seeds", "7", "8",
                "--preprocessing", "raw", "zca", "--train-size", "64", "--validation-size", "32", "--test-size", "96",
                "--steps", "3", "--batch-size", "16", "--width", "16", "--hidden-layers", "1",
                "--validation-probes", "32", "--num-samples", "48", "--sampler-steps", "4", "8",
                "--sampling-batch-size", "16", "--projections", "8",
            ])
            with contextlib.redirect_stdout(io.StringIO()):
                root = run_experiment(args)
            manifest = json.loads((root / "experiment.json").read_text())
            metrics = json.loads((root / "metrics.json").read_text())
            summary = json.loads((root / "summary.json").read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["completed_training_runs"], 12)
            self.assertEqual(len(metrics["runs"]), 24)
            self.assertEqual(len(metrics["resolution_checks"]), 12)
            self.assertEqual(len(metrics["target_baselines"]), 2)
            self.assertEqual(len(summary), 12)
            self.assertTrue(all(row["n_seeds"] == 2 for row in summary))
            for row in metrics["runs"]:
                self.assertEqual(row["n_reference"], 96)
                self.assertEqual(row["n_generated"], 48)
                self.assertGreaterEqual(row["swd2"], 0)
                _, decoder, checkpoint = load_checkpoint(root / row["checkpoint_file"])
                base = get_transform(row["representation"])
                if row["preprocessing"] == "zca":
                    with np.load(root / "data/two_moons.npz") as source:
                        train = base.encode(source["train_points"])
                    state = checkpoint["representation"]["zca"]
                    np.testing.assert_allclose(state["mean"], train.mean(axis=0))
                    np.testing.assert_allclose(np.asarray(state["unwhiten"]) @ state["unwhiten"],
                                               np.cov(train.T), atol=1e-12)
                else:
                    self.assertEqual(decoder, base)
                with np.load(root / row["samples_file"], allow_pickle=False) as data:
                    np.testing.assert_allclose(data["decoded_points"],
                                               decoder.decode(
                                                   data["encoded_points"].astype(np.float64)), rtol=0, atol=0)
            for name in ("metrics.csv", "summary.csv", "region_probabilities.csv", "sampler_resolution.csv",
                         "target_baselines.csv", "whitening.json", "reconstruction.json", "regions.json",
                         "plots/quality_summary.png", "plots/fixed_regions.png",
                         "plots/samples_two_moons_4.png", "plots/regions_two_moons_8.png"):
                self.assertGreater((root / name).stat().st_size, 0)
            with self.assertRaisesRegex(ValueError, "empty directory"):
                run_experiment(args)

    def test_duplicate_seeds_fail_before_any_output_is_created(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "invalid"
            args = build_parser().parse_args(["--output", str(output), "--seeds", "1", "1"])
            with self.assertRaises(ValueError):
                run_experiment(args)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
