from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from repr_fm.datasets import DATASET_NAMES, sample_dataset
from repr_fm.flow_matching import (
    TrainingConfig, conditional_path, fit, flow_matching_loss, generate_samples,
    integrate, load_checkpoint, save_checkpoint,
)
from repr_fm.transforms import NonlinearShear, default_transforms


class ZeroVelocity(nn.Module):
    def forward(self, points, t):
        return torch.zeros_like(points)


class ConstantVelocity(nn.Module):
    def forward(self, points, t):
        return points.new_tensor([3, -2]).expand_as(points)


class ExponentialVelocity(nn.Module):
    def forward(self, points, t):
        return points


class FlowMatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_conditional_path_endpoints_and_loss(self):
        data = torch.tensor([[2., 4.], [3., -1.], [5., 8.]])
        noise = torch.tensor([[-2., 0.], [1., 1.], [0., 0.]])
        t = torch.tensor([[0.], [0.5], [1.]])
        positions, target = conditional_path(data, noise, t)
        torch.testing.assert_close(positions, torch.tensor([[-2., 0.], [2., 0.], [5., 8.]]))
        torch.testing.assert_close(target, torch.tensor([[4., 4.], [2., -2.], [5., 8.]]))
        loss = flow_matching_loss(ZeroVelocity(), torch.ones(3, 2), torch.zeros(3, 2), t)
        self.assertEqual(loss.item(), 2.)

    def test_sampler_direction_and_convergence(self):
        initial = torch.tensor([[0., 1.], [-3., 2.]], dtype=torch.float64)
        for solver in ("euler", "heun"):
            actual = integrate(ConstantVelocity(), initial, steps=7, solver=solver)
            torch.testing.assert_close(actual, initial + torch.tensor([3, -2]))
        expected = torch.exp(torch.tensor(1., dtype=torch.float64))
        coarse = integrate(ExponentialVelocity(), torch.ones(1, 2, dtype=torch.float64), steps=5)
        fine = integrate(ExponentialVelocity(), torch.ones(1, 2, dtype=torch.float64), steps=20)
        self.assertLess(float((fine - expected).abs().max()), float((coarse - expected).abs().max()) / 10)
        torch.testing.assert_close(initial, torch.tensor([[0., 1.], [-3., 2.]], dtype=torch.float64))

    def test_training_reduces_held_out_loss(self):
        rng = np.random.default_rng(16)
        train = rng.normal([3, -2], 0.5, (1024, 2))
        validation = rng.normal([3, -2], 0.5, (512, 2))
        config = TrainingConfig(steps=180, width=32, hidden_layers=2,
                                batch_size=128, log_every=90, validation_size=512)
        _, history, _ = fit(train, validation, config, verbose=False)
        self.assertLess(history[-1]["validation_loss"], history[0]["validation_loss"] * 0.5)

    def test_training_rng_does_not_depend_on_validation_logging(self):
        points = sample_dataset("two_moons", 128, seed=3).points
        validation = sample_dataset("two_moons", 64, seed=4).points
        config = TrainingConfig(steps=5, width=16, hidden_layers=1, batch_size=16, log_every=1)
        first, _, _ = fit(points, validation, config, verbose=False)
        second, _, _ = fit(points, validation, replace(config, log_every=4, validation_size=16), verbose=False)
        for key, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)
        samples = generate_samples(first, n=32, seed=8, steps=3, batch_size=16)
        repeated = generate_samples(second, n=32, seed=8, steps=3, batch_size=16)
        np.testing.assert_array_equal(samples, repeated)

    def test_all_dataset_representation_pairs_train_and_checkpoint(self):
        config = TrainingConfig(steps=2, width=16, hidden_layers=1, batch_size=16, log_every=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            for name in DATASET_NAMES:
                train = sample_dataset(name, 128, seed=1).points
                validation = sample_dataset(name, 64, seed=2).points
                for transform in (*default_transforms(), NonlinearShear(amplitude=2.2, frequency=0.7)):
                    with self.subTest(dataset=name, transform=transform):
                        model, history, stats = fit(transform.encode(train), transform.encode(validation),
                                                    config, verbose=False)
                        save_checkpoint(path, model, transform, config, metadata={"dataset": name})
                        loaded, inverse, _ = load_checkpoint(path)
                        self.assertEqual(inverse, transform)
                        encoded = generate_samples(model, n=16, steps=4, seed=7)
                        restored = generate_samples(loaded, n=16, steps=4, seed=7)
                        np.testing.assert_array_equal(encoded, restored)
                        decoded = inverse.decode(restored.astype(np.float64))
                        self.assertEqual(decoded.shape, (16, 2))
                        self.assertTrue(np.isfinite(decoded).all())
                        self.assertTrue(np.isfinite(history[-1]["validation_loss"]))
                        self.assertGreater(stats["parameter_count"], 0)

    def test_invalid_sampler_and_config(self):
        for steps in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                integrate(ZeroVelocity(), torch.zeros(1, 2), steps=steps)
        with self.assertRaises(ValueError):
            integrate(ZeroVelocity(), torch.zeros(1, 2), solver="unknown")
        for kwargs in ({"steps": 0}, {"learning_rate": float("nan")}, {"seed": -1}, {"width": 0}):
            with self.assertRaises(ValueError):
                TrainingConfig(**kwargs)

    def test_legacy_checkpoint_rejected_with_retraining_message(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pt"
            torch.save({"format_version": 1}, path)
            with self.assertRaisesRegex(ValueError, "retrain"):
                load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
