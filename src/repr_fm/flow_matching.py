"""Straight-line conditional flow matching and fixed-step ODE sampling.

For independent noise e ~ N(0, I) and encoded data z, sample t ~ U[0, 1):
    x_t = (1 - t) e + t z,   u_t = z - e.
Minimize E[sum((v_theta(x_t, t) - u_t)**2)] (sum over coordinates).
This is the zero-terminal-noise limit of the conditional OT path in
https://arxiv.org/abs/2210.02747. It does not compute minibatch OT couplings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor, nn

from repr_fm.transforms import Transform, Whitened, representation_spec, restore_representation


class VelocityMLP(nn.Module):
    """A 2D velocity field taking only (x1, x2, t) as input."""

    def __init__(self, width: int = 64, hidden_layers: int = 3):
        super().__init__()
        if width <= 0 or hidden_layers <= 0:
            raise ValueError("Invalid model dimensions")
        self.config = dict(width=width, hidden_layers=hidden_layers)
        layers: list[nn.Module] = []
        input_dim = 3
        for _ in range(hidden_layers):
            layers.extend((nn.Linear(input_dim, width), nn.SiLU()))
            input_dim = width
        layers.append(nn.Linear(width, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, points: Tensor, t: Tensor) -> Tensor:
        # points: (N, 2); t: (N, 1).
        return self.network(torch.cat((points, t), dim=-1))


def conditional_path(data: Tensor, noise: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """Return interpolated positions and their exact conditional velocities."""
    if data.shape != noise.shape or data.ndim != 2 or data.shape[1] != 2:
        raise ValueError("data and noise must both have shape (N, 2)")
    if t.shape != (len(data), 1):
        raise ValueError("t must have shape (N, 1)")
    return (1 - t) * noise + t * data, data - noise


def flow_matching_loss(model: nn.Module, data: Tensor, noise: Tensor, t: Tensor) -> Tensor:
    positions, target = conditional_path(data, noise, t)
    return (model(positions, t) - target).square().sum(dim=-1).mean()


@torch.inference_mode()
def integrate(model: nn.Module, initial: Tensor, *, steps: int = 400, solver: str = "heun") -> Tensor:
    """Integrate dx/dt = v(x,t) from 0 to 1; Heun uses 2 evaluations/step."""
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if solver not in ("euler", "heun"):
        raise ValueError("solver must be 'euler' or 'heun'")
    if initial.ndim != 2 or initial.shape[1] != 2:
        raise ValueError("initial must have shape (N, 2)")
    state = initial.clone()
    dt = 1.0 / steps
    for step in range(steps):
        t = state.new_full((len(state), 1), step / steps)
        velocity = model(state, t)
        proposal = state + dt * velocity
        if solver == "heun":
            next_t = state.new_full((len(state), 1), (step + 1) / steps)
            proposal = state + (dt / 2) * (velocity + model(proposal, next_t))
        state = proposal
    if not torch.isfinite(state).all():
        raise FloatingPointError("Nonfinite ODE samples; inspect training and sampler resolution")
    return state


@torch.inference_mode()
def generate_samples(
    model: VelocityMLP, *, n: int, seed: int = 123, steps: int = 400,
    solver: str = "heun", batch_size: int = 2048,
) -> np.ndarray:
    """Return encoded samples. A local CPU RNG preserves initial noise across devices/batches."""
    if n <= 0 or batch_size <= 0:
        raise ValueError("n and batch_size must be positive")
    device = next(model.parameters()).device
    rng = torch.Generator(device="cpu").manual_seed(seed)
    initial = torch.randn(n, 2, generator=rng)
    was_training = model.training
    model.eval()
    try:
        batches = [integrate(model, batch.to(device), steps=steps, solver=solver).cpu()
                   for batch in initial.split(batch_size)]
        return torch.cat(batches).numpy()
    finally:
        model.train(was_training)


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 5000
    batch_size: int = 512
    learning_rate: float = 1e-3
    width: int = 64
    hidden_layers: int = 3
    seed: int = 42
    log_every: int = 250
    validation_size: int = 4096
    device: str = "cpu"
    threads: int = 1
    grad_clip: float = 10.0

    def __post_init__(self) -> None:
        for name in ("steps", "batch_size", "width", "hidden_layers", "log_every", "validation_size", "threads"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.seed < 2**63 - 3:
            raise ValueError("seed must be between 0 and 2**63 - 4")
        if self.device not in ("cpu", "cuda", "mps"):
            raise ValueError("device must be cpu, cuda, or mps")
        for name in ("learning_rate", "grad_clip"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")


def _training_points(points: np.ndarray) -> Tensor:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Training/validation data must be finite nonempty arrays of shape (N, 2)")
    return torch.from_numpy(points.copy())


def fit(
    train: np.ndarray, validation: np.ndarray, config: TrainingConfig, *, verbose: bool = True,
) -> tuple[VelocityMLP, list[dict], dict]:
    """Fit on already encoded points; validation uses fixed noise, times, and points.

    Training indices, noise and times come from a separate local RNG. Therefore
    changing logging frequency or validation size cannot change training draws.
    Only the final fixed-budget model is returned; no best-checkpoint selection.
    """
    train_tensor, validation_tensor = _training_points(train), _training_points(validation)
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    # CPU is the reference reproducible backend; accelerators are optional.
    torch.use_deterministic_algorithms(config.device == "cpu")
    model = VelocityMLP(config.width, config.hidden_layers).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    train_rng = torch.Generator(device="cpu").manual_seed(config.seed + 1)
    validation_rng = torch.Generator(device="cpu").manual_seed(config.seed + 2)
    indices = torch.randperm(len(validation_tensor), generator=validation_rng)[:config.validation_size]
    fixed_data = validation_tensor[indices].to(config.device)
    fixed_noise = torch.randn(len(indices), 2, generator=validation_rng).to(config.device)
    fixed_times = torch.rand(len(indices), 1, generator=validation_rng).to(config.device)

    def validation_loss() -> float:
        model.eval()
        with torch.no_grad():
            value = float(flow_matching_loss(model, fixed_data, fixed_noise, fixed_times).item())
        model.train()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite validation loss")
        return value

    history = [{"step": 0, "train_loss": None, "validation_loss": validation_loss()}]
    accumulated, interval_steps = 0.0, 0
    started = time.perf_counter()
    for step in range(1, config.steps + 1):
        indices = torch.randint(len(train_tensor), (config.batch_size,), generator=train_rng)
        batch = train_tensor[indices].to(config.device)
        noise = torch.randn(config.batch_size, 2, generator=train_rng).to(config.device)
        times = torch.rand(config.batch_size, 1, generator=train_rng).to(config.device)
        optimizer.zero_grad(set_to_none=True)
        loss = flow_matching_loss(model, batch, noise, times)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        accumulated += loss.item()
        interval_steps += 1
        if step % config.log_every == 0 or step == config.steps:
            record = {"step": step, "train_loss": accumulated / interval_steps,
                      "validation_loss": validation_loss()}
            history.append(record)
            if verbose:
                print(f"step {step:6d}/{config.steps}: train={record['train_loss']:.5f} "
                      f"validation={record['validation_loss']:.5f}", flush=True)
            accumulated, interval_steps = 0.0, 0
    return model, history, {
        "training_seconds": time.perf_counter() - started,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "train_size": len(train_tensor), "validation_size": len(fixed_data),
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
    }


def save_checkpoint(
    path: Path, model: VelocityMLP, transform: Transform | Whitened, config: TrainingConfig,
    *, metadata: dict,
) -> None:
    """Store final weights and all inference parameters; optimizer resume is not included."""
    torch.save({
        "format_version": 3 if isinstance(transform, Whitened) else 2,
        "model_config": model.config,
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "representation": representation_spec(transform),
        "training_config": asdict(config),
        "metadata": metadata,
    }, path)


def load_checkpoint(path: Path, *, device: str = "cpu") -> tuple[VelocityMLP, Transform | Whitened, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") == 1:
        raise ValueError("Legacy Fourier-time checkpoint is incompatible with the raw-time MLP; retrain the model")
    if checkpoint.get("format_version") not in (2, 3):
        raise ValueError("Unsupported checkpoint format")
    model = VelocityMLP(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    transform = restore_representation(checkpoint["representation"])
    return model, transform, checkpoint
