# Effect of Representation on Generative Modeling

Mark Shkut and Filip Maksimov

Can a change of coordinates make a distribution harder to generate even when every point can be reconstructed exactly? We train the same small flow-matching network on three invertible representations of an eight-mode Gaussian mixture. We compare the decoded samples in the original coordinates and repeat the experiment with training-set ZCA whitening.

[Results and sample plot](artifacts/whitening/README.md) · [Per-seed metrics](artifacts/whitening/metrics.csv) · [Mode probabilities](artifacts/whitening/region_probabilities.csv)

## Run locally

From this folder, use Python 3.10+ and run the following commands on Linux or macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m repr_fm.experiment --datasets gaussian_ring --preprocessing raw zca --sampler-steps 400 800
```

This runs the main comparison with seeds 42, 43 and 44 and saves a new directory under `runs/`. To reproduce the frequency stress test, add `--representations high_frequency_shear`. For the two additional datasets, use `--datasets anisotropic_mixture two_moons` and `--sampler-steps 400`.

Run the tests with `python -m unittest discover -s tests`.

The experiments used Python 3.12.3, PyTorch 2.14.1+cpu, NumPy 2.5.5, and Matplotlib 3.11.2. The method follows [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747). The representation question is motivated by [Diffusion Transformers with Representation Autoencoders](https://arxiv.org/abs/2510.11690).

## Main results to inspect

- [Report, main table and interpretation](artifacts/whitening/README.md).
- [Raw vs ZCA quality on the Gaussian mixture](artifacts/whitening/quality_gaussian_ring.png): means and standard deviations across three seeds, 400 Heun steps.
- [Decoded samples on the Gaussian mixture](artifacts/whitening/samples_gaussian_ring.png): raw/ZCA, representative seed 42.
- [Coordinates before and after whitening](artifacts/whitening/coordinates_gaussian_ring.png).
- [All means and standard deviations](artifacts/whitening/summary.csv), [per-seed metrics](artifacts/whitening/metrics.csv), [inverse and covariance checks](artifacts/whitening/geometry.csv), [400/800-step check](artifacts/whitening/sampler_resolution.csv).
- Additional datasets: [anisotropic mixture](artifacts/whitening/quality_anisotropic_mixture.png) and [two moons](artifacts/whitening/quality_two_moons.png), with sample figures in the same folder.

The delivered tables contain 60 distinct training configurations and 84 evaluations.
All conditions have seeds 42, 43 and 44, 5,000 updates and 8,706 model parameters.
The main plots use 400 sampling steps; the 800-step measurements serve the sampler-resolution check on the Gaussian mixture.

## One-command workflow with whitening

```bash
uv run python -m repr_fm.experiment --preprocessing raw zca
```

This generates the data, checks inverses and training-only whitening, trains the
three main representations on all three datasets, evaluates decoded samples and
saves checkpoints, CSV/JSON tables and plots in a new `runs/experiment_*` folder.
Defaults are 20,000 train / 5,000 validation / 10,000 test points, 400 Heun steps,
and three training seeds. The high-frequency shear is an additional experiment
selected with `--representations high_frequency_shear`.

The exported results in `artifacts/whitening/` can be viewed without training.
The received `ready-to-send` bundle contains exported tables and figures; the full
whitening run directories, histories and checkpoints were not included. Running
the command above creates these locally. Existing runs made before whitening
are historical results and are not the source of the new ZCA figures.
