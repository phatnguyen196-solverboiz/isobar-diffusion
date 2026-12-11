# Isobar Diffusion

Isobar reconstructs gaps in synthetic sensor grids with a conditional diffusion model. Compare inverse-distance interpolation, the diffusion ensemble mean, and individual completions. The demo shows where the model places uncertainty and how that behavior changes when an entire region goes offline.

![Isobar showing a blocked sensor region, two reconstructions, reference values, and interval widths](results/preview.png)

Open [`results/demo.html`](results/demo.html) in your browser. Download the file or open it from a local checkout to enable the controls. It contains predictions from the trained checkpoint and runs without a server or network access. Switch between block and scattered outages or explore six draws from the selected field's ensemble.

## Run locally

Use Python 3.11 or later and a compatible PyTorch CPU wheel. The checked-in checkpoint contains the model weights and training metadata. The loader uses `weights_only=True`.

```sh
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python -m isobar sample --checkpoint results/isobar-demo.pt --regime block --html runs/sample.html
python -m isobar train --threads 1
python -m isobar evaluate --threads 1 --json runs/benchmark.json --html runs/demo.html
python -m isobar evaluate --threads 1 --sampling-steps 4 --json runs/benchmark-4-step.json
python -m unittest discover -s tests -v
```

`train` saves an exponential-moving-average checkpoint to `runs/isobar.pt`. `evaluate` tests that checkpoint on 32 held-out fields per outage regime, with the same hidden fraction and a common field seed for both regimes. Pass `--checkpoint results/isobar-demo.pt` to reproduce the saved benchmark without retraining. `sample --json runs/sample.json` exports individual reconstructions and the corresponding masks.

## Experiment design

1. **Simulator.** Each 16 × 16 field contains a rotated front, broad gradient, wave, and two local anomalies. Every example hides 64 cells. Either an 8 × 8 square fails, or 64 positions are sampled without replacement. Training generates a balanced mix of both masks. The evaluation data and sampling noise use random streams separate from training.
2. **Baseline and condition.** Inverse-distance squared interpolation fills the missing cells using the retained readings and keeps all observed values exact. The model receives this interpolated map, the observation mask, and horizontal and vertical coordinates.
3. **Denoiser.** The 75,233-parameter U-Net learns to generate a residual on top of the interpolant. It reads the noisy residual and sinusoidal time embedding, uses a cosine schedule across 64 training timesteps, and minimizes velocity prediction MSE on hidden cells. The residual target is `(field - interpolant) / 0.28`. Observed cells have zero residual throughout.
4. **Sampler.** Each completion starts from a separate Gaussian draw. An `η = 0` DDIM sampler projects the residual to zero at observed locations after each reverse update. It adds the final residual to the interpolant, clips missing values to the simulator's range, and preserves exact readings at observed locations.

The forward state is `sqrt(a) * residual + sqrt(1 - a) * noise`, where `a` is cumulative signal retention at the chosen timestep. The network learns `v = sqrt(a) * noise - sqrt(1 - a) * residual`. DDIM reconstructs the residual using `sqrt(a) * state - sqrt(1 - a) * v`, which stays stable even when the signal term approaches zero.

## Reference results

Seed 17, 420 updates, batch size 32, 16 draws per held-out field, and one CPU thread with PyTorch 2.14.1+cpu. Training took 49.2 seconds on the reference machine. The loss averaged 0.6102 over the first 25 updates and 0.1517 over the last 25.

| Outage | IDW RMSE ↓ | Diffusion RMSE ↓ | IDW CRPS ↓ | Diffusion CRPS ↓ | Coverage of nominal 80% interval | Mean interval width |
|---|---:|---:|---:|---:|---:|---:|
| Scattered | 0.1245 | **0.0211** | 0.1009 | **0.0104** | 75.0% | 0.045 |
| Block | 0.2649 | **0.1804** | 0.2083 | **0.0934** | 66.7% | 0.285 |

RMSE scores the ensemble mean at hidden cells. Continuous ranked probability score (CRPS) evaluates the full ensemble and reduces to absolute error for the deterministic baseline. The central 80% interval uses the empirical 10th and 90th percentiles. Its coverage is the fraction of target cells inside those bounds. Observed-cell error was exactly zero.

Reducing the sampler from 16 to 4 denoiser calls per draw raised scattered RMSE to **0.0241** and block RMSE to **0.1892**, with coverage falling to **67.0%** and **55.4%**, respectively. The default sampler's intervals also under-cover, especially in contiguous outages. This is an empirical check computed over spatially correlated cells in one synthetic benchmark. Deployment data would need its own held-out validation and uncertainty calibration.

The exact outputs are in [`results/benchmark.json`](results/benchmark.json) and [`results/benchmark-4-step.json`](results/benchmark-4-step.json).

## Field-level uncertainty calibration

```sh
python -m isobar calibrate --threads 1 --checkpoint results/isobar-demo.pt --json runs/calibration.json
```

The calibration target is to cover at least 80% of the missing cells in at least 80% of new fields from the same outage regime. Each calibration score is the smallest symmetric expansion of the original interval that covers 80% of one field's hidden cells. The score at rank `ceil(0.8 × (n + 1))` from `n` calibration fields becomes the common padding for that regime. This split-conformal construction requires exchangeability at the field level and allows spatial dependence within a field. [Angelopoulos and Bates, *A Gentle Introduction to Conformal Prediction*](https://arxiv.org/abs/2107.07511)

The reference audit uses 32 independent calibration fields and 32 test fields per regime. It reports how often test fields meet the coverage target, the pooled cell coverage, and the mean interval width. The guarantee concerns a fresh exchangeable field and averages over calibration sets. A single 32-field test is a separate empirical check. The original RMSE, CRPS, and demo still describe the uncalibrated ensemble. [Calibration results](results/calibration.json)

| Outage | Fields meeting target, raw | Fields meeting target, calibrated | Mean width, raw | Mean width, calibrated |
| --- | ---: | ---: | ---: | ---: |
| Scattered | 7/32 | 31/32 | 0.045 | 0.064 |
| Block | 13/32 | 27/32 | 0.285 | 0.611 |

The block intervals more than doubled in mean width to reach the field-level target on this run.

## Research notes

- The cosine noise schedule follows Nichol and Dhariwal. [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672)
- The sampler uses Song et al.'s deterministic DDIM update and Salimans and Ho's velocity parameterization. [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) · [Progressive Distillation for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2202.00512)
- RePaint motivates enforcing observed pixels during diffusion-based inpainting. Isobar learns a conditioned residual model for its synthetic task and anchors observations throughout sampling. [RePaint](https://arxiv.org/abs/2201.09865)
- The interpolation baseline uses Shepard-style inverse-distance weighting with a power of two. [A Two-Dimensional Interpolation Function for Irregularly-Spaced Data](https://doi.org/10.1145/800186.810616)
