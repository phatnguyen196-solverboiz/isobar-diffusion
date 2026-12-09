from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch

from .data import IDW, REGIMES, simulate
from .diffusion import Denoiser, complete, diffusion_loss, schedule


def generator(seed):
    return torch.Generator().manual_seed(seed)


def train(steps, batch_size, seed, path):
    torch.manual_seed(seed)
    data_rng = generator(seed + 10_001)
    noise_rng = generator(seed + 20_001)
    interpolate = IDW()
    alpha_bars = schedule()
    model = Denoiser()
    ema = deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    losses = []
    start = perf_counter()
    for step in range(1, steps + 1):
        batch = simulate(batch_size, "mixed", data_rng, interpolate)
        optimizer.zero_grad(set_to_none=True)
        loss = diffusion_loss(model, batch, noise_rng, alpha_bars)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for average, trained in zip(ema.parameters(), model.parameters()):
                average.lerp_(trained, max(0.02, 1 / step))
        losses.append(float(loss.detach()))
        if step % 50 == 0 or step == steps:
            average_loss = sum(losses[-50:]) / len(losses[-50:])
            print(f"Update {step:4}/{steps} | recent velocity MSE {average_loss:.4f}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    stats = {
        "format": 1,
        "width": model.width,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "seed": seed,
        "updates": steps,
        "batch_size": batch_size,
        "examples_generated": steps * batch_size,
        "first_loss": sum(losses[:25]) / len(losses[:25]),
        "last_loss": sum(losses[-25:]) / len(losses[-25:]),
        "train_seconds": round(perf_counter() - start, 2),
        "torch_version": str(torch.__version__),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"state_dict": ema.state_dict(), "stats": stats}, temporary)
    temporary.replace(path)
    return stats


def load(path):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    stats = checkpoint["stats"]
    if stats["format"] != 1:
        raise ValueError("Unsupported checkpoint format")
    model = Denoiser(width=stats["width"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), stats


def samples(model, batch, draws, steps, seed):
    rng = generator(seed + 2_000_001)
    chunks = []
    for start in range(0, batch.baseline.size(0), 4):
        selection = slice(start, start + 4)
        chunks.append(complete(model, batch.baseline[selection], batch.known[selection], draws, steps, rng))
    return torch.cat(chunks)


def predict(model, regime, count, draws, steps, seed):
    batch = simulate(count, regime, generator(seed + 1_000_001), IDW())
    return batch, samples(model, batch, draws, steps, seed)


def describe(batch, posterior):
    levels = posterior.new_tensor([0.10, 0.90])
    lower, upper = torch.quantile(posterior, levels, dim=1)
    mean = posterior.mean(1)
    width = upper - lower
    missing = ~batch.known
    error = mean - batch.truth
    baseline_error = batch.baseline - batch.truth
    covered = (batch.truth >= lower) & (batch.truth <= upper)
    axis = posterior.shape[1]
    positions = torch.arange(1, axis + 1, dtype=posterior.dtype)[None, :, None, None, None]
    pair_term = ((2 * positions - axis - 1) * posterior.sort(dim=1).values).sum(1) / axis**2
    crps = (posterior - batch.truth[:, None]).abs().mean(1) - pair_term
    retained_error = torch.where(batch.known[:, None], posterior - batch.truth[:, None], 0).abs().max()
    metric = {
        "fields": batch.truth.shape[0],
        "hidden_cells": int(missing.sum()),
        "idw_rmse": float(baseline_error[missing].square().mean().sqrt()),
        "diffusion_rmse": float(error[missing].square().mean().sqrt()),
        "idw_crps": float(baseline_error[missing].abs().mean()),
        "diffusion_crps": float(crps[missing].mean()),
        "coverage_80": float(covered[missing].float().mean()),
        "mean_interval_width": float(width[missing].mean()),
        "max_observed_error": float(retained_error),
    }
    return metric, mean, width


def visual_cases(regime, batch, posterior, mean, width, limit=3):
    def values(grid):
        return [round(value, 4) for value in grid.flatten().tolist()]

    examples = []
    for i in range(min(limit, batch.truth.shape[0])):
        missing = ~batch.known[i]
        examples.append({
            "name": f"{regime.capitalize()} outage {i + 1}",
            "regime": regime,
            "known": batch.known[i].int().flatten().tolist(),
            "observed": values(batch.observed[i]),
            "truth": values(batch.truth[i]),
            "baseline": values(batch.baseline[i]),
            "mean": values(mean[i]),
            "width": values(width[i]),
            "diffusion_rmse": round(float((mean[i] - batch.truth[i])[missing].square().mean().sqrt()), 4),
            "idw_rmse": round(float((batch.baseline[i] - batch.truth[i])[missing].square().mean().sqrt()), 4),
            "samples": [values(grid) for grid in posterior[i, :6]],
        })
    return examples


def evaluate(model, stats, count, draws, steps, seed, regimes=REGIMES):
    summary = {"training": stats, "evaluation": {"seed": seed, "draws": draws, "sampling_steps": steps}}
    metrics = {}
    examples = []
    for regime in regimes:
        start = perf_counter()
        batch, posterior = predict(model, regime, count, draws, steps, seed)
        metric, mean, width = describe(batch, posterior)
        metrics[regime] = metric
        examples.extend(visual_cases(regime, batch, posterior, mean, width))
        print(
            f"{regime:10} RMSE {metric['idw_rmse']:.4f} -> {metric['diffusion_rmse']:.4f} | "
            f"CRPS {metric['idw_crps']:.4f} -> {metric['diffusion_crps']:.4f} | "
            f"80% interval coverage {100 * metric['coverage_80']:.1f}% | {perf_counter() - start:.1f}s",
            flush=True,
        )
    return {**summary, "metrics": metrics, "examples": examples}
