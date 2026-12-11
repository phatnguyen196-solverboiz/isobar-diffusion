"""Calibrate an interval target at the field level."""

import torch

from .data import REGIMES
from .experiment import predict


def empirical_bounds(posterior):
    return torch.quantile(posterior, posterior.new_tensor([0.10, 0.90]), dim=1)


def field_scores(truth, known, lower, upper):
    """Find the smallest nonnegative expansion that covers 80% of each field's hidden cells."""
    expansion = torch.maximum(lower - truth, truth - upper).clamp_min(0)
    scores = []
    for field, hidden in zip(expansion, ~known):
        values = field[hidden]
        rank = (4 * values.numel() + 4) // 5
        scores.append(values.kthvalue(rank).values)
    return torch.stack(scores)


def split_padding(scores):
    """Take the finite-sample split-conformal order statistic without interpolation."""
    rank = (4 * (scores.numel() + 1) + 4) // 5
    if rank > scores.numel():
        raise ValueError("At least four calibration fields are required")
    return float(scores.kthvalue(rank).values)


def summary(truth, known, lower, upper):
    hidden = ~known
    hits = hidden & (lower <= truth) & (truth <= upper)
    successful_fields = 5 * hits.flatten(1).sum(1) >= 4 * hidden.flatten(1).sum(1)
    return {
        "covered_cells": int(hits.sum()),
        "hidden_cells": int(hidden.sum()),
        "fields_covering_at_least_80": int(successful_fields.sum()),
        "fields": truth.shape[0],
        "mean_width": float((upper - lower)[hidden].mean()),
    }


def benchmark(model, training, calibration_cases, test_cases, draws, steps, calibration_seed, test_seed):
    metrics = {}
    for regime in REGIMES:
        calibration, calibration_draws = predict(model, regime, calibration_cases, draws, steps, calibration_seed)
        scores = field_scores(calibration.truth, calibration.known, *empirical_bounds(calibration_draws))
        padding = split_padding(scores)
        test, test_draws = predict(model, regime, test_cases, draws, steps, test_seed)
        lower, upper = empirical_bounds(test_draws)
        before = summary(test.truth, test.known, lower, upper)
        after = summary(test.truth, test.known, lower - padding, upper + padding)
        metrics[regime] = {"padding": padding, "raw": before, "calibrated": after}
        print(f"{regime:10} fields meeting target {before['fields_covering_at_least_80']}/{before['fields']} "
              f"-> {after['fields_covering_at_least_80']}/{after['fields']} | "
              f"mean width {before['mean_width']:.3f} -> {after['mean_width']:.3f}", flush=True)
    return {"training": training, "calibration_seed": calibration_seed, "calibration_cases": calibration_cases,
            "evaluation_seed": test_seed, "draws": draws, "sampling_steps": steps, "metrics": metrics}
