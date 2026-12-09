from dataclasses import dataclass
from math import pi

import torch


SIZE = 16
REGIMES = ("scattered", "block")


def coordinates(size=SIZE):
    axis = torch.linspace(-1, 1, size)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    return x, y


def fields(count, rng):
    """Synthetic fronts, gradients, and turbulent-looking smooth anomalies."""
    x, y = coordinates()
    x, y = x[None, None], y[None, None]

    def uniform(low, high):
        return low + (high - low) * torch.rand(count, 1, 1, 1, generator=rng)

    angle = uniform(-pi, pi)
    along = x * angle.cos() + y * angle.sin()
    across = -x * angle.sin() + y * angle.cos()
    grid = uniform(-0.20, 0.20) + uniform(-0.30, 0.30) * along + uniform(-0.26, 0.26) * across
    grid = grid + uniform(0.23, 0.52) * torch.tanh((along - uniform(-0.58, 0.58)) * uniform(2.5, 5.5))
    grid = grid + uniform(0.12, 0.28) * torch.cos(across * uniform(2.2, 4.2) + uniform(-pi, pi))
    for _ in range(2):
        radius = (x - uniform(-0.83, 0.83)).square() + (y - uniform(-0.83, 0.83)).square()
        grid = grid + uniform(-0.52, 0.52) * (-radius / uniform(0.08, 0.27)).exp()
    return grid.clamp(-1, 1)


def masks(count, regime, rng):
    """True marks a recorded cell. Each case hides exactly one quarter of its cells."""
    if regime == "scattered":
        missing = torch.rand(count, SIZE * SIZE, generator=rng).topk(SIZE * SIZE // 4, dim=1).indices
        known = torch.ones(count, SIZE * SIZE, dtype=torch.bool)
        return known.scatter_(1, missing, False).view(count, 1, SIZE, SIZE)
    if regime == "block":
        width = SIZE // 2
        starts = torch.randint(0, SIZE - width + 1, (count, 2), generator=rng)
        axis = torch.arange(SIZE)
        x = axis[None, None, :] - starts[:, 0, None, None]
        y = axis[None, :, None] - starts[:, 1, None, None]
        return (~((x >= 0) & (x < width) & (y >= 0) & (y < width))).unsqueeze(1)
    raise ValueError(f"Unknown mask regime {regime}")


class IDW:
    """Inverse-distance squared interpolation with an exact observed-value constraint."""

    def __init__(self):
        x, y = coordinates()
        points = torch.stack((x.flatten(), y.flatten()), dim=-1)
        squared = (points[:, None] - points[None, :]).square().sum(dim=-1)
        self.weights = torch.where(squared > 0, squared.reciprocal(), torch.zeros_like(squared))

    def __call__(self, observed, known):
        keep = known.flatten(1).to(observed.dtype)
        if not torch.all(keep.any(dim=1)):
            raise ValueError("Every field needs at least one recorded cell")
        visible = torch.where(known, observed, 0).flatten(1)
        weights = self.weights.to(device=observed.device, dtype=observed.dtype)
        estimate = (visible @ weights) / (keep @ weights).clamp_min(1e-8)
        return torch.where(known, observed, estimate.reshape_as(observed))


@dataclass(frozen=True)
class Outages:
    truth: torch.Tensor
    known: torch.Tensor
    baseline: torch.Tensor

    @property
    def observed(self):
        return torch.where(self.known, self.truth, 0)


def simulate(count, regime, rng, interpolate):
    truth = fields(count, rng)
    if regime == "mixed":
        scattered_count = count // 2
        known = torch.cat((masks(scattered_count, "scattered", rng), masks(count - scattered_count, "block", rng)))
    else:
        known = masks(count, regime, rng)
    return Outages(truth, known, interpolate(truth, known))
