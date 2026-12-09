import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import coordinates


TIME_STEPS = 64
RESIDUAL_SCALE = 0.28


class ResidualBlock(nn.Module):
    def __init__(self, channels, time_width):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(4, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1))
        self.time = nn.Linear(time_width, channels)
        self.second = nn.Sequential(nn.GroupNorm(4, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x, time):
        return x + self.second(self.first(x) + self.time(time)[:, :, None, None])


class Denoiser(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.width = width
        frequencies = (-math.log(10000) * torch.arange(16) / 15).exp()
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.register_buffer("coordinates", torch.stack(coordinates()).unsqueeze(0), persistent=False)
        self.time = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 64))
        self.stem = nn.Conv2d(5, width, 3, padding=1)
        self.encode = ResidualBlock(width, 64)
        self.down = nn.Conv2d(width, width * 2, 4, stride=2, padding=1)
        self.middle = nn.ModuleList(ResidualBlock(width * 2, 64) for _ in range(2))
        self.merge = nn.Conv2d(width * 3, width, 3, padding=1)
        self.decode = ResidualBlock(width, 64)
        self.out = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(), nn.Conv2d(width, 1, 3, padding=1))

    def forward(self, noisy, baseline, known, timesteps):
        phase = timesteps[:, None] * self.frequencies
        time = self.time(torch.cat((phase.sin(), phase.cos()), dim=-1))
        inputs = torch.cat((noisy, baseline, known.to(noisy.dtype), self.coordinates.expand(noisy.size(0), -1, -1, -1)), dim=1)
        skip = self.encode(self.stem(inputs), time)
        x = self.down(skip)
        for layer in self.middle:
            x = layer(x, time)
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        return self.out(self.decode(self.merge(torch.cat((x, skip), dim=1)), time))


def schedule():
    times = torch.linspace(0, 1, TIME_STEPS + 1, dtype=torch.float64)
    cosine = ((times + 0.008) / 1.008 * math.pi / 2).cos().square()
    betas = (1 - cosine[1:] / cosine[:-1]).clamp(0, 0.999)
    return (1 - betas).cumprod(dim=0).float()


def diffusion_loss(model, batch, rng, alpha_bars):
    missing = ~batch.known
    clean = torch.where(missing, (batch.truth - batch.baseline) / RESIDUAL_SCALE, 0)
    eps = torch.randn(clean.shape, generator=rng, device=clean.device)
    times = torch.randint(TIME_STEPS, (clean.size(0),), generator=rng, device=clean.device)
    alpha = alpha_bars[times, None, None, None]
    noisy = torch.where(missing, alpha.sqrt() * clean + (1 - alpha).sqrt() * eps, 0)
    velocity = alpha.sqrt() * eps - (1 - alpha).sqrt() * clean
    predicted = model(noisy, batch.baseline, batch.known, times)
    return (predicted - velocity).square()[missing].mean()


@torch.inference_mode()
def complete(model, baseline, known, draws, steps, rng):
    """DDIM with eta=0, initialized independently for each completion."""
    if not 2 <= steps <= TIME_STEPS:
        raise ValueError(f"Sampling steps must be between 2 and {TIME_STEPS}")
    if draws < 1:
        raise ValueError("Draws must be positive")
    batch = baseline.size(0)
    expanded = baseline.repeat_interleave(draws, dim=0)
    observed = known.repeat_interleave(draws, dim=0)
    alpha_bars = schedule().to(expanded.device)
    timesteps = torch.linspace(TIME_STEPS - 1, 0, steps).round().int().tolist()
    pairs = zip(timesteps, timesteps[1:] + [-1])
    state = torch.randn(expanded.shape, generator=rng, device=expanded.device)
    state = torch.where(observed, 0, state)
    for time, next_time in pairs:
        alpha = alpha_bars[time]
        times = torch.full((state.size(0),), time, device=state.device)
        v = model(state, expanded, observed, times)
        clean = alpha.sqrt() * state - (1 - alpha).sqrt() * v
        if next_time >= 0:
            eps = (1 - alpha).sqrt() * state + alpha.sqrt() * v
            next_alpha = alpha_bars[next_time]
            state = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * eps
            state = torch.where(observed, 0, state)
    finished = (expanded + RESIDUAL_SCALE * clean).clamp(-1, 1)
    finished = torch.where(observed, expanded, finished)
    return finished.reshape(batch, draws, *baseline.shape[1:])
