"""Sine waves, the three splits and the one-step shift; each example is one whole sequence, so no windows can leak across splits."""

import math
from dataclasses import dataclass

import numpy as np
import torch



AMPLITUDE = (0.5, 1.5)
OMEGA = (0.05, 0.25)
PHASE = (0.0, 2 * math.pi)


SPLITS = {
    "train":  {"count": 1000, "length": 64, "seed": 101},
    "val":    {"count": 200,  "length": 64, "seed": 202},
    "test":   {"count": 200,  "length": 64, "seed": 303},
    "len_32": {"count": 200,  "length": 32, "seed": 404},
    "len_96": {"count": 200,  "length": 96, "seed": 505},
}



@dataclass(frozen=True)
class Split:
    """raw [N, L+1], inputs x [N, L], targets y [N, L] and wave settings [N] each."""

    raw: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor

    amplitude: torch.Tensor
    omega: torch.Tensor
    phase: torch.Tensor



def sine_wave(amplitude, omega, phase, length):
    """amplitude * sin(omega * t + phase) for t = 0..length-1; shape [length] or [N, length]."""
    t = torch.arange(length, dtype=torch.float64)

    return (amplitude * torch.sin(omega * t + phase)).float()



def shift_by_one(raw):
    """raw [N, L+1] -> inputs x[0..L-1] [N, L] and targets x[1..L] [N, L]."""
    return raw[:, :-1], raw[:, 1:]



def make_split(name):
    """Build one Split from its recorded seed; name is a key of SPLITS."""
    spec = SPLITS[name]
    rng = np.random.default_rng(spec["seed"])

    amplitude, omega, phase = (
        torch.from_numpy(rng.uniform(low, high, size=(spec["count"], 1)))
        for low, high in (AMPLITUDE, OMEGA, PHASE)
    )

    raw = sine_wave(amplitude, omega, phase, spec["length"] + 1)
    x, y = shift_by_one(raw)

    return Split(
        raw, x, y,
        amplitude[:, 0].float(), omega[:, 0].float(), phase[:, 0].float(),
    )
