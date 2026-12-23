"""Averages the weights of checkpoints of the same model.

    uv run python -m sgt.average runs/<name>/best models/base=1 runs/a/best=1 runs/b/best=2

The numbers are shares, brought to a sum of 1. Fine-tuned models averaged with each other and with the model they come
from generalize better than each alone.
"""

import sys
from pathlib import Path

import torch

from sgt.model import load_model, load_processor, save_model


def shares(arguments: list[str]) -> list[tuple[Path, float]]:
    """(checkpoint, its part of the whole) from `path=number`."""
    pairs = [(Path(path), float(number)) for path, _, number in (a.rpartition("=") for a in arguments)]
    total = sum(number for _, number in pairs)
    return [(path, number / total) for path, number in pairs]


def average(states: list[tuple[dict[str, torch.Tensor], float]]) -> dict[str, torch.Tensor]:
    """The weighted mean of every floating point tensor; others from the first."""
    first = states[0][0]
    if any(state.keys() != first.keys() for state, _ in states):
        raise ValueError("the checkpoints have different tensors")
    return {
        key: sum(state[key].float() * part for state, part in states) if value.is_floating_point() else value
        for key, value in first.items()
    }


if __name__ == "__main__":
    parts = shares(sys.argv[2:])
    model = load_model(parts[0][0])
    states = [(load_model(path).cpu().state_dict(), part) for path, part in parts]
    model.load_state_dict(average(states))
    save_model(model, load_processor(), Path(sys.argv[1]))
    print(*(f"{part:.3f} {path}" for path, part in parts), sep="\n")
