"""Against learning the training clips by heart: hidden pieces of audio, and a running average of the weights."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch

BANDS, BAND_WIDTH = 2, 27  # of 128 mel bands
PAUSES, PAUSE_FRAMES, PAUSE_SHARE = 5, 40, 0.05  # of 10 ms frames; each at most this share of the clip


def spec_augment(features: torch.Tensor, lengths: torch.Tensor, random: torch.Generator) -> torch.Tensor:
    """Sets random mel bands and random moments of each clip to 0, the features' mean. (clips, frames, bands)"""

    def number(limit: int) -> int:
        return int(torch.randint(0, max(1, limit + 1), (), generator=random))

    features = features.clone()
    for clip, length in zip(features, lengths.tolist(), strict=True):
        for _ in range(BANDS):
            width = number(BAND_WIDTH)
            start = number(clip.shape[1] - width)
            clip[:, start : start + width] = 0
        for _ in range(PAUSES):
            width = number(min(PAUSE_FRAMES, int(length * PAUSE_SHARE)))
            start = number(length - width)
            clip[start : start + width] = 0
    return features


class RunningAverage:
    """Exponential moving average of parameters."""

    def __init__(self, parameters: Iterable[torch.nn.Parameter], decay: float) -> None:
        self.parameters, self.decay, self.updates = list(parameters), decay, 0
        self.values = [p.detach().clone() for p in self.parameters]

    @torch.no_grad()
    def update(self) -> None:
        """Takes in the parameters' present values. The first updates count more, so that the start is forgotten."""
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        torch._foreach_lerp_(self.values, [p.detach() for p in self.parameters], 1 - decay)

    @contextmanager
    def applied(self) -> Iterator[None]:
        """The model has the averaged weights inside the block, and its own again after it."""
        own = [p.detach().clone() for p in self.parameters]
        with torch.no_grad():
            torch._foreach_copy_(self.parameters, self.values)
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self.parameters, own)
