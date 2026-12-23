"""Cuts long speech into clips at its quietest moments."""

from itertools import pairwise

import numpy as np

from sgt.pack import RATE

HOP = RATE // 50  # 20 ms
SMOOTH = 15  # hops: a pause must last about 0.3 s to count as deep


def loudness(pcm: np.ndarray) -> np.ndarray:
    """Smoothed level in dB for every 20 ms."""
    frames = pcm[: len(pcm) // HOP * HOP].reshape(-1, HOP).astype(np.float32)
    power = (frames**2).mean(axis=1)
    return 10 * np.log10(np.convolve(power, np.ones(SMOOTH) / SMOOTH, mode="same") + 1)


def cuts(level: np.ndarray, shortest: float, longest: float) -> list[int]:
    """The hops to cut at: each time the quietest one between the shortest and the longest clip length (seconds)."""
    low, high = round(shortest * RATE / HOP), round(longest * RATE / HOP)
    found, start = [], 0
    while len(level) - start > high:
        # the rest must not become shorter than the shortest clip
        end = min(start + high, len(level) - low)
        found.append(start + low + int(level[start + low : end].argmin()))
        start = found[-1]
    return found


def split_speech(
    pcm: np.ndarray, shortest: float = 3.0, longest: float = 16.0
) -> list[tuple[int, np.ndarray]]:
    """(start in samples, clip) one after the other; together they are the whole speech."""
    edges = [0, *(hop * HOP for hop in cuts(loudness(pcm), shortest, longest)), len(pcm)]
    return [(a, pcm[a:b]) for a, b in pairwise(edges)]
