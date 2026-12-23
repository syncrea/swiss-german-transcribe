import numpy as np

from sgt.pack import RATE
from sgt.split import split_speech


def test_cuts_in_the_pauses_and_loses_nothing():
    noise = np.random.default_rng(1).normal(0, 3000, 40 * RATE)
    for second in (10, 21, 33):
        noise[second * RATE : second * RATE + RATE // 2] = 0
    pcm = noise.astype(np.int16)
    clips = split_speech(pcm)
    assert np.array_equal(np.concatenate([clip for _, clip in clips]), pcm)
    starts = [start / RATE for start, _ in clips[1:]]
    assert all(any(s <= start <= s + 0.5 for s in (10, 21, 33)) for start in starts)
    assert all(3 <= len(clip) / RATE <= 16 for _, clip in clips)


def test_short_speech_stays_whole():
    pcm = np.ones(5 * RATE, dtype=np.int16)
    assert [len(clip) for _, clip in split_speech(pcm)] == [len(pcm)]
