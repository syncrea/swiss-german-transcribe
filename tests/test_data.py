import io

import numpy as np
import pytest
import soundfile

from sgt.filters import apply_filters, has_text, length_fits, not_in, rate_fits, unique
from sgt.pack import Audio, audio_hash, batches_by_length, read_list, to_pcm16k, write_pack


def clip(seconds=5.0, text="Guten Tag zusammen", audio="x"):
    return {"id": audio, "samples": int(seconds * 16_000), "text": text, "audio": audio}


@pytest.mark.parametrize(("seconds", "fits"), [(0.99, False), (1, True), (30, True), (30.01, False)])
def test_length(seconds, fits):
    assert length_fits(clip(seconds)) is fits


@pytest.mark.parametrize(("chars", "fits"), [(9, False), (10, True), (450, True), (451, False)])
def test_rate(chars, fits):
    assert rate_fits(clip(10, "a" * chars)) is fits


def test_no_text():
    assert not has_text(clip(text=" ... "))


def test_overlap_by_text_and_by_audio():
    keep = not_in([clip(text="Die Straße ist lang.", audio="test")])
    assert not keep(clip(text="die strasse ist lang", audio="other"))
    assert not keep(clip(text="Etwas anderes", audio="test"))
    assert keep(clip(text="Die Strasse ist nicht lang.", audio="other"))


def test_filters_report_each_step():
    rows = [clip(4, audio="a"), clip(4, audio="a"), clip(0.5, audio="b")]
    kept, report = apply_filters(rows, [("length", length_fits), ("duplicates", unique())])
    assert [r["audio"] for r in kept] == ["a"]
    assert [r["clips"] for r in report] == [3, 2, 1]


def test_pack_round_trip(tmp_path):
    clips = [({"id": str(n), "text": "t"}, np.arange(n, n + 50, dtype=np.int16)) for n in range(3)]
    assert write_pack("set", clips, tmp_path) == 3
    audio = Audio("set", tmp_path)
    for row, (_, pcm) in zip(read_list(tmp_path / "set.jsonl"), clips, strict=True):
        assert np.array_equal(audio.pcm(row), pcm)
        assert row["audio"] == audio_hash(pcm)


def test_decoding_keeps_16k_samples_and_resamples_others():
    pcm = (np.sin(np.arange(16_000) / 20) * 10_000).astype(np.int16)
    for rate, expected in ((16_000, 16_000), (32_000, 8_000)):
        encoded = io.BytesIO()
        soundfile.write(encoded, pcm, rate, format="FLAC")
        decoded = to_pcm16k(encoded.getvalue())
        assert len(decoded) == expected
        if rate == 16_000:
            assert np.array_equal(decoded, pcm)


def test_batches_hold_every_clip_once_and_stay_within_the_limit():
    rows = [clip(s, audio=str(s)) for s in (1, 9, 3, 30, 7, 2)]
    batches = list(batches_by_length(rows, max_seconds=30, max_clips=3))
    assert sorted(r["id"] for b in batches for r in b) == sorted(r["id"] for r in rows)
    assert all(max(r["samples"] for r in b) * len(b) <= 30 * 16_000 and len(b) <= 3 for b in batches)
