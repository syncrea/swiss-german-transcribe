"""Packed audio: all clips of a set as 16 kHz mono 16-bit samples in one file, plus one JSON line per clip.

`<name>.pcm` holds the samples one clip after the other, `<name>.jsonl` the clips: `id`, `text`, `offset` and
`samples` (both in samples), and whatever else the set knows (region, speaker, language).
"""

import hashlib
import io
import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import soundfile
import soxr

RATE = 16_000
PACKED = Path("data/packed")


def to_pcm16k(encoded: bytes) -> np.ndarray:
    """Decodes an audio file's bytes (FLAC, WAV) to 16 kHz mono int16."""
    audio, rate = soundfile.read(io.BytesIO(encoded), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if rate != RATE:
        mono = soxr.resample(mono, rate, RATE, quality="HQ")
    return np.clip(np.round(mono * 32768), -32768, 32767).astype(np.int16)


def audio_hash(pcm: np.ndarray) -> str:
    """Identifies a clip by its samples, whatever its file's name or encoding was."""
    return hashlib.sha256(pcm.tobytes()).hexdigest()[:32]


def write_pack(name: str, clips: Iterable[tuple[dict, np.ndarray]], folder: Path = PACKED) -> int:
    """Writes the clips (their fields and samples) as they come. Returns how many."""
    folder.mkdir(parents=True, exist_ok=True)
    offset = count = 0
    pcm_part, list_part = folder / f"{name}.pcm.part", folder / f"{name}.jsonl.part"
    with pcm_part.open("wb") as pcm_file, list_part.open("w", encoding="utf-8") as list_file:
        for fields, pcm in clips:
            row = {**fields, "offset": offset, "samples": len(pcm), "audio": audio_hash(pcm)}
            list_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            pcm_file.write(pcm.tobytes())
            offset += len(pcm)
            count += 1
    pcm_part.rename(folder / f"{name}.pcm")
    list_part.rename(folder / f"{name}.jsonl")
    return count


def read_list(path: Path) -> list[dict]:
    """The rows of a JSON lines file."""
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def write_list(path: Path, rows: Iterable[dict]) -> None:
    """Writes rows as JSON lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


class Audio:
    """Reads clips out of a packed file."""

    def __init__(self, name: str, folder: Path = PACKED) -> None:
        self._path = folder / f"{name}.pcm"
        self._data: np.memmap | None = None

    def pcm(self, row: dict) -> np.ndarray:
        """The clip's int16 samples."""
        if self._data is None:  # opened on first use, so that each worker process has its own
            self._data = np.memmap(self._path, dtype=np.int16, mode="r")
        return np.asarray(self._data[row["offset"] : row["offset"] + row["samples"]])

    def waveform(self, row: dict) -> np.ndarray:
        """The clip as float32 between -1 and 1."""
        return self.pcm(row).astype(np.float32) / 32768


def seconds(row: dict) -> float:
    """A clip's length."""
    return row["samples"] / RATE


def hours(rows: Iterable[dict]) -> float:
    """The length of all clips together."""
    return sum(map(seconds, rows)) / 3600


def batches_by_length(rows: list[dict], max_seconds: float, max_clips: int) -> Iterator[list[dict]]:
    """Batches of clips of similar length, longest first, bounded by their padded length."""
    batch: list[dict] = []
    for row in sorted(rows, key=lambda r: -r["samples"]):
        if batch and (len(batch) == max_clips or seconds(batch[0]) * (len(batch) + 1) > max_seconds):
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch
