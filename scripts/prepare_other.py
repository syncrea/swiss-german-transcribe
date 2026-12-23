"""Packs the speech in other languages (scripts/fetch_other.py) as data/packed/other, with the human transcripts.

    uv run --with pyarrow==22.0.0 python scripts/prepare_other.py

The transcripts have no capitals and no punctuation: they are only to check those a model writes (`reference`).
"""

import tarfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet
from fetch_other import MLS, RAW

from sgt.pack import PACKED, hours, read_list, to_pcm16k, write_pack

ENGLISH_CLIPS = 2200  # as many as the others have

Encoded = tuple[dict, bytes]


def parquet_clips(file: Path, language: str, limit: int | None = None) -> Iterator[Encoded]:
    table = pyarrow.parquet.read_table(file, columns=["audio", "transcript"])
    for number, row in enumerate(table.slice(0, limit).to_pylist()):
        fields = {
            "id": f"{language}/{number}",
            "language": language,
            "text": "",
            "reference": row["transcript"],
        }
        yield fields, row["audio"]["bytes"]


def aishell_clips(folder: Path) -> Iterator[Encoded]:
    lines = (folder / "transcript/aishell_transcript_v0.8.txt").read_text(encoding="utf-8").splitlines()
    texts = {name: "".join(words) for name, *words in map(str.split, lines)}
    for archive in sorted((folder / "wav").glob("*.tar.gz")):
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                name = Path(member.name).stem
                if member.isfile() and name in texts:
                    fields = {"id": f"zh/{name}", "language": "zh", "text": "", "reference": texts[name]}
                    yield fields, tar.extractfile(member).read()


def encoded_clips() -> Iterator[Encoded]:
    for language, folder in MLS.items():
        (file,) = (RAW / "multilingual_librispeech" / folder).glob("*.parquet")
        yield from parquet_clips(file, language)
    (file,) = (RAW / "mls_eng_10k/data").glob("*.parquet")
    yield from parquet_clips(file, "en", ENGLISH_CLIPS)
    yield from aishell_clips(RAW / "AISHELL-1/data_aishell")


def decode(clip: Encoded) -> tuple[dict, np.ndarray]:
    return clip[0], to_pcm16k(clip[1])


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        write_pack("other", pool.map(decode, encoded_clips(), chunksize=32))
    rows = read_list(PACKED / "other.jsonl")
    for language in sorted({row["language"] for row in rows}):
        some = [row for row in rows if row["language"] == language]
        print(f"{language}: {len(some)} clips, {hours(some):.1f} h")
