"""Packs audio of the Gemeinderat Zürich from data/raw/zurich_v1.zip, cut into clips. It has no transcripts.

    uv run python scripts/prepare_zurich.py 800    # about so many of the 1,208 hours, speeches chosen by hash

The speakers' names in the files' tags are not kept.
"""

import hashlib
import sys
import tarfile
import zipfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

from sgt.filters import MIN_SECONDS
from sgt.pack import PACKED, RATE, hours, read_list, to_pcm16k, write_pack
from sgt.split import split_speech

ARCHIVE = Path("data/raw/zurich_v1.zip")
ALL_HOURS = 1208
WORKERS = 12


def chosen(name: str, share: float) -> bool:
    """A share of all names, always the same ones."""
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) / 2**32 < share


def encoded_speeches(tar: tarfile.TarFile, share: float) -> Iterator[tuple[str, bytes]]:
    """(meeting/number, MP3 bytes) of the chosen speeches."""
    for member in tar:
        path = Path(member.name)
        if member.isfile() and path.suffix == ".mp3" and chosen(member.name, share):
            yield f"{path.parent.name}/{path.stem}", tar.extractfile(member).read()


def decode(speech: tuple[str, bytes]) -> list[tuple[dict, np.ndarray]] | None:
    """The clips of one speech, or None if the file cannot be read."""
    name, encoded = speech
    try:
        pcm = to_pcm16k(encoded)
    except RuntimeError:  # soundfile's LibsndfileError
        return None
    return [
        ({"id": f"{name}/{start // RATE}", "meeting": name.split("/")[0], "text": ""}, clip)
        for start, clip in split_speech(pcm)
        if len(clip) >= MIN_SECONDS * RATE
    ]


def main(wanted_hours: float) -> None:
    broken = 0

    def clips(pool: ProcessPoolExecutor, tar: tarfile.TarFile) -> Iterator[tuple[dict, np.ndarray]]:
        nonlocal broken
        for some in batched(encoded_speeches(tar, wanted_hours / ALL_HOURS), 256):
            for speech in pool.map(decode, some, chunksize=4):
                broken += speech is None
                yield from speech or []

    with (
        zipfile.ZipFile(ARCHIVE) as archive,
        archive.open("zurich_unlabeled.tar") as raw,
        tarfile.open(fileobj=raw, mode="r|") as tar,
        ProcessPoolExecutor(WORKERS) as pool,
    ):
        count = write_pack("zurich", clips(pool, tar))
    print(
        f"{count} clips, {hours(read_list(PACKED / 'zurich.jsonl')):.1f} h; {broken} speeches could not be read"
    )


if __name__ == "__main__":
    main(float(sys.argv[1]))
