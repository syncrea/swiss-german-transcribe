"""Packs the Swiss Parliaments Corpus from data/raw/spc_v2.zip and writes the lists for training.

    uv run python scripts/prepare_spc.py pack     # data/packed/spc.pcm, all clips; slow, needed once
    uv run python scripts/prepare_spc.py lists    # spc-train, spc-held (speakers not in training), and the report

The archive holds the clips as a tar inside the zip: both are read as a stream, nothing is unpacked to disk.
"""

import csv
import io
import json
import sys
import tarfile
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

from sgt.filters import apply_filters, has_text, length_fits, not_in, rate_fits, unique
from sgt.pack import PACKED, hours, read_list, to_pcm16k, write_list, write_pack
from sgt.text import clean_label, normalize

ARCHIVE = Path("data/raw/spc_v2.zip")
FOLDER = "SPC_2024710"  # the published version; `private/` has the same clips and more tables
MIN_IOU = 0.7  # how well text and audio were aligned
HELD_HOURS = 1.0
WORKERS = 16


def table(archive: zipfile.ZipFile, name: str) -> list[dict]:
    text = archive.read(f"{FOLDER}/{name}").decode("utf-8")
    return list(csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))


def encoded_clips(archive: zipfile.ZipFile) -> Iterator[tuple[str, bytes]]:
    """(file name, FLAC bytes) of all clips."""
    with archive.open(f"{FOLDER}/clips.tar") as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(".flac"):
                yield Path(member.name).name, tar.extractfile(member).read()


def pack() -> None:
    archive = zipfile.ZipFile(ARCHIVE)
    test = {row["path"]: row for row in table(archive, "test.tsv")}
    train = {row["path"]: row for row in table(archive, "train_all.tsv")}
    if test.keys() & train.keys():
        raise ValueError("the official splits share clips")
    rows = train | test
    unknown = 0

    def clips(pool: ProcessPoolExecutor) -> Iterator[tuple[dict, np.ndarray]]:
        nonlocal unknown
        for some in batched(encoded_clips(archive), 4096):  # `map` would read the whole archive at once
            known = [(name, data) for name, data in some if name in rows]
            unknown += len(some) - len(known)
            decoded = pool.map(to_pcm16k, [data for _, data in known], chunksize=32)
            for (name, _), pcm in zip(known, decoded, strict=True):
                row = rows[name]
                fields = {
                    "id": name.removesuffix(".flac"),
                    "text": row["sentence"],
                    "speaker": row["client_id"],
                    "iou": round(float(row["iou_estimate"]), 4),
                    "test": name in test,
                }
                yield fields, pcm

    with ProcessPoolExecutor(WORKERS) as pool:
        count = write_pack("spc", clips(pool))
    print(f"{count} clips packed of {len(rows)} in the table; {unknown} audio files in neither split")


def held_speakers(rows: list[dict], wanted_hours: float) -> set[str]:
    """Speakers with little audio each, until together they have the hours: varied, and little lost for training."""
    of_speaker = defaultdict(list)
    for row in rows:
        of_speaker[row["speaker"]].append(row)
    chosen, total = set(), 0.0
    for speaker, clips in sorted(of_speaker.items(), key=lambda item: (hours(item[1]), item[0])):
        if hours(clips) < 0.02:
            continue
        if total >= wanted_hours:
            break
        chosen.add(speaker)
        total += hours(clips)
    return chosen


def lists() -> None:
    rows = read_list(PACKED / "spc.jsonl")
    for row in rows:
        row["text"] = clean_label(row["text"])
    asgdts, spc_test = read_list(PACKED / "asgdts.jsonl"), [row for row in rows if row["test"]]
    fit, report = apply_filters(
        rows,
        [
            ("not an official test clip", lambda row: not row["test"]),
            (f"alignment at least {MIN_IOU}", lambda row: row["iou"] >= MIN_IOU),
            ("has text", has_text),
            ("1 to 30 s", length_fits),
            ("1 to 45 characters per second", rate_fits),
            ("not in ASGDTS", not_in(asgdts)),
            ("not in the SPC test set", not_in(spc_test)),
            ("audio only once", unique()),
        ],
    )
    speakers = held_speakers(fit, HELD_HOURS)
    held = [row for row in fit if row["speaker"] in speakers]
    held_texts = {normalize(row["text"]) for row in held}
    train = [
        row for row in fit if row["speaker"] not in speakers and normalize(row["text"]) not in held_texts
    ]
    write_list(PACKED / "spc-held.jsonl", held)
    write_list(PACKED / "spc-train.jsonl", train)
    report += [
        {"step": "held out", "clips": len(held), "hours": round(hours(held), 2), "speakers": len(speakers)},
        {"step": "training", "clips": len(train), "hours": round(hours(train), 2)},
    ]
    print(*map(json.dumps, report), sep="\n")


if __name__ == "__main__":
    {"pack": pack, "lists": lists}[sys.argv[1]]()
