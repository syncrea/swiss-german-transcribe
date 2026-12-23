"""Packs the evaluation sets: ASGDTS (split into the 512 clips to monitor and the 5,238 to report) and FLEURS.

ASGDTS comes from data/raw/asgdts_v1.zip, FLEURS from scripts/fetch_fleurs.py. Neither is ever trained on.
"""

import csv
import hashlib
import io
import sys
import tarfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sgt.languages import FLEURS
from sgt.pack import PACKED, hours, read_list, to_pcm16k, write_list, write_pack

RAW = Path("data/raw")
FLEURS_CLIPS = 100


def by_hash(name: str) -> str:
    """An order that depends on nothing but the name."""
    return hashlib.sha256(name.encode()).hexdigest()


def asgdts() -> None:
    archive = zipfile.ZipFile(RAW / "asgdts_v1.zip")
    table = io.StringIO(archive.read("Clickworker_Test_Set/all.tsv").decode("utf-8"))
    rows = {r["path"]: r for r in csv.DictReader(table, delimiter="\t", quoting=csv.QUOTE_NONE)}
    names, encoded = [], []
    with archive.open("Clickworker_Test_Set/clips.tar") as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
        for member in tar:
            if member.isfile():
                names.append(Path(member.name).name)
                encoded.append(tar.extractfile(member).read())

    def fields(name: str) -> dict:
        row = rows[name]
        return {
            "id": name.removesuffix(".flac"),
            "text": row["sentence"],
            "region": row["accent"],
            "speaker": row["client_id"],
        }

    with ProcessPoolExecutor(12) as pool:
        decoded = pool.map(to_pcm16k, encoded, chunksize=16)
        write_pack("asgdts", zip(map(fields, names), decoded, strict=True))
    packed = read_list(PACKED / "asgdts.jsonl")
    if not len(packed) == len(rows) == 5750:
        raise ValueError(f"expected 5750 clips, found {len(packed)}")
    order = sorted(packed, key=lambda r: by_hash(r["id"]))
    write_list(PACKED / "asgdts-512.jsonl", order[:512])
    write_list(PACKED / "asgdts-5238.jsonl", order[512:])
    # two clips of each region, chosen earlier for quick checks on the processor
    few = Path("scripts/asgdts-34.txt").read_text().split()
    by_id = {row["id"]: row for row in packed}
    write_list(PACKED / "asgdts-34.jsonl", [by_id[name] for name in few])
    print(f"ASGDTS: {len(packed)} clips, {hours(packed):.2f} h; monitored: {hours(order[:512]):.2f} h")


def fleurs(language: str) -> str:
    folder = RAW / "fleurs/data" / FLEURS[language]
    # columns: sentence id, file, raw text, normalized text, characters, samples, gender
    table = [line.split("\t") for line in (folder / "test.tsv").read_text(encoding="utf-8").splitlines()]
    # one recording of each sentence, at most 30 s, the first ones by hash
    chosen: dict[str, list[str]] = {}
    for row in sorted(table, key=lambda r: by_hash(r[1])):
        if int(row[5]) <= 30 * 16_000:
            chosen.setdefault(row[0], row)
    texts = {row[1]: row[2] for row in list(chosen.values())[:FLEURS_CLIPS]}

    def clips():
        with tarfile.open(folder / "audio/test.tar.gz", "r|gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if member.isfile() and name in texts:
                    fields = {"id": name, "text": texts[name], "language": language}
                    yield fields, to_pcm16k(tar.extractfile(member).read())

    count = write_pack(f"fleurs-{language}", clips())
    if count != len(texts):
        raise ValueError(f"FLEURS {language}: {len(texts)} clips chosen, {count} found")
    return f"FLEURS {language}: {count} clips"


if __name__ == "__main__":
    wanted = sys.argv[1:] or ["asgdts", "fleurs"]
    if "asgdts" in wanted:
        asgdts()
    if "fleurs" in wanted:
        with ProcessPoolExecutor(7) as pool:
            print(*pool.map(fleurs, FLEURS), sep="\n")
