"""Writes the training list of all sources: data/packed/<name>.jsonl.

    uv run python scripts/make_mix.py mix <share of the teacher's clips to drop> <copies of the other languages>
    uv run python scripts/make_mix.py mix-teacher 0.15 1 --bern-by-teacher

- Bern, with the parliament's transcripts (`spc-train`), or all its audio with the teacher's
  (runs/labels/spc-teacher.jsonl), without the official test clips and the held-out speakers;
- Zürich, with the teacher's transcripts (runs/labels/zurich-teacher.jsonl): the least confident share is dropped;
- other languages, with transcripts of the unchanged large model (runs/labels/other-large.jsonl), if they agree with the
  human ones. The model copies the audiobooks' style, often without punctuation: German like that is left out.
"""

import json
import sys
from collections import Counter
from pathlib import Path

from sgt.filters import apply_filters, has_text, length_fits, not_in, rate_fits, unique
from sgt.languages import SCORED_BY_CHARACTER
from sgt.pack import PACKED, hours, read_list, write_list
from sgt.text import char_errors, normalize, word_errors

LABELS = Path("runs/labels")
MAX_ERROR = 0.1  # against the human transcript
END_MARKS = (".", "!", "?", "。", "？", "！", "»", "“", '"')


def labelled(name: str, file: str) -> list[dict]:
    """The packed clips that were transcribed, with their new text."""
    labels = {row["id"]: row for row in read_list(LABELS / file)}
    rows = []
    for row in read_list(PACKED / f"{name}.jsonl"):
        if label := labels.get(row["id"]):
            finished, sure = label["finished"], label["confidence"]
            rows.append(
                {**row, "pack": name, "text": label["hypothesis"], "finished": finished, "confidence": sure}
            )
    return rows


def repeats_itself(row: dict) -> bool:
    """The same three words at least three times: a model that got stuck."""
    words = normalize(row["text"]).split()
    counts = Counter(zip(words, words[1:], words[2:], strict=False))
    return bool(counts) and max(counts.values()) >= 3


def punctuated_if_german(row: dict) -> bool:
    return row["language"] != "de" or row["text"].endswith(END_MARKS)


def agrees_with_human(row: dict) -> bool:
    errors = char_errors if row["language"] in SCORED_BY_CHARACTER else word_errors
    edits, length = errors(row["reference"], row["text"])
    return edits <= MAX_ERROR * length


def by_teacher(name: str, drop: float, tests: list[dict]) -> list[dict]:
    """The clips of a set whose transcripts by the teacher can be trusted."""
    rows = labelled(name, f"{name}-teacher.jsonl")
    limit = sorted(row["confidence"] for row in rows)[int(drop * len(rows))]
    rows, report = apply_filters(
        rows,
        [
            ("the teacher finished", lambda row: row["finished"]),
            ("has text", has_text),
            ("length", length_fits),
            ("speaking rate", rate_fits),
            ("does not repeat itself", lambda row: not repeats_itself(row)),
            (f"confidence at least {limit}", lambda row: row["confidence"] >= limit),
            ("not in the test sets", not_in(tests)),
            ("audio only once", unique()),
        ],
    )
    print(f"{name}, by the teacher", *map(json.dumps, report), sep="\n")
    return rows


def main(name: str, drop: float, copies: int, bern_by_teacher: bool) -> None:
    held = read_list(PACKED / "spc-held.jsonl")
    tests = [*read_list(PACKED / "asgdts.jsonl"), *held]
    zurich = by_teacher("zurich", drop, tests)
    other, report = apply_filters(
        labelled("other", "other-large.jsonl"),
        [
            ("the model finished", lambda row: row["finished"]),
            ("length", length_fits),
            ("German only if punctuated", punctuated_if_german),
            ("agrees with the human transcript", agrees_with_human),
            ("not in the test sets", not_in(tests)),
        ],
    )
    print("Other languages", *map(json.dumps, report), sep="\n")
    for language in sorted({row["language"] for row in other}):
        print(f"  {language}: {hours(r for r in other if r['language'] == language):.1f} h")
    if bern_by_teacher:
        speakers = {row["speaker"] for row in held}
        bern = [
            row
            for row in by_teacher("spc", drop, tests)
            if not row["test"] and row["speaker"] not in speakers
        ]
    else:
        bern = [{**row, "pack": "spc"} for row in read_list(PACKED / "spc-train.jsonl")]
    print(f"Bern: {len(bern)} clips, {hours(bern):.1f} h")
    keep = ("id", "text", "pack", "language", "offset", "samples")
    mix = [{key: row[key] for key in keep if key in row} for row in [*bern, *zurich, *other * copies]]
    write_list(PACKED / f"{name}.jsonl", mix)
    print(f"{name}: {len(mix)} clips, {hours(mix):.1f} h")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), "--bern-by-teacher" in sys.argv)
