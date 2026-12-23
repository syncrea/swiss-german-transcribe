"""Writes the training list of all sources: data/packed/mix.jsonl.

    uv run python scripts/make_mix.py <share of Zürich clips to drop> <copies of the other languages>

- Bern (`spc-train`), with the parliament's transcripts;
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


def main(drop: float, copies: int) -> None:
    tests = [*read_list(PACKED / "asgdts.jsonl"), *read_list(PACKED / "spc-held.jsonl")]
    zurich = labelled("zurich", "zurich-teacher.jsonl")
    limit = sorted(row["confidence"] for row in zurich)[int(drop * len(zurich))]
    zurich, report = apply_filters(
        zurich,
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
    print("Zürich", *map(json.dumps, report), sep="\n")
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
    bern = [{**row, "pack": "spc"} for row in read_list(PACKED / "spc-train.jsonl")]
    keep = ("id", "text", "pack", "language", "offset", "samples")
    mix = [{key: row[key] for key in keep if key in row} for row in [*bern, *zurich, *other * copies]]
    write_list(PACKED / "mix.jsonl", mix)
    print(f"mix: {len(mix)} clips, {hours(mix):.1f} h")


if __name__ == "__main__":
    main(float(sys.argv[1]), int(sys.argv[2]))
