"""Which clips are fit for training: length, speaking rate, and nothing that is in a test set."""

from collections.abc import Callable, Iterable

from sgt.pack import hours, seconds
from sgt.text import normalize

MIN_SECONDS, MAX_SECONDS = 1.0, 30.0
MIN_RATE, MAX_RATE = 1.0, 45.0  # characters per second


def has_text(row: dict) -> bool:
    """Has at least one letter or digit to learn."""
    return bool(normalize(row["text"]))


def length_fits(row: dict) -> bool:
    """1 to 30 seconds."""
    return MIN_SECONDS <= seconds(row) <= MAX_SECONDS


def rate_fits(row: dict) -> bool:
    """1 to 45 characters per second: outside, text and audio do not belong together."""
    return MIN_RATE <= len(row["text"]) / seconds(row) <= MAX_RATE


def not_in(tests: Iterable[dict]) -> Callable[[dict], bool]:
    """Neither the audio nor the normalized text of a clip is in the test clips."""
    tests = list(tests)
    audio = {row["audio"] for row in tests}
    texts = {normalize(row["text"]) for row in tests}
    return lambda row: row["audio"] not in audio and normalize(row["text"]) not in texts


def unique() -> Callable[[dict], bool]:
    """Keeps the first of clips with the same audio."""
    seen: set[str] = set()

    def first(row: dict) -> bool:
        if row["audio"] in seen:
            return False
        seen.add(row["audio"])
        return True

    return first


def apply_filters(
    rows: list[dict], filters: list[tuple[str, Callable[[dict], bool]]]
) -> tuple[list[dict], list[dict]]:
    """Runs the filters in order. Returns the clips left and, per step, how many clips and hours are left."""
    report = [{"step": "all", "clips": len(rows), "hours": round(hours(rows), 2)}]
    for name, keep in filters:
        rows = [row for row in rows if keep(row)]
        report.append({"step": name, "clips": len(rows), "hours": round(hours(rows), 2)})
    return rows, report
