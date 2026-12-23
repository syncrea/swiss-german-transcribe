"""Text: how transcripts are normalized for scoring, how labels are cleaned, and the error rates."""

import re
import unicodedata
from collections.abc import Iterable, Sequence

from rapidfuzz.distance import Levenshtein

_NOT_WORD = re.compile(r"[^\w\s]|_")
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """The normalization of the published Swiss German models, so that error rates compare.

    NFC, lower case, ß to ss, punctuation removed, whitespace collapsed. A punctuation mark becomes a space
    ("Drei-Jahres-Vertrag" is three words): only so do the word counts match the published per-region numbers.
    Numbers are not expanded: "3" against "drei" is an error.
    """
    text = unicodedata.normalize("NFC", text).lower().replace("ß", "ss")
    return _SPACE.sub(" ", _NOT_WORD.sub(" ", text)).strip()


def clean_label(text: str) -> str:
    """A training label: NFC, Swiss spelling (ss for ß), whitespace collapsed. Case and punctuation stay."""
    text = unicodedata.normalize("NFC", text).replace("ß", "ss").replace("ẞ", "SS")
    return _SPACE.sub(" ", text).strip()


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(edits, reference words) after normalization."""
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    return Levenshtein.distance(ref, hyp), len(ref)


def char_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(edits, reference characters) after normalization, without spaces."""
    ref, hyp = normalize(reference).replace(" ", ""), normalize(hypothesis).replace(" ", "")
    return Levenshtein.distance(ref, hyp), len(ref)


def error_rate(counts: Iterable[tuple[int, int]]) -> float:
    """Corpus-level rate in percent: all edits over all reference units."""
    counts = list(counts)
    total = sum(n for _, n in counts)
    return 100 * sum(e for e, _ in counts) / total if total else float("nan")


def wer(pairs: Sequence[tuple[str, str]]) -> float:
    """Corpus WER in percent of (reference, hypothesis) pairs."""
    return error_rate(word_errors(r, h) for r, h in pairs)


def cer(pairs: Sequence[tuple[str, str]]) -> float:
    """Corpus CER in percent of (reference, hypothesis) pairs."""
    return error_rate(char_errors(r, h) for r, h in pairs)
