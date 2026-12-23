from collections import Counter
from pathlib import Path

import pytest

from sgt.pack import read_list
from sgt.text import cer, clean_label, normalize, wer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Die Straße, bitte!", "die strasse bitte"),
        ("  Zwei\u00a0 Wörter\n", "zwei wörter"),
        ("Drei-Jahres-Vertrag", "drei jahres vertrag"),
        ("u\u0308ber", "über"),  # decomposed ü
        ("«Um 3.5 Uhr»", "um 3 5 uhr"),
        ("...", ""),
    ],
)
def test_normalize(text, expected):
    assert normalize(text) == expected


def test_wer_of_the_published_example():
    """The Cohere Swiss German model card gives 44 % for this pair, so a hyphen separates words."""
    reference = "Kurz darauf unterzeichnete Robinson einen neuen Drei-Jahres-Vertrag."
    hypothesis = "Kurz darauf hat Robinson einen neuen Dreijahresvertrag unterzeichnet."
    assert round(wer([(reference, hypothesis)])) == 44


def test_wer_is_over_the_corpus():
    assert wer([("a", "b"), ("a b c", "a b c")]) == 25
    assert wer([("a b", "")]) == 100
    assert wer([("a", "a b c")]) == 200


def test_cer_ignores_spaces():
    assert cer([("今天 天气", "今天天气")]) == 0
    assert cer([("abcd", "abxd")]) == 25


def test_clean_label_keeps_case_and_punctuation():
    assert clean_label(" Größe:  \u201eJa\u201c, u\u0308ber ") == "Grösse: \u201eJa\u201c, über"


def test_word_counts_match_the_published_regions():
    """The published per-region WERs are fractions of 99, 412 and 512 words."""
    clips = Path("data/packed/asgdts.jsonl")
    if not clips.exists():
        pytest.skip("ASGDTS is not prepared")

    words = Counter()
    for row in read_list(clips):
        words[row["region"]] += len(normalize(row["text"]).split())
    assert (words["NW"], words["GL"], words["FR"]) == (99, 412, 512)
