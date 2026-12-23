from sgt.transcribe import cut_at_end, score, sets_named


def test_cuts_at_the_first_end_token():
    assert cut_at_end([5, 6, 3, 2, 2], 3) == ([5, 6], True)
    assert cut_at_end([5, 6, 5, 6], 3) == ([5, 6, 5, 6], False)


def test_score_counts_empty_and_unfinished_and_splits_regions():
    rows = [
        {
            "text": "Guten Tag.",
            "hypothesis": "guten tag",
            "finished": True,
            "samples": 16_000,
            "region": "ZH",
        },
        {"text": "Guten Tag.", "hypothesis": "...", "finished": False, "samples": 16_000, "region": "BE"},
    ]
    result = score(rows, "de")
    assert (result["error_rate"], result["empty"], result["unfinished"]) == (50.0, 1, 1)
    assert result["regions"] == {"BE": 100.0, "ZH": 0.0}


def test_one_clip_that_repeats_itself_does_not_decide():
    rows = [
        {"text": "a b", "hypothesis": "x " * 50, "finished": False, "samples": 16_000},
        {"text": "a b", "hypothesis": "a b", "finished": True, "samples": 16_000},
    ]
    assert score(rows, "de")["error_rate"] == 1250.0
    assert score(rows, "de")["capped_wer"] == 50.0


def test_chinese_is_scored_by_character():
    row = {"text": "你好吗", "hypothesis": "你好", "finished": True, "samples": 16_000}
    assert score([row], "zh")["metric"] == "CER"
    assert score([row], "zh")["error_rate"] == 33.33


def test_names_of_sets():
    assert sets_named(["asgdts-512", "fleurs-fr"]) == [
        ("asgdts-512", "asgdts", "de"),
        ("fleurs-fr", "fleurs-fr", "fr"),
    ]
    assert len(sets_named(["fleurs"])) == 14
