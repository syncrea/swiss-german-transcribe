from pathlib import Path

import pytest
import torch

from sgt.average import average, shares


def test_shares_sum_to_one():
    assert shares(["a/b=1", "c=3"]) == [(Path("a/b"), 0.25), (Path("c"), 0.75)]


def test_weighted_mean_leaves_counters_alone():
    first = {"w": torch.tensor([0.0, 4.0]), "n": torch.tensor(3)}
    second = {"w": torch.tensor([4.0, 0.0]), "n": torch.tensor(9)}
    result = average([(first, 0.25), (second, 0.75)])
    assert torch.equal(result["w"], torch.tensor([3.0, 1.0]))
    assert result["n"] == 3


def test_refuses_different_models():
    with pytest.raises(ValueError):
        average([({"a": torch.ones(1)}, 0.5), ({"b": torch.ones(1)}, 0.5)])
