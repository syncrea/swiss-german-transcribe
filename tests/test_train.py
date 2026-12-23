import pytest
import torch

from sgt.train import learning_rate, training_mode, updates_of_epoch


def test_learning_rate_warms_up_and_ends_at_zero():
    factors = [learning_rate(step, 100, 0.1) for step in range(101)]
    assert factors[0] == pytest.approx(0.1)
    assert max(factors) == factors[9] == 1
    assert factors[100] == pytest.approx(0)


def test_an_epoch_has_each_clip_once_in_a_repeatable_order():
    rows = [{"id": n, "samples": (n * 37) % 101} for n in range(640)]
    updates = updates_of_epoch(rows, 32, 1)
    assert sorted(row["id"] for update in updates for row in update) == list(range(640))
    assert updates == updates_of_epoch(rows, 32, 1)
    assert updates != updates_of_epoch(rows, 32, 2)
    spread = [max(r["samples"] for r in u) - min(r["samples"] for r in u) for u in updates]
    assert max(spread) < 20


def test_batch_norm_keeps_its_statistics():
    model = torch.nn.Sequential(torch.nn.Conv1d(2, 2, 1), torch.nn.BatchNorm1d(2))
    training_mode(model)
    before = model[1].running_mean.clone()
    model(torch.randn(4, 2, 8) + 5)
    assert model[0].training
    assert torch.equal(model[1].running_mean, before)
