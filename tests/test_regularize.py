import torch

from sgt.regularize import RunningAverage, spec_augment


def test_hides_little_and_leaves_the_input_alone():
    features = torch.ones(4, 1000, 128)
    result = spec_augment(features, torch.tensor([1000, 500, 200, 100]), torch.Generator().manual_seed(1))
    assert torch.equal(features, torch.ones(4, 1000, 128))
    hidden = (result == 0).float().mean(dim=(1, 2))
    assert (hidden > 0).all() and (hidden < 0.65).all()
    assert not torch.equal(result[0], result[1])


def test_average_is_applied_only_inside_the_block():
    weight = torch.nn.Parameter(torch.zeros(2))
    average = RunningAverage([weight], 0.5)
    for _ in range(20):
        with torch.no_grad():
            weight += 1
        average.update()
    with average.applied():
        inside = weight.detach().clone()
    assert torch.equal(weight.detach(), torch.full((2,), 20.0))
    assert (inside < 20).all() and (inside > 18).all()
