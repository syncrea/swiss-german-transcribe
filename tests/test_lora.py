import torch
from torch import nn

from sgt.lora import LoraLinear, add_lora, merge_lora


def small() -> nn.Module:
    torch.manual_seed(1)
    return nn.ModuleDict({"a": nn.Sequential(nn.Linear(6, 5), nn.ReLU()), "b": nn.Linear(5, 3)})


def run(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return model["b"](model["a"](x))


def test_changes_nothing_at_first_and_trains_only_its_own_weights():
    model, x = small(), torch.randn(4, 6)
    before = run(model, x)
    assert add_lora(model, 2, ("a.",)) == 1
    assert torch.equal(run(model, x), before)
    assert {n for n, p in model.named_parameters() if p.requires_grad} == {"a.0.down", "a.0.up"}


def test_merged_model_computes_the_same_with_the_old_names():
    model, x = small(), torch.randn(4, 6)
    names = set(model.state_dict())
    add_lora(model, 2, ("a.", "b"))
    for module in model.modules():
        if isinstance(module, LoraLinear):
            nn.init.normal_(module.up)
    trained = run(model, x)
    merge_lora(model)
    assert set(model.state_dict()) == names
    assert torch.allclose(run(model, x), trained, atol=1e-5)
