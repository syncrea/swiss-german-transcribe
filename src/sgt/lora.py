"""LoRA for a model too large to train whole on one card: small trained matrices next to frozen linear layers."""

import math

import torch
from torch import nn


class LoraLinear(nn.Module):
    """A frozen linear layer plus `up(down(x))`, which starts at zero."""

    def __init__(self, base: nn.Linear, rank: int) -> None:
        super().__init__()
        self.base = base.requires_grad_(False)
        device = base.weight.device
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + nn.functional.linear(nn.functional.linear(x, self.down), self.up)

    def merged(self) -> nn.Linear:
        """The base layer with the trained matrices added to its weight."""
        weight = self.base.weight
        weight.data = (weight.float() + self.up @ self.down).to(weight.dtype)
        return self.base


def add_lora(model: nn.Module, rank: int, prefixes: tuple[str, ...]) -> int:
    """Freezes the model and puts LoRA next to every linear layer whose name starts with a prefix. Returns how many."""
    model.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith(prefixes)]
    for name in names:
        parent, _, child = name.rpartition(".")
        owner = model.get_submodule(parent)
        setattr(owner, child, LoraLinear(getattr(owner, child), rank))
    return len(names)


@torch.no_grad()
def merge_lora(model: nn.Module) -> None:
    """Turns the model back into its plain form, with what was learnt inside its weights."""
    for name, module in list(model.named_modules()):
        if isinstance(module, LoraLinear):
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, module.merged())
