"""Training methods. Each owns its network and optimizer and exposes update and predict.

The interface follows DomainBed's Algorithm class, so a method that needs domain
labels or extra networks fits without changing the training loop. MixStyle needs
neither, so it is ERM with MixStyle layers in the network.
"""

import torch
import torch.nn.functional as F
from torch import nn

from style_shift_generalization.config import CLASSES, TrainConfig
from style_shift_generalization.mixstyle import MixStyle
from style_shift_generalization.models import ResNet18


class Algorithm(nn.Module):
    network: ResNet18
    optimizer: torch.optim.Optimizer

    def update(
        self, x: torch.Tensor, y: torch.Tensor, d: torch.Tensor
    ) -> dict[str, float]:
        raise NotImplementedError

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.network.features(x)


class ERM(Algorithm):
    """Plain cross entropy on the pooled source domains. MixStyle only changes the network."""

    def __init__(self, cfg: TrainConfig, mixstyle: MixStyle | None = None):
        super().__init__()
        self.network = ResNet18(len(CLASSES), mixstyle)
        self.optimizer = torch.optim.SGD(
            self.network.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
        )

    def update(self, x, y, d):
        loss = F.cross_entropy(self.predict(x), y)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return {"loss": loss.item()}


def build_algorithm(cfg: TrainConfig) -> Algorithm:
    if cfg.method == "erm":
        return ERM(cfg)
    if cfg.method == "mixstyle":
        return ERM(cfg, MixStyle(p=cfg.mixstyle_p, alpha=cfg.mixstyle_alpha))
    raise ValueError(f"unknown method {cfg.method!r}")
