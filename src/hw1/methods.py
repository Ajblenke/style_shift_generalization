"""Training methods. Each owns its network and optimizer and exposes update and predict.

The interface follows DomainBed's Algorithm class, so a method that needs domain
labels or extra networks, such as DANN, fits without changing the training loop.
"""

import torch
import torch.nn.functional as F
from torch import nn

from hw1.config import CLASSES, TrainConfig
from hw1.mixstyle import MixStyle
from hw1.models import ResNet18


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
