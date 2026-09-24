"""ResNet-18 pretrained on ImageNet, with optional MixStyle after layers 1 to 3."""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from style_shift_generalization.mixstyle import MixStyle

FEATURE_DIM = 512


class ResNet18(nn.Module):
    def __init__(self, num_classes: int, mixstyle: MixStyle | None = None):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.pool = net.avgpool
        # The paper found mixing after layer4 hurts: it is too close to the labels.
        self.mixstyle = mixstyle
        self.classifier = nn.Linear(FEATURE_DIM, num_classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if self.mixstyle is not None and i < 3:
                x = self.mixstyle(x)
        return torch.flatten(self.pool(x), 1)

    def layer_styles(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Per channel mean and std after each stage: the statistics MixStyle mixes."""
        x = self.stem(x)
        styles = []
        for layer in self.layers:
            x = layer(x)
            styles.append(torch.cat([x.mean(dim=[2, 3]), x.std(dim=[2, 3])], dim=1))
        return styles

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
