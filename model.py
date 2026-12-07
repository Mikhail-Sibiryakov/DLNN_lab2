from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Configuration:
    code: str
    family: str
    batch_norm: bool
    augmentation: bool
    shortcut: bool = False


CONFIGURATIONS = (
    Configuration("A", "mlp", False, False),
    Configuration("B", "basic", False, False),
    Configuration("C", "basic", True, False),
    Configuration("D", "basic", True, True),
    Configuration("E", "deep", True, True),
    Configuration("F", "deep", True, True, True),
)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images)


class ConvStem(nn.Module):
    def __init__(self, batch_norm: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16) if batch_norm else nn.Identity()
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32) if batch_norm else nn.Identity()
        self.relu = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.pool2 = nn.MaxPool2d(2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.pool1(self.relu(self.bn1(self.conv1(images))))
        return self.pool2(self.relu(self.bn2(self.conv2(features))))


class BasicCNN(nn.Module):
    def __init__(self, batch_norm: bool):
        super().__init__()
        self.stem = ConvStem(batch_norm)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(1568, 64), nn.ReLU(), nn.Linear(64, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.stem(images))


class ResidualBlock(nn.Module):
    def __init__(self, shortcut: bool):
        super().__init__()
        self.shortcut = shortcut
        self.conv1 = nn.Conv2d(32, 32, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(features)))))
        if self.shortcut:
            residual = residual + features
        return self.relu(residual)


class DeepCNN(nn.Module):
    def __init__(self, shortcut: bool):
        super().__init__()
        self.stem = ConvStem(True)
        self.blocks = nn.Sequential(*(ResidualBlock(shortcut) for _ in range(6)))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, 10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.blocks(self.stem(images))
        return self.classifier(torch.flatten(self.pool(features), 1))


def get_configuration(code: str) -> Configuration:
    return next(configuration for configuration in CONFIGURATIONS if configuration.code == code)


def build_model(configuration: Configuration) -> nn.Module:
    if configuration.family == "mlp":
        return MLP()
    if configuration.family == "basic":
        return BasicCNN(configuration.batch_norm)
    if configuration.family == "deep":
        return DeepCNN(configuration.shortcut)
    raise ValueError(f"Unknown model family: {configuration.family}")
