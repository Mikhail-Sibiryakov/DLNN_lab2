from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import FashionMNIST


class OfficialFashionMNIST(FashionMNIST):
    mirrors = [
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        *FashionMNIST.mirrors,
    ]


class FashionSubset(Dataset):
    def __init__(self, source: Dataset, indices: list[int], augment: bool):
        self.source = source
        self.indices = indices
        self.transform = make_transform(augment)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, int, int]:
        index = self.indices[position]
        image, label = self.source[index]
        return self.transform(image), int(label), index


@dataclass
class PreparedData:
    train_plain: FashionSubset
    train_augmented: FashionSubset
    validation: FashionSubset
    train_indices: list[int]
    validation_indices: list[int]
    diagnostics: dict


def make_transform(augment: bool) -> transforms.Compose:
    operations = []
    if augment:
        operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=0, translate=(0.07, 0.07)),
        ])
    return transforms.Compose([*operations, transforms.ToTensor()])


def stratified_indices(labels: np.ndarray) -> tuple[list[int], list[int]]:
    generator = np.random.default_rng(11)
    train, validation = [], []
    for label in range(10):
        indices = np.flatnonzero(labels == label)
        indices.sort()
        if len(indices) < 600:
            raise ValueError(f"Class {label} has fewer than 600 images")
        generator.shuffle(indices)
        train.extend(indices[:500].tolist())
        validation.extend(indices[500:600].tolist())
    return train, validation


def prepare_data(directory: Path) -> PreparedData:
    source = OfficialFashionMNIST(directory, train=True, download=True)
    labels = source.targets.numpy()
    train, validation = stratified_indices(labels)
    checks = {
        "official_train_size": len(source) == 60000,
        "train_size": len(train) == 5000,
        "validation_size": len(validation) == 1000,
        "train_unique": len(set(train)) == 5000,
        "validation_unique": len(set(validation)) == 1000,
        "disjoint": not set(train).intersection(validation),
        "train_balanced": bool(np.all(np.bincount(labels[train], minlength=10) == 500)),
        "validation_balanced": bool(np.all(np.bincount(labels[validation], minlength=10) == 100)),
    }
    if not all(checks.values()):
        raise ValueError(f"Invalid dataset split: {checks}")
    diagnostics = {
        "train_size": 5000,
        "validation_size": 1000,
        "unused_official_train": 54000,
        "train_class_counts": np.bincount(labels[train], minlength=10).tolist(),
        "validation_class_counts": np.bincount(labels[validation], minlength=10).tolist(),
        "split_seed": 11,
        "checks": checks,
    }
    return PreparedData(
        FashionSubset(source, train, False),
        FashionSubset(source, train, True),
        FashionSubset(source, validation, False),
        train, validation, diagnostics,
    )


def make_test_data(directory: Path) -> FashionSubset:
    source = OfficialFashionMNIST(directory, train=False, download=True)
    if len(source) != 10000:
        raise ValueError("The official test split must have 10000 images")
    return FashionSubset(source, list(range(len(source))), False)


def make_loader(dataset: Dataset, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(29) if shuffle else None
    return DataLoader(
        dataset, batch_size=64, shuffle=shuffle, num_workers=0,
        drop_last=False, generator=generator,
    )
