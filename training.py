from dataclasses import dataclass
import hashlib
import math
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data import make_loader
from model import Configuration, build_model


@dataclass(frozen=True)
class Metrics:
    loss: float
    accuracy: float


@dataclass
class RunResult:
    summary: dict
    metrics: list[dict]
    state: dict[str, torch.Tensor]
    order_hashes: list[str]
    input_hashes: list[str]
    initial_digest: str
    shared_digest: str


def seed_everything(seed: int = 29) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checkpoint_key(accuracy: float, loss: float, epoch: int) -> tuple[float, float, int]:
    return -accuracy, loss, epoch


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Metrics:
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss).item():
                raise ValueError("Evaluation loss is not finite")
            count += len(labels)
            total_loss += loss.item() * len(labels)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
    if count == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    return Metrics(total_loss / count, correct / count)


def train_run(
    configuration: Configuration,
    train: Dataset,
    validation: Dataset,
    device: torch.device,
) -> RunResult:
    seed_everything()
    model = build_model(configuration).to(device=device, dtype=torch.float32)
    initial = clone_state(model)
    initial_digest = state_digest(initial)
    shared_digest = state_digest({k: v for k, v in initial.items() if "bn" not in k})
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train_loader = make_loader(train, True)
    validation_loader = make_loader(validation, False)
    criterion = nn.CrossEntropyLoss()
    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    metrics, order_hashes, input_hashes = [], [], []
    best_key = (math.inf, math.inf, math.inf)
    best_state, best_summary = {}, {}
    seed_everything()
    for epoch in range(1, 9):
        model.train()
        total_loss, count = 0.0, 0
        order_digest, input_digest = hashlib.sha256(), hashlib.sha256()
        for images, labels, indices in train_loader:
            order_digest.update(indices.numpy().tobytes())
            input_digest.update(images.numpy().tobytes())
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            if not torch.isfinite(loss).item():
                raise ValueError(f"Nonfinite training loss: {configuration.code}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            count += len(labels)
        if count != len(train):
            raise ValueError("An epoch did not cover the complete training subset")
        validation_metrics = evaluate(model, validation_loader, device)
        row = {
            "config": configuration.code, "epoch": epoch,
            "train_loss": total_loss / count,
            "val_loss": validation_metrics.loss, "val_accuracy": validation_metrics.accuracy,
        }
        metrics.append(row)
        order_hashes.append(order_digest.hexdigest())
        input_hashes.append(input_digest.hexdigest())
        key = checkpoint_key(validation_metrics.accuracy, validation_metrics.loss, epoch)
        if key < best_key:
            best_key = key
            best_state = clone_state(model)
            best_summary = {
                "config": configuration.code, "parameters": parameter_count, "epoch": epoch,
                "val_loss": validation_metrics.loss, "val_accuracy": validation_metrics.accuracy,
            }
        print(
            f"{configuration.code} epoch {epoch}/8: train loss={row['train_loss']:.6f}, "
            f"validation loss={row['val_loss']:.6f}, accuracy={row['val_accuracy']:.4f}",
            flush=True,
        )
    return RunResult(
        best_summary, metrics, best_state, order_hashes, input_hashes,
        initial_digest, shared_digest,
    )
