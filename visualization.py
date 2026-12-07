import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data import PreparedData


COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
STYLES = ("-", "--", "-.", ":", "-", "--")


def plot_examples(data: PreparedData, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 10, figsize=(12, 3.2), layout="constrained")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        for label in range(10):
            position = label * 500
            original, _, _ = data.train_plain[position]
            augmented, _, _ = data.train_augmented[position]
            for row, image in enumerate((original, augmented)):
                axes[row, label].imshow(image[0], cmap="gray", vmin=0, vmax=1)
                axes[row, label].set_xticks([])
                axes[row, label].set_yticks([])
            axes[0, label].set_title(str(label))
    axes[0, 0].set_ylabel("Исходное")
    axes[1, 0].set_ylabel("Аугментация")
    figure.savefig(directory / "augmentation_examples.png", dpi=200)
    plt.close(figure)


def generate_artifacts(results: Path, figures: Path) -> None:
    with (results / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        metrics = list(csv.DictReader(stream))
    with (results / "final_metrics.csv").open(newline="", encoding="utf-8") as stream:
        summaries = list(csv.DictReader(stream))
    figures.mkdir(parents=True, exist_ok=True)
    specifications = (
        ("train_loss", "Training loss", "Cross-entropy loss"),
        ("val_loss", "Validation loss", "Cross-entropy loss"),
        ("val_accuracy", "Validation accuracy", "Accuracy"),
    )
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 12}):
        for metric, title, ylabel in specifications:
            figure, axis = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
            for code, color, style in zip("ABCDEF", COLORS, STYLES, strict=True):
                rows = sorted((r for r in metrics if r["config"] == code), key=lambda r: int(r["epoch"]))
                axis.plot(
                    [int(r["epoch"]) for r in rows], [float(r[metric]) for r in rows],
                    color=color, linestyle=style, marker="o", markersize=3, label=code,
                )
            axis.set(title=title, xlabel="Эпоха", ylabel=ylabel, xlim=(1, 8), xticks=range(1, 9))
            if metric == "val_accuracy":
                axis.set_ylim(0.6, 0.9)
            axis.grid(alpha=0.25)
            axis.legend(title="Конфигурация", ncols=3)
            figure.savefig(figures / f"{metric}.png", dpi=200)
            plt.close(figure)
    lines = [
        "# Итоговые validation-метрики", "",
        "| Код | Параметры | Эпоха | Validation loss | Validation accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            f"| {row['config']} | {row['parameters']} | {row['epoch']} | "
            f"{float(row['val_loss']):.6f} | {float(row['val_accuracy']):.4f} |"
        )
    (results / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
