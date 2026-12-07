import argparse
import importlib.metadata
from pathlib import Path
import platform

import torch

from artifacts import save_csv, save_json
from checks import run_checks
from data import prepare_data
from evaluate import evaluate_checkpoint
from experiments import run_experiments
from visualization import generate_artifacts, plot_examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Fashion-MNIST: six controlled MLP/CNN/residual experiments")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--checks-only", action="store_true")
    modes.add_argument("--plots-only", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    results, figures = Path("results"), Path("figures")
    if arguments.plots_only:
        generate_artifacts(results, figures)
        return
    environment = {
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "numpy", "matplotlib", "Pillow")},
        "torch_runtime": torch.__version__, "device": "cpu", "precision": "float32",
        "threads": 1, "training_seed": 29, "split_seed": 11,
        "epochs": 8, "batch_size": 64, "optimizer": "Adam", "learning_rate": 0.001,
    }
    data = prepare_data(arguments.data_dir)
    save_json(results / "environment.json", environment)
    save_json(results / "data_diagnostics.json", data.diagnostics)
    save_json(results / "split_indices.json", {"train": data.train_indices, "validation": data.validation_indices})
    plot_examples(data, figures)
    checks = run_checks(data)
    save_json(results / "architecture_checks.json", checks)
    save_csv(results / "shapes.csv", checks["shapes"])
    print("All dataset, architecture, residual block, shape and initialization checks passed", flush=True)
    if arguments.checks_only:
        return
    metrics, summaries, selection, selected_state, audit = run_experiments(data, torch.device("cpu"))
    save_csv(results / "metrics.csv", metrics)
    save_csv(results / "final_metrics.csv", summaries)
    save_json(results / "randomness_audit.json", audit)
    checkpoint = Path("models/final_model.pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(selected_state, checkpoint)
    selection.update({"checkpoint": str(checkpoint), "seed": 29})
    save_json(results / "selection.json", selection)
    generate_artifacts(results, figures)
    print(f"Selected {selection['config']}, epoch {selection['epoch']}; evaluating official test once", flush=True)
    test = evaluate_checkpoint(checkpoint, results / "selection.json", arguments.data_dir)
    save_json(results / "test_metrics.json", test)
    print(f"Test loss={test['test_loss']:.6f}, accuracy={test['test_accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
