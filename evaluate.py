import argparse
import json
from pathlib import Path

import torch

from artifacts import save_json
from data import make_loader, make_test_data
from model import build_model, get_configuration
from training import evaluate, seed_everything


def evaluate_checkpoint(checkpoint: Path, selection_path: Path, data_directory: Path) -> dict:
    seed_everything()
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    model = build_model(get_configuration(selection["config"])).cpu()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    test = make_test_data(data_directory)
    metrics = evaluate(model, make_loader(test, False), torch.device("cpu"))
    return {
        "config": selection["config"], "epoch": selection["epoch"],
        "test_size": len(test), "test_loss": metrics.loss,
        "test_accuracy": metrics.accuracy, "device": "cpu", "precision": "float32",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the selected checkpoint and evaluate Fashion-MNIST on CPU")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/final_model.pt"))
    parser.add_argument("--selection", type=Path, default=Path("results/selection.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    result = evaluate_checkpoint(arguments.checkpoint, arguments.selection, arguments.data_dir)
    save_json(Path("results/test_metrics.json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
