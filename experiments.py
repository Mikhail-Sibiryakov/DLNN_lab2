import torch

from data import PreparedData
from model import CONFIGURATIONS
from training import train_run


def select_configuration(rows: list[dict]) -> dict:
    return min(rows, key=lambda row: (-row["val_accuracy"], row["val_loss"], row["config"])).copy()


def run_experiments(data: PreparedData, device: torch.device) -> tuple:
    metrics, summaries, states, audits = [], [], {}, {}
    for configuration in CONFIGURATIONS:
        train = data.train_augmented if configuration.augmentation else data.train_plain
        result = train_run(configuration, train, data.validation, device)
        metrics.extend(result.metrics)
        summaries.append(result.summary)
        states[configuration.code] = result.state
        audits[configuration.code] = {
            "initial_state": result.initial_digest, "common_layers": result.shared_digest,
            "sample_order": result.order_hashes, "transformed_inputs": result.input_hashes,
        }
    checks = {
        "same_common_initial_layers_BCD": len({audits[c]["common_layers"] for c in "BCD"}) == 1,
        "same_full_initial_state_CD": audits["C"]["initial_state"] == audits["D"]["initial_state"],
        "same_full_initial_state_EF": audits["E"]["initial_state"] == audits["F"]["initial_state"],
        "same_sample_order_all_runs": all(a["sample_order"] == audits["A"]["sample_order"] for a in audits.values()),
        "same_augmented_inputs_EF": audits["E"]["transformed_inputs"] == audits["F"]["transformed_inputs"],
        "equal_parameters_EF": summaries[4]["parameters"] == summaries[5]["parameters"],
        "complete_metrics": len(metrics) == 48,
    }
    if not all(checks.values()):
        raise ValueError(f"Controlled comparison checks failed: {checks}")
    selection = select_configuration(summaries)
    return metrics, summaries, selection, states[selection["config"]], {"checks": checks, "runs": audits}
