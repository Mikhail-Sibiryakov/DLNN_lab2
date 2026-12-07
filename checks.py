import torch
from torch import nn

from data import PreparedData
from model import CONFIGURATIONS, ResidualBlock, build_model, get_configuration
from training import clone_state, seed_everything


def check_blocks() -> list[dict]:
    records = []
    features = torch.full((1, 32, 7, 7), 0.25)
    features[:, 0] = 1
    for shortcut in (False, True):
        seed_everything()
        block = ResidualBlock(shortcut).eval()
        with torch.no_grad():
            block.bn2.weight.zero_()
            block.bn2.bias.fill_(-0.5)
            branch = block.bn2(block.conv2(block.relu(block.bn1(block.conv1(features)))))
            reference = torch.relu(branch + features if shortcut else branch)
            actual = block(features)
            expected = torch.zeros_like(features)
            if shortcut:
                expected[:, 0] = 0.5
            torch.testing.assert_close(branch, torch.full_like(branch, -0.5))
            torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        records.append({
            "config": "F" if shortcut else "E",
            "shape": list(actual.shape),
            "branch_value": -0.5,
            "first_channel": actual[:, 0].unique().tolist(),
            "remaining_channels": actual[:, 1:].unique().tolist(),
            "reference_max_error": (actual - reference).abs().max().item(),
            "expected_max_error": (actual - expected).abs().max().item(),
        })
    return records


def check_shapes(images: torch.Tensor) -> list[dict]:
    observed = {}
    handles = []

    def capture(name):
        def hook(module, inputs, output):
            observed[name] = list(output.shape)
        return hook

    def capture_input(name):
        def hook(module, inputs):
            observed[name] = list(inputs[0].shape)
        return hook

    basic = build_model(get_configuration("C")).eval()
    deep = build_model(get_configuration("F")).eval()
    for name, module in (
        ("pool1", basic.stem.pool1), ("pool2", basic.stem.pool2),
        ("deep_pool1", deep.stem.pool1), ("deep_pool2", deep.stem.pool2),
        ("branch", deep.blocks[0].bn2), ("block", deep.blocks[0]),
        ("gap", deep.pool),
    ):
        handles.append(module.register_forward_hook(capture(name)))
    for name, module in (
        ("block_input", deep.blocks[0]),
        ("basic_classifier", basic.classifier[1]),
        ("deep_classifier", deep.classifier),
    ):
        handles.append(module.register_forward_pre_hook(capture_input(name)))
    try:
        with torch.no_grad():
            basic(images)
            deep(images)
    finally:
        for handle in handles:
            handle.remove()
    if observed["pool1"] != observed["deep_pool1"] or observed["pool2"] != observed["deep_pool2"]:
        raise ValueError("The basic and deep stems have different output shapes")
    specifications = (
        ("MaxPool 1", "B–F", "pool1", [4, 16, 14, 14]),
        ("MaxPool 2", "B–F", "pool2", [4, 32, 7, 7]),
        ("Block input", "E/F", "block_input", [4, 32, 7, 7]),
        ("Branch output", "E/F", "branch", [4, 32, 7, 7]),
        ("Block output", "E/F", "block", [4, 32, 7, 7]),
        ("Global average pooling", "E/F", "gap", [4, 32, 1, 1]),
        ("Basic classifier input", "B–D", "basic_classifier", [4, 1568]),
        ("Deep classifier input", "E/F", "deep_classifier", [4, 32]),
    )
    rows = []
    for stage, configs, name, expected in specifications:
        if observed[name] != expected:
            raise ValueError(f"Invalid shape at {stage}: {observed[name]}")
        rows.append({"stage": stage, "configs": configs, "expected": expected, "observed": observed[name]})
    return rows


def run_checks(data: PreparedData) -> dict:
    examples = [data.train_plain[index] for index in range(4)]
    images = torch.stack([example[0] for example in examples])
    labels = torch.tensor([example[1] for example in examples], dtype=torch.long)
    if images.dtype != torch.float32 or images.min() < 0 or images.max() > 1:
        raise ValueError("Images must be float32 tensors in [0, 1]")
    records, states = [], {}
    for configuration in CONFIGURATIONS:
        seed_everything()
        model = build_model(configuration)
        states[configuration.code] = clone_state(model)
        if configuration.code == "D":
            continue
        model.train()
        logits = model(images)
        loss = nn.CrossEntropyLoss()(logits, labels)
        loss.backward()
        checks = {
            "logits_shape": list(logits.shape) == [4, 10],
            "scalar_finite_loss": loss.ndim == 0 and bool(torch.isfinite(loss)),
            "all_gradients_present_finite": all(
                parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters() if parameter.requires_grad
            ),
        }
        if not all(checks.values()):
            raise ValueError(f"Architecture check failed for {configuration.code}: {checks}")
        records.append({
            "config": configuration.code, "logits_shape": list(logits.shape), "loss": loss.item(),
            "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "convolutions": sum(isinstance(layer, nn.Conv2d) for layer in model.modules()),
            "checks": checks,
        })
    initial_checks = {
        "common_initial_layers_BCD": all(
            torch.equal(value, states[code][name])
            for name, value in states["B"].items() for code in ("C", "D")
        ),
        "full_initial_state_CD": all(torch.equal(value, states["D"][name]) for name, value in states["C"].items()),
        "full_initial_state_EF": all(torch.equal(value, states["F"][name]) for name, value in states["E"].items()),
    }
    if not all(initial_checks.values()):
        raise ValueError(f"Initial states differ: {initial_checks}")
    return {
        "models": records, "initialization": initial_checks,
        "blocks": check_blocks(), "shapes": check_shapes(images),
        "input_dtype": str(images.dtype), "input_range": [images.min().item(), images.max().item()],
    }
