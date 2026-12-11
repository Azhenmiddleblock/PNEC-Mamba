import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import DATASETS, label_map, load_scene, load_split
from .model import PNECMamba


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(config, device):
    return PNECMamba(
        config.bands, config.classes, config.hidden_dim,
        use_gt_evidence=config.use_gt_evidence,
        gate_floor=config.gate_floor,
    ).to(device)


def head_loss(logits, labels):
    logits = F.interpolate(
        logits, size=labels.shape[-2:], mode="bilinear", align_corners=True)
    return F.cross_entropy(logits, labels, ignore_index=-1)


def training_loss(logits, aux, labels):
    primary = head_loss(logits, labels)
    branch = head_loss(aux["logits_spa"], labels) + head_loss(aux["logits_diff"], labels)
    prototype = head_loss(aux["proto_logits"], labels)
    raw = F.softmax(aux["logits_raw"].detach(), dim=1)
    divergence = (raw * (
        raw.clamp_min(1e-6).log() - F.log_softmax(aux["logits_final"], dim=1)
    )).sum(dim=1, keepdim=True)
    consistency = ((1.0 - aux["uncertainty"].detach()) * divergence).mean()
    auxiliary = 0.1 * branch + 0.1 * prototype + 0.02 * consistency
    return primary + auxiliary


def recover(logits, size, config):
    logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=True)
    probability = F.softmax(logits, dim=1)
    local = F.avg_pool2d(
        probability, kernel_size=config.recovery_kernel,
        stride=1, padding=config.recovery_kernel // 2)
    probability = (1.0 - config.recovery_alpha) * probability + config.recovery_alpha * local
    probability = probability / probability.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return probability.clamp_min(1e-6).log()


def classification_metrics(prediction, labels, indices, classes):
    truth = labels.reshape(-1)[indices] - 1
    predicted = prediction.reshape(-1)[indices]
    matrix = np.bincount(classes * truth + predicted, minlength=classes ** 2)
    matrix = matrix.reshape(classes, classes).astype(np.float64)
    count = matrix.sum()
    observed = np.trace(matrix) / count
    expected = (matrix.sum(axis=0) * matrix.sum(axis=1)).sum() / count ** 2
    class_accuracy = np.divide(
        matrix.diagonal(), matrix.sum(axis=1),
        out=np.full(classes, np.nan), where=matrix.sum(axis=1) > 0)
    return {
        "OA": float(observed * 100),
        "AA": float(np.nanmean(class_accuracy) * 100),
        "Kappa": float((observed - expected) / (1.0 - expected) * 100),
        "class_accuracy": (class_accuracy * 100).tolist(),
    }


@torch.no_grad()
def evaluate(model, image, labels, test_indices, config, strength=1.0):
    model.eval()
    logits = model(image, calibration_strength=strength)
    prediction = recover(logits, labels.shape, config).argmax(dim=1)[0].cpu().numpy()
    return classification_metrics(prediction, labels, test_indices, config.classes), prediction


def training_blocks(image, targets, dataset):
    if dataset == "UP":
        return [(image, targets)]
    middle = image.shape[2] // 2
    return [
        (image[:, :, :middle + 5], targets[:, :middle + 5]),
        (image[:, :, middle - 5:], targets[:, middle - 5:]),
    ]


def train_epoch(model, optimizer, image, targets, dataset, strength):
    model.train()
    total = 0.0
    for block, target in training_blocks(image, targets, dataset):
        logits, aux = model(
            block, labels=target, return_aux=True, calibration_strength=strength)
        loss = training_loss(logits, aux, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += float(loss.detach())
        del logits, aux, loss
    return total


def load_weights(model, path, device, dataset):
    state = torch.load(str(path), map_location=device)
    metadata = state if isinstance(state, dict) and "state_dict" in state else {}
    if metadata.get("dataset", dataset) != dataset:
        raise ValueError("The checkpoint belongs to a different dataset.")
    state = metadata.get("state_dict", state)
    if state and all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return {key: value for key, value in metadata.items() if key != "state_dict"}


def train(model, image, labels, train_indices, config, seed, epochs, directory):
    targets = label_map(labels, train_indices, image.device).unsqueeze(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    history = []
    checkpoint = directory / "final.pth"
    for epoch in range(epochs):
        strength = 0.0 if epoch < 10 else 1.0
        loss = train_epoch(model, optimizer, image, targets, config.name, strength)
        history.append({"epoch": epoch + 1, "loss": loss})
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"{config.name} seed={seed} epoch={epoch + 1}/{epochs} "
                  f"loss={loss:.6f}", flush=True)
    torch.save({
        "dataset": config.name, "seed": seed, "epoch": epochs,
        "selection": "final_epoch", "state_dict": model.state_dict(),
    }, str(checkpoint))
    (directory / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return checkpoint


def run(dataset, mode, seeds, data_root, split_root, output_root, checkpoint=None,
        epochs=None, device_name="cuda:0"):
    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("PNEC-Mamba requires a CUDA-enabled PyTorch and Mamba installation.")
    config = DATASETS[dataset]
    image, labels = load_scene(dataset, Path(data_root), device)
    train_indices, test_indices = load_split(dataset, labels, split_root)
    rows = []
    for seed in seeds:
        set_seed(seed)
        model = build_model(config, device)
        directory = Path(output_root) / dataset / f"seed_{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        weights = Path(checkpoint) if checkpoint else directory / "final.pth"
        if mode == "train":
            if weights.exists():
                raise FileExistsError(f"Checkpoint already exists: {weights}. Choose another --output-dir.")
            weights = train(model, image, labels, train_indices, config,
                            seed, epochs or config.epochs, directory)
        if not weights.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {weights}")
        metadata = load_weights(model, weights, device, dataset)
        metrics, prediction = evaluate(model, image, labels, test_indices, config)
        row = {"dataset": dataset, "seed": seed, "checkpoint": str(weights),
               "epoch": metadata.get("epoch"), "test_pixels": int(len(test_indices)), **metrics}
        (directory / "metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        np.save(directory / "prediction.npy", (prediction + 1).astype(np.int16))
        rows.append(row)
        print(f"{dataset} seed={seed}: OA={metrics['OA']:.4f}, "
              f"AA={metrics['AA']:.4f}, 100*Kappa={metrics['Kappa']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()
    summary = {
        "dataset": dataset, "runs": rows,
        "mean": {key: float(np.mean([r[key] for r in rows])) for key in ("OA", "AA", "Kappa")},
        "std": {key: float(np.std([r[key] for r in rows])) for key in ("OA", "AA", "Kappa")},
    }
    (Path(output_root) / dataset / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary
