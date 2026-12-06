"""Dense reference training. Importing the core package does not require PyTorch."""

import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from learnedfilter.dataset import load_split
from learnedfilter.io import sha256, write_json
from learnedfilter.model import Weights
from learnedfilter.provenance import environment


class DenseLeakyRNN(nn.Module):
    def __init__(self, inputs: int = 40, hidden: int = 128, classes: int = 35, leak: float = 0.5):
        super().__init__()
        self.affine = nn.Linear(inputs + hidden, hidden)
        self.readout = nn.Linear(hidden, classes)
        self.hidden_size, self.leak = hidden, leak

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = features.new_zeros((features.shape[0], self.hidden_size))
        for frame in features.unbind(dim=1):
            joined = torch.cat((frame, hidden), dim=-1)
            hidden = (1 - self.leak) * hidden + self.leak * torch.tanh(self.affine(joined))
        return self.readout(hidden)

    def export(self) -> Weights:
        return Weights(
            self.affine.weight.detach().cpu().numpy().copy(),
            self.affine.bias.detach().cpu().numpy().copy(),
            self.readout.weight.detach().cpu().numpy().copy(),
            self.readout.bias.detach().cpu().numpy().copy(),
            self.leak,
        )


class FeatureDataset(Dataset):
    def __init__(self, prepared: Path, split: str):
        self.features, self.targets, self.metadata = load_split(prepared, split)
        with np.load(prepared / "frontend.npz", allow_pickle=False) as front:
            self.mean, self.scale = front["mean"], front["scale"]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return (
            torch.from_numpy((self.features[index] - self.mean) / self.scale),
            int(self.targets[index]),
        )


def train(
    prepared: Path, output: Path, config: dict, hidden: int, seed: int, epochs: int | None = None
) -> None:
    settings = config["training"]
    if settings["optimizer"] != "Adam" or config["model"]["precision"] != "float32":
        raise ValueError("This trainer implements Adam and float32 only")
    if config["model"]["input_features"] != 40 or config["model"]["threads"] != 1:
        raise ValueError("The initial reference requires 40 features and one CPU thread")
    epochs = settings["max_epochs"] if epochs is None else epochs
    if not 1 <= epochs <= settings["max_epochs"]:
        raise ValueError("Epoch count must be positive and within the configured training budget")
    if hidden not in config["model"]["hidden_sizes"] or seed not in settings["seeds"]:
        raise ValueError("Hidden width and seed must be in the predeclared configuration")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config["model"]["threads"])
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    training = FeatureDataset(prepared, "train")
    validation = FeatureDataset(prepared, "validation")
    loader = DataLoader(
        training,
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(validation, batch_size=settings["batch_size"], num_workers=0)
    model = DenseLeakyRNN(
        classes=len(training.metadata["labels"]), hidden=hidden, leak=config["model"]["leak"]
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    best_key, best_epoch, stale, history = (-1.0, float("-inf")), 0, 0, []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for features, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(features), targets)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), settings["gradient_norm_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            total_loss += float(loss.detach()) * len(targets)
        model.eval()
        correct, val_loss = 0, 0.0
        with torch.inference_mode():
            for features, targets in val_loader:
                logits = model(features)
                correct += int((logits.argmax(dim=1) == targets).sum())
                val_loss += float(loss_fn(logits, targets)) * len(targets)
        accuracy, val_loss = correct / len(validation), val_loss / len(validation)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / len(training),
            "validation_loss": val_loss,
            "validation_accuracy": accuracy,
        }
        history.append(record)
        print(record, flush=True)
        key = (accuracy, -val_loss)
        if key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            model.export().save(output / "weights.npz")
        else:
            stale += 1
        if stale >= settings["early_stopping_patience"]:
            break
    shutil.copyfile(prepared / "frontend.npz", output / "frontend.npz")
    write_json(
        output / "training.json",
        {
            "schema_version": 1,
            "seed": seed,
            "hidden": hidden,
            "config": config,
            "requested_epochs": epochs,
            "best_epoch": best_epoch,
            "history": history,
            "selection": "highest validation accuracy, then lowest validation cross-entropy",
            "duration_seconds": time.perf_counter() - started,
            "training_joules": None,
            "prepared_metadata_sha256": sha256(prepared / "metadata.json"),
            "weights_sha256": sha256(output / "weights.npz"),
            "frontend_sha256": sha256(output / "frontend.npz"),
            "environment": environment(),
            "energy_status": "not measured",
        },
    )
