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
    def __init__(
        self,
        inputs: int = 40,
        hidden: int = 128,
        classes: int = 35,
        leak: float = 0.5,
        pooling: str = "last",
    ):
        super().__init__()
        self.affine = nn.Linear(inputs + hidden, hidden)
        self.readout = nn.Linear(hidden, classes)
        self.hidden_size, self.leak = hidden, leak
        self.pooling = pooling

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = features.new_zeros((features.shape[0], self.hidden_size))
        total = torch.zeros_like(hidden)
        for frame in features.unbind(dim=1):
            joined = torch.cat((frame, hidden), dim=-1)
            hidden = (1 - self.leak) * hidden + self.leak * torch.tanh(self.affine(joined))
            total = total + hidden
        return self.readout(total / features.shape[1] if self.pooling == "mean" else hidden)

    def export(self) -> Weights:
        return Weights(
            self.affine.weight.detach().cpu().numpy().copy(),
            self.affine.bias.detach().cpu().numpy().copy(),
            self.readout.weight.detach().cpu().numpy().copy(),
            self.readout.bias.detach().cpu().numpy().copy(),
            self.leak,
            pooling=self.pooling,
        )


class FastGRNN(nn.Module):
    """Full-rank shared-affine FastGRNN, with optional temporal mean readout.

    Equations and initialization follow Microsoft's MIT-licensed EdgeML
    pytorch/edgeml_pytorch/graph/rnn.py FastGRNNCell. No weight sparsification.
    """

    def __init__(
        self, inputs: int = 40, hidden: int = 128, classes: int = 35, pooling: str = "mean"
    ):
        super().__init__()
        self.affine = nn.Linear(inputs + hidden, hidden)
        nn.init.normal_(self.affine.weight, std=0.1)
        nn.init.ones_(self.affine.bias)
        self.gate_bias = nn.Parameter(torch.ones(hidden))
        self.zeta = nn.Parameter(torch.tensor(1.0))
        self.nu = nn.Parameter(torch.tensor(-4.0))
        self.readout = nn.Linear(hidden, classes)
        self.hidden_size, self.pooling = hidden, pooling

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = features.new_zeros((features.shape[0], self.hidden_size))
        total = torch.zeros_like(hidden)
        zeta, nu = torch.sigmoid(self.zeta), torch.sigmoid(self.nu)
        for frame in features.unbind(dim=1):
            affine = self.affine(torch.cat((frame, hidden), dim=-1))
            gate = torch.sigmoid(affine + self.gate_bias - self.affine.bias)
            hidden = gate * hidden + (zeta * (1 - gate) + nu) * torch.tanh(affine)
            total = total + hidden
        return self.readout(total / features.shape[1] if self.pooling == "mean" else hidden)

    def export(self) -> Weights:
        return Weights(
            self.affine.weight.detach().cpu().numpy().copy(),
            self.affine.bias.detach().cpu().numpy().copy(),
            self.readout.weight.detach().cpu().numpy().copy(),
            self.readout.bias.detach().cpu().numpy().copy(),
            pooling=self.pooling,
            gate_bias=self.gate_bias.detach().cpu().numpy().copy(),
            zeta=float(torch.sigmoid(self.zeta).detach()),
            nu=float(torch.sigmoid(self.nu).detach()),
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
    prepared: Path,
    output: Path,
    config: dict,
    hidden: int,
    seed: int,
    epochs: int | None = None,
    resume: bool = False,
    family: str = "recurrent",
    device: str = "cpu",
    compile_model: bool = False,
) -> None:
    if device not in {"cpu", "cuda"} or (compile_model and device != "cuda"):
        raise ValueError("Supported runtimes are CPU or CUDA, with optional CUDA compilation")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("The requested local CUDA device is unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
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
    output.mkdir(parents=True, exist_ok=resume)
    torch.set_num_threads(config["model"]["threads"])
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    training = FeatureDataset(prepared, "train")
    validation = FeatureDataset(prepared, "validation")
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        training,
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(validation, batch_size=settings["batch_size"], num_workers=0)
    if family in {"recurrent", "leaky_mean"}:
        model = DenseLeakyRNN(
            classes=len(training.metadata["labels"]),
            hidden=hidden,
            leak=config["model"]["leak"],
            pooling="mean" if family == "leaky_mean" else "last",
        )
    elif family in {"fastgrnn_mean", "fastgrnn_last"}:
        model = FastGRNN(
            classes=len(training.metadata["labels"]), hidden=hidden, pooling=family.split("_")[1]
        )
    else:
        from learnedfilter.baselines import CausalCNN, SummaryLinear

        if family not in {"summary", "cnn"}:
            raise ValueError("Unknown model family")
        model = (SummaryLinear if family == "summary" else CausalCNN)(
            classes=len(training.metadata["labels"])
        )
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    best_key, best_epoch, stale, history = (-1.0, float("-inf")), 0, 0, []
    first_epoch, prior_duration, phases = 1, 0.0, []
    if resume:
        checkpoint = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
        if (
            checkpoint["config"] != config
            or checkpoint["seed"] != seed
            or checkpoint["hidden"] != hidden
            or checkpoint.get("family", "recurrent") != family
            or checkpoint["prepared_metadata_sha256"] != sha256(prepared / "metadata.json")
        ):
            raise ValueError("Resume checkpoint does not match configuration/data")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["generator_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device == "cuda" and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"])
        history = checkpoint["history"]
        best_key, best_epoch, stale = (
            checkpoint["best_key"],
            checkpoint["best_epoch"],
            checkpoint["stale"],
        )
        first_epoch, prior_duration = checkpoint["epoch"] + 1, checkpoint["duration_seconds"]
        phases = checkpoint.get(
            "runtime_phases",
            [
                {
                    "device": "cpu",
                    "execution": "torchscript" if settings.get("torchscript", False) else "eager",
                    "first_epoch": 1,
                    "last_epoch": checkpoint["epoch"],
                    "duration_seconds": prior_duration,
                }
            ],
        )
        if stale >= settings["early_stopping_patience"] or first_epoch > epochs:
            raise ValueError("Checkpoint already reached its stopping condition")
    if compile_model:
        forward_model = torch.compile(model, mode="reduce-overhead", dynamic=False)
    else:
        forward_model = torch.jit.script(model) if settings.get("torchscript", False) else model
    runtime = {
        "device": device,
        "execution": "torch.compile reduce-overhead"
        if compile_model
        else ("torchscript" if settings.get("torchscript", False) else "eager"),
        "first_epoch": first_epoch,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "tf32": False,
        "precision": "float32",
        "torch_version": str(torch.__version__),
        "trainer_sha256": sha256(Path(__file__)),
        "batch_padding": "zeros, excluded from loss" if compile_model else "none",
    }

    def forward(features):
        count = len(features)
        features = features.to(device)
        if compile_model:
            # These models have no cross-example operations. Padding avoids a
            # second compiled graph for the final short batch without dropping
            # examples or changing their loss normalization.
            features = nn.functional.pad(features, (0, 0, 0, 0, 0, settings["batch_size"] - count))
            torch.compiler.cudagraph_mark_step_begin()
        return forward_model(features)[:count]

    shutil.copyfile(prepared / "frontend.npz", output / "frontend.npz")
    started = time.perf_counter()
    for epoch in range(first_epoch, epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        total_loss = 0.0
        for features, targets in loader:
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(forward(features), targets)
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
        # TorchScript's profiled backward graph can reject inference tensors
        # after training; no_grad safely reuses that graph for validation.
        with torch.no_grad():
            for features, targets in val_loader:
                targets = targets.to(device)
                logits = forward(features)
                correct += int((logits.argmax(dim=1) == targets).sum())
                val_loss += float(loss_fn(logits, targets)) * len(targets)
        accuracy, val_loss = correct / len(validation), val_loss / len(validation)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / len(training),
            "validation_loss": val_loss,
            "validation_accuracy": accuracy,
            "epoch_seconds": time.perf_counter() - epoch_started,
            "device": device,
        }
        history.append(record)
        print(record, flush=True)
        key = (accuracy, -val_loss)
        if key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            model.export().save(output / "weights.npz")
        else:
            stale += 1
        checkpoint = {
            "config": config,
            "seed": seed,
            "hidden": hidden,
            "family": family,
            "prepared_metadata_sha256": sha256(prepared / "metadata.json"),
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "generator_state": generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state() if device == "cuda" else None,
            "history": history,
            "best_key": best_key,
            "best_epoch": best_epoch,
            "stale": stale,
            "duration_seconds": prior_duration + time.perf_counter() - started,
            "runtime_phases": phases
            + [
                {
                    **runtime,
                    "last_epoch": epoch,
                    "duration_seconds": time.perf_counter() - started,
                }
            ],
        }
        torch.save(checkpoint, output / "checkpoint.pending")
        (output / "checkpoint.pending").replace(output / "checkpoint.pt")
        write_json(
            output / "progress.json",
            {
                "history": history,
                "best_epoch": best_epoch,
                "stale": stale,
                "duration_seconds": checkpoint["duration_seconds"],
            },
        )
        if stale >= settings["early_stopping_patience"]:
            break
    shutil.copyfile(prepared / "frontend.npz", output / "frontend.npz")
    write_json(
        output / "training.json",
        {
            "schema_version": 1,
            "seed": seed,
            "hidden": hidden,
            "family": family,
            "config": config,
            "requested_epochs": epochs,
            "best_epoch": best_epoch,
            "history": history,
            "selection": "highest validation accuracy, then lowest validation cross-entropy",
            "duration_seconds": prior_duration + time.perf_counter() - started,
            "runtime_phases": checkpoint["runtime_phases"],
            "training_joules": None,
            "prepared_metadata_sha256": sha256(prepared / "metadata.json"),
            "weights_sha256": sha256(output / "weights.npz"),
            "frontend_sha256": sha256(output / "frontend.npz"),
            "environment": environment(),
            "energy_status": "not measured",
        },
    )
