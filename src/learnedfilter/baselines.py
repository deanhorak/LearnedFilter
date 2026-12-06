"""Fixed auxiliary baselines sharing the speech frontend and training budget."""

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class BaselineWeights:
    family: str
    arrays: dict

    def save(self, path: Path):
        np.savez(path, family=self.family, **self.arrays)


class SummaryLinear(nn.Module):
    def __init__(self, classes=35):
        super().__init__()
        self.readout = nn.Linear(80, classes)

    def forward(self, features):
        summary = torch.cat((features.mean(dim=1), features.std(dim=1, correction=0)), dim=-1)
        return self.readout(summary)

    def export(self):
        return BaselineWeights(
            "summary",
            {key: value.detach().cpu().numpy().copy() for key, value in self.state_dict().items()},
        )


class CausalCNN(nn.Module):
    def __init__(self, classes=35):
        super().__init__()
        self.projection = nn.Conv1d(40, 32, 1)
        self.depthwise = nn.ModuleList([nn.Conv1d(32, 32, 5, groups=32) for _ in range(2)])
        self.pointwise = nn.ModuleList([nn.Conv1d(32, 32, 1) for _ in range(2)])
        self.readout = nn.Linear(32, classes)

    def forward(self, features):
        value = F.relu(self.projection(features.transpose(1, 2)))
        for depthwise, pointwise in zip(self.depthwise, self.pointwise, strict=True):
            value = F.relu(depthwise(F.pad(value, (4, 0))))
            value = F.relu(pointwise(value))
        return self.readout(value.mean(dim=-1))

    def export(self):
        return BaselineWeights(
            "cnn",
            {key: value.detach().cpu().numpy().copy() for key, value in self.state_dict().items()},
        )


def export_baseline(weights_path: Path, output: Path):
    with np.load(weights_path, allow_pickle=False) as data:
        family = str(data["family"])
        if family == "summary":
            names = ["readout.weight", "readout.bias"]
        elif family == "cnn":
            names = ["projection.weight", "projection.bias"]
            for block in range(2):
                names += [
                    f"{kind}.{block}.{suffix}"
                    for kind in ("depthwise", "pointwise")
                    for suffix in ("weight", "bias")
                ]
            names += ["readout.weight", "readout.bias"]
        else:
            raise ValueError("Unknown baseline family")
        with output.open("xb") as stream:
            stream.write(
                struct.pack("<8sII", b"LFBAS001", family == "cnn", len(data["readout.bias"]))
            )
            for name in names:
                array = np.asarray(data[name], dtype="<f4")
                if not np.isfinite(array).all():
                    raise ValueError("Nonfinite baseline weights")
                stream.write(array.tobytes())
