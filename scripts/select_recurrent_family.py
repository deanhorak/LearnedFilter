"""Select the complete three-seed recurrent family using validation only."""

import argparse
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from learnedfilter.io import read_json, sha256, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repair", type=Path, default=Path("runs/repair-20261206"))
parser.add_argument("--initial", type=Path, default=Path("runs/campaign-20261206"))
parser.add_argument("--out", type=Path, default=Path("runs/recognition-20261206"))
args = parser.parse_args()
if args.out.exists():
    raise FileExistsError("Selection requires a fresh output root")
read_json(args.repair / "leaky_mean-h128-s11/training.json")
groups = []
for family in ("fastgrnn_mean", "fastgrnn_last"):
    selected = []
    for seed in (11, 23, 47):
        directory = args.repair / f"{family}-h128-s{seed}"
        training = read_json(directory / "training.json")
        if training["family"] != family or training["seed"] != seed:
            raise ValueError("Unexpected recurrent family or seed")
        best = next(r for r in training["history"] if r["epoch"] == training["best_epoch"])
        selected.append({"seed": seed, "selected_epoch": training["best_epoch"], **best})
    groups.append(
        {
            "family": family,
            "seeds": selected,
            "mean_best_validation_accuracy": float(
                np.mean([r["validation_accuracy"] for r in selected])
            ),
            "mean_best_validation_loss": float(np.mean([r["validation_loss"] for r in selected])),
        }
    )
winner = max(
    groups,
    key=lambda g: (
        g["mean_best_validation_accuracy"],
        -g["mean_best_validation_loss"],
        g["family"],
    ),
)["family"]
copies = [(args.repair / f"{winner}-h128-s{s}", f"h128-s{s}") for s in (11, 23, 47)]
copies += [
    (args.initial / f"{family}-s{s}", f"{family}-s{s}")
    for family in ("summary", "cnn")
    for s in (11, 23, 47)
]
for source, _ in copies:
    metadata = read_json(source / "training.json")
    for filename, key in [("weights.npz", "weights_sha256"), ("frontend.npz", "frontend_sha256")]:
        if sha256(source / filename) != metadata[key]:
            raise ValueError(f"Training artifact changed: {source / filename}")
args.out.mkdir(parents=True)
for source, name in copies:
    destination = args.out / name
    destination.mkdir()
    for filename in (
        "weights.npz",
        "frontend.npz",
        "training.json",
        "training_source.json",
        "migration.json",
    ):
        if (source / filename).exists():
            shutil.copyfile(source / filename, destination / filename)
write_json(
    args.out / "family-selection.json",
    {
        "utc": datetime.now(UTC).isoformat(),
        "selected_family": winner,
        "groups": groups,
        "selection_split": "validation",
        "rule": (
            "Highest three-seed mean best-checkpoint validation accuracy, then lowest "
            "mean cross-entropy; exact tie uses family name."
        ),
        "selection_plan_sha256": sha256("results/2026-12-06-local/REPAIR_PLAN.md"),
        "script_sha256": sha256(__file__),
    },
)
print("Selected", winner, "using validation only; staged models at", args.out)
