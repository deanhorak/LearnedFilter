"""Publish every attempted fit and preserve CPU-to-CUDA continuation artifacts."""

import argparse
import shutil
from pathlib import Path

from learnedfilter.io import read_json, sha256, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--initial", type=Path, default=Path("runs/campaign-20261206"))
parser.add_argument("--repair", type=Path, default=Path("runs/repair-20261206"))
parser.add_argument("--out", type=Path, default=Path("results/2026-12-06-local"))
args = parser.parse_args()
records = []
for stage, root, expected in [("initial", args.initial, 12), ("repair", args.repair, 7)]:
    sources = sorted(root.glob("*/training.json"))
    if len(sources) != expected:
        raise ValueError(f"{stage}: expected {expected} complete fits, found {len(sources)}")
    for source in sources:
        training = read_json(source)
        directory = source.parent
        if sha256(directory / "weights.npz") != training["weights_sha256"]:
            raise ValueError(f"Training weights changed: {directory}")
        destination = args.out / "training-history" / stage / directory.name
        destination.mkdir(parents=True, exist_ok=True)
        for name in ("training.json", "weights.npz", "training_source.json", "migration.json"):
            if (directory / name).exists():
                shutil.copyfile(directory / name, destination / name)
        handoff = directory / "cpu-handoff"
        if handoff.exists():
            migration = read_json(directory / "migration.json")
            if sha256(handoff / "checkpoint.pt") != migration["checkpoint_sha256"]:
                raise ValueError("CPU handoff checkpoint changed")
            if sha256(handoff / "weights.npz") != migration["best_weights_sha256"]:
                raise ValueError("CPU handoff best weights changed")
            shutil.copytree(handoff, destination / "cpu-handoff", dirs_exist_ok=True)
        best = next(r for r in training["history"] if r["epoch"] == training["best_epoch"])
        records.append(
            {
                "stage": stage,
                "name": directory.name,
                "family": training.get("family", "recurrent"),
                "seed": training["seed"],
                "hidden": training["hidden"],
                "epochs_run": len(training["history"]),
                "selected_epoch": training["best_epoch"],
                "best_validation_accuracy": best["validation_accuracy"],
                "best_validation_loss": best["validation_loss"],
                "fit_elapsed_seconds": training["duration_seconds"],
                "runtime_phases": training.get(
                    "runtime_phases",
                    [{"device": "cpu", "duration_seconds": training["duration_seconds"]}],
                ),
                "weights_sha256": training["weights_sha256"],
                "training_metadata_sha256": sha256(source),
                "training_joules": None,
            }
        )
setup_attempts = []
for path in sorted(args.repair.glob("*-aborted.json")):
    record = read_json(path)
    setup_attempts.append(
        {"name": path.stem, "reason": record["reason"], "cpu_seconds": record["cpu_seconds"]}
    )
source = args.repair / "training-source"
if source.exists():
    archive = args.out / "training-history/cpu-training-source"
    archive.mkdir(parents=True, exist_ok=True)
    sources = []
    for path in sorted(source.iterdir()):
        destination = archive / (path.name + ".txt" if path.suffix == ".py" else path.name)
        shutil.copyfile(path, destination)
        sources.append(
            {"original": path.name, "archived": destination.name, "sha256": sha256(path)}
        )
    write_json(
        archive / "manifest.json",
        {
            "files": sources,
            "scope": (
                "CPU repair source snapshot before formatting. Pilot workers loaded this version; "
                "replication workers loaded a formatting-equivalent version. "
                "The preserved handoff checkpoints are the exact continuation inputs."
            ),
        },
    )
check = Path("runs/cuda-training-check/result.json")
if check.exists():
    shutil.copyfile(check, args.out / "training-history/cuda-continuation-check.json")
if (args.repair / "cuda-runtime.json").exists():
    shutil.copyfile(
        args.repair / "cuda-runtime.json", args.out / "training-history/cuda-runtime.json"
    )
write_json(
    args.out / "training-history/manifest.json",
    {
        "fits": records,
        "interrupted_setup_attempts": setup_attempts,
        "summed_fit_elapsed_seconds": sum(r["fit_elapsed_seconds"] for r in records),
        "scope": (
            "Sum of per-fit elapsed training, validation, checkpoint and compilation time. "
            "Concurrent fits overlap; this is not campaign wall time or CPU time. "
            "Data preparation/import/setup checks excluded. "
            "Interrupted setup costs are separate CPU seconds."
        ),
        "architecture_selection": (
            "Validation only; initial and repair searches have unequal total budgets."
        ),
        "energy": "Not measured; no conversion from seconds to joules.",
        "cpu_handoff": (
            "Preserved checkpoint includes Adam, shuffle/RNG states and completed history; "
            "matching best weights are beside it. Use torch.load(..., weights_only=True)."
        ),
    },
)
print(
    "Published",
    len(records),
    "completed fit histories and",
    len(setup_attempts),
    "interrupted setup records",
)
