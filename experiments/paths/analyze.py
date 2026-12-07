"""Predeclared, paired analysis of the local C++ useful-path experiment."""

import argparse
import csv
import gzip
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

MODELS = ["root", "fixed1", "fixed2", "fixed3", "fixed4", "adaptive", "grow_only", "support_only"]
EVALUATION_SEEDS = [47, 71, 89]
SOURCE_FILES = [
    "experiments/paths/PLAN.md",
    "experiments/paths/CMakeLists.txt",
    "experiments/paths/experiment.cpp",
    "experiments/paths/analyze.py",
    "experiments/paths/test_analysis.py",
    "native/include/learnedfilter/paths.hpp",
    "native/src/paths.cpp",
    "native/tests/test_paths.cpp",
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_predictions(directory):
    path = directory / "predictions.csv"
    if not path.exists():
        path = path.with_suffix(".csv.gz")
    array = np.genfromtxt(path, delimiter=",", names=True)
    metadata = json.loads((directory / "models.json").read_text())
    n = metadata["phase_trials"]
    if len(array) != 3 * n or n != 30000:
        raise ValueError("Analysis requires three complete 30,000-example phases")
    if not np.array_equal(array["trial"], np.arange(1, len(array) + 1)):
        raise ValueError("Missing or unordered trials")
    if not np.array_equal(array["phase"], np.repeat(np.arange(3), n)):
        raise ValueError("Incorrect phase labels")
    if not np.isin(array["label"], [0, 1]).all():
        raise ValueError("Invalid labels")
    for name in MODELS:
        if not (np.isfinite(array[name]).all() and ((array[name] > 0) & (array[name] < 1)).all()):
            raise ValueError("Invalid probabilities")
    return array, metadata


def correctness(array, name):
    return ((array[name] >= 0.5) == array["label"]).astype(float)


def paired_bound(reference, candidate):
    """Loss = reference accuracy - candidate accuracy, in percentage points."""
    if len(reference) != 5000 or len(candidate) != 5000:
        raise ValueError("Frozen comparison window is 5,000 examples")
    differences = np.asarray(reference, dtype=float) - np.asarray(candidate, dtype=float)
    blocks = differences.reshape(10, 500).mean(axis=1)
    indices = np.random.default_rng(20261207).integers(0, 10, size=(10000, 10))
    samples = blocks[indices].mean(axis=1)
    return {
        "loss_pp": float(differences.mean() * 100),
        "upper95_pp": float(np.quantile(samples, 0.95, method="linear") * 100),
    }


def summarize(directory):
    array, metadata = read_predictions(directory)
    result = {"seed": metadata["seed"], "models": {}}
    for name in MODELS:
        p = array[name]
        correct = correctness(array, name)
        loss = -np.log(np.where(array["label"], p, 1 - p))
        model = metadata["models"][name]
        result["models"][name] = {
            key: model[key]
            for key in ["bytes", "peak_bytes", "cpu_seconds", "contexts", "counters"]
        }
        phases = []
        for phase in range(3):
            start, end = phase * 30000, (phase + 1) * 30000
            row = {}
            for label, sl in [
                ("full", slice(start, end)),
                ("first2000", slice(start, start + 2000)),
                ("last5000", slice(end - 5000, end)),
            ]:
                row[label] = {
                    "accuracy_percent": float(correct[sl].mean() * 100),
                    "log_loss_nats": float(loss[sl].mean()),
                }
            phases.append(row)
        result["models"][name]["phases"] = phases
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def freeze(base, binary):
    destination = base / "freeze.json"
    if destination.exists() or any((base / f"seed-{s}").exists() for s in EVALUATION_SEEDS):
        raise ValueError("Cannot freeze after evaluation or overwrite a freeze")
    validation = summarize(base / "seed-23")
    write_json(base / "validation.json", validation)
    eligible = []
    for order in range(1, 5):
        if all(
            validation["models"]["fixed4"]["phases"][phase]["last5000"]["accuracy_percent"]
            - validation["models"][f"fixed{order}"]["phases"][phase]["last5000"]["accuracy_percent"]
            <= 1.0 + 1e-12
            for phase in range(3)
        ):
            eligible.append(f"fixed{order}")
    snapshot = {
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "reference": eligible[0],
        "eligible_fixed": eligible,
        "evaluation_seeds": EVALUATION_SEEDS,
        "validation_sha256": digest(base / "validation.json"),
        "plan_sha256": digest("experiments/paths/PLAN.md"),
        "source_sha256": {path: digest(path) for path in SOURCE_FILES},
        "binary_path": str(binary),
        "binary_sha256": digest(binary),
        "base_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "compiler": subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
        "platform": platform.platform(),
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "analysis_numpy": np.__version__,
        "local_processing_only": True,
        "parameters": {
            "alphabet": 16,
            "depth": 4,
            "active_budget": 64,
            "candidate_budget": 128,
            "min_visits": 24,
            "stale_trials": 4096,
            "maintenance_period": 64,
            "decay": 0.99,
            "prior": 2.0,
            "utility_rate": 0.05,
            "rent": 0.02,
            "phase_trials": 30000,
            "bootstrap_block": 500,
            "bootstrap_draws": 10000,
            "bootstrap_seed": 20261207,
        },
    }
    write_json(destination, snapshot)
    print(json.dumps({"reference": eligible[0], "freeze": str(destination)}, indent=2))


def evaluate(base):
    frozen = json.loads((base / "freeze.json").read_text())
    for path, expected in frozen["source_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Frozen source changed: {path}")
    if digest(frozen["binary_path"]) != frozen["binary_sha256"]:
        raise ValueError("Frozen executable changed")
    if digest(base / "validation.json") != frozen["validation_sha256"]:
        raise ValueError("Validation evidence changed")
    reference = frozen["reference"]
    report = {"reference": reference, "seeds": [], "primary_pass": True, "maintenance_pass": True}
    for seed in EVALUATION_SEEDS:
        directory = base / f"seed-{seed}"
        array, metadata = read_predictions(directory)
        if metadata["seed"] != seed:
            raise ValueError("Incorrect stream seed")
        summary = summarize(directory)
        adaptive = correctness(array, "adaptive")
        comparisons = []
        ratio = (
            metadata["models"]["adaptive"]["peak_bytes"]
            / metadata["models"][reference]["peak_bytes"]
        )
        for phase in range(3):
            end = (phase + 1) * 30000
            sl = slice(end - 5000, end)
            row = {"phase": phase}
            for name in [reference, "grow_only", "support_only", "root"]:
                row[name] = paired_bound(correctness(array, name)[sl], adaptive[sl])
            row["primary_pass"] = bool(row[reference]["upper95_pp"] <= 1.0 and ratio <= 0.5)
            report["primary_pass"] &= row["primary_pass"]
            if phase:
                report["maintenance_pass"] &= bool(row["grow_only"]["upper95_pp"] < 0)
            comparisons.append(row)
        summary["comparisons_last5000"] = comparisons
        summary["peak_payload_ratio"] = ratio
        report["seeds"].append(summary)
    write_json(base / "analysis.json", report)
    print(
        json.dumps(
            {key: report[key] for key in ["reference", "primary_pass", "maintenance_pass"]},
            indent=2,
        )
    )
    return report


def compress(base):
    for seed in [11, 23, *EVALUATION_SEEDS]:
        for name in ["predictions", "events"]:
            path = base / f"seed-{seed}" / f"{name}.csv"
            if path.exists():
                zipped = path.with_suffix(".csv.gz")
                if zipped.exists():
                    raise ValueError(f"Refusing to overwrite {zipped}")
                raw = path.read_bytes()
                zipped.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
                if gzip.decompress(zipped.read_bytes()) != raw:
                    raise ValueError("Compression round trip failed")
                path.unlink()


def plot(base):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = json.loads((base / "analysis.json").read_text())
    reference = report["reference"]
    names = [reference, "adaptive", "grow_only", "support_only"]
    colors = ["#444444", "#006aa7", "#b45517", "#8a589b"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True, layout="constrained")
    for name, color in zip(names, colors, strict=True):
        series = []
        for seed in EVALUATION_SEEDS:
            with (base / f"seed-{seed}" / "learning.csv").open() as handle:
                rows = [row for row in csv.DictReader(handle) if row["model"] == name]
            series.append(np.array([float(row["correct"]) / 10 for row in rows]))
        x = np.array([int(row["end"]) / 1000 for row in rows])
        values = np.array(series)
        axes[0].plot(x, values.mean(axis=0), label=name, color=color, linewidth=1.7)
        axes[0].fill_between(x, values.min(axis=0), values.max(axis=0), color=color, alpha=0.1)
    for name, color in zip(names[1:], colors[1:], strict=True):
        series = []
        for seed in EVALUATION_SEEDS:
            with (base / f"seed-{seed}" / "learning.csv").open() as handle:
                rows = [row for row in csv.DictReader(handle) if row["model"] == name]
            series.append([int(row["active"]) for row in rows])
        axes[1].plot(x, np.mean(series, axis=0), label=name, color=color)
    axes[0].axhline(94.0625, linestyle=":", color="#999999", label="expected oracle")
    axes[0].set_ylabel("Accuracy per 1,000 examples (%)")
    axes[0].set_title(
        "Useful-path experiment: fresh streams 47, 71 and 89\nLines: seed mean; bands: seed range"
    )
    axes[1].set_ylabel("Active paths (seed mean)")
    axes[1].set_xlabel("Examples observed (thousands)")
    for axis in axes:
        for boundary in [30, 60]:
            axis.axvline(boundary, linestyle="--", color="#aaaaaa")
        axis.grid(alpha=0.2)
        axis.legend(loc="lower right", ncol=2)
    fig.savefig(base / "learning.png", dpi=160)
    fig.savefig(base / "learning.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["summarize", "freeze", "evaluate", "compress", "plot"])
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--binary", type=Path, default=Path("build/paths/learnedfilter_paths_experiment")
    )
    args = parser.parse_args()
    if args.command == "summarize":
        result = summarize(args.directory)
        write_json(args.directory / "summary.json", result)
        for name in MODELS:
            values = [
                round(p["last5000"]["accuracy_percent"], 2)
                for p in result["models"][name]["phases"]
            ]
            print(name, values)
    elif args.command == "freeze":
        freeze(args.directory, args.binary)
    elif args.command == "evaluate":
        evaluate(args.directory)
    elif args.command == "compress":
        compress(args.directory)
    elif args.command == "plot":
        plot(args.directory)


if __name__ == "__main__":
    main()
