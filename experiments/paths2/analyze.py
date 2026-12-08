"""Frozen analysis for the second, local useful-path experiment."""

import argparse
import gzip
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

NAMES = [
    "fixed1",
    "fixed2",
    "fixed3",
    "fixed4",
    "mixture",
    "legacy",
    "indexed",
    "bounded",
    "directed",
    "retained",
]
WORKLOADS = ["switch", "gaps", "noise"]
SEEDS = [307, 401, 503]
SOURCES = [
    "native/include/learnedfilter/paths.hpp",
    "native/src/paths.cpp",
    "native/include/learnedfilter/paths2.hpp",
    "native/src/paths2.cpp",
    "native/tests/test_paths2.cpp",
    "experiments/paths2/CMakeLists.txt",
    "experiments/paths2/experiment.cpp",
    "experiments/paths2/PLAN.md",
    "experiments/paths2/analyze.py",
    "experiments/paths2/test_analysis.py",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def read(folder):
    p = folder / "predictions.csv"
    if not p.exists():
        p = p.with_suffix(".csv.gz")
    a = np.genfromtxt(p, delimiter=",", names=True)
    m = json.loads((folder / "models.json").read_text())
    if m["phase_trials"] != 30000 or len(a) != 90000:
        raise ValueError("Incomplete study stream")
    if not np.array_equal(a["trial"], np.arange(1, 90001)):
        raise ValueError("Trial alignment")
    if not np.array_equal(a["phase"], np.repeat(np.arange(3), 30000)):
        raise ValueError("Phase alignment")
    if not np.isin(a["label"], [0, 1]).all():
        raise ValueError("Nonbinary outcome")
    for name in NAMES:
        if not (np.isfinite(a[name]).all() and ((a[name] > 0) & (a[name] < 1)).all()):
            raise ValueError("Invalid probability")
    if not np.array_equal(a["legacy"], a["indexed"]):
        raise ValueError("Indexed probabilities differ")
    if m["models"]["legacy"]["records"] != m["models"]["indexed"]["records"]:
        raise ValueError("Indexed final semantic records differ")
    return a, m


def correct(a, name):
    return (a[name] >= 0.5) == a["label"]


def bound(reference, candidate, block=500):
    if len(reference) != len(candidate) or len(reference) % block or len(reference) < block:
        raise ValueError("Unpaired or incomplete blocks")
    delta = np.asarray(reference, dtype=float) - np.asarray(candidate, dtype=float)
    blocks = delta.reshape(-1, block).mean(axis=1)
    rng = np.random.default_rng(20261208)
    indices = rng.integers(len(blocks), size=(10000, len(blocks)))
    return {
        "loss_pp": float(100 * delta.mean()),
        "upper95_pp": float(100 * np.quantile(blocks[indices].mean(axis=1), 0.95, method="linear")),
    }


def windows(phase):
    start, end = phase * 30000, (phase + 1) * 30000
    return {
        "full": slice(start, end),
        "first2000": slice(start, start + 2000),
        "last5000": slice(end - 5000, end),
    }


def summarize_array(a, metadata):
    summary = {"seed": metadata["seed"], "workload": metadata["workload"], "models": {}}
    for name in NAMES:
        model = metadata["models"][name]
        result = {k: v for k, v in model.items() if k != "records"}
        result["median_cpu"] = float(np.median(model["loop_cpu"]))
        result["median_frozen_prediction_cpu"] = float(np.median(model["frozen_prediction_cpu"]))
        good = correct(a, name)
        loss = -np.log(np.where(a["label"], a[name], 1 - a[name]))
        result["full_stream_log_loss"] = float(loss.mean())
        result["phases"] = [
            {
                w: {"accuracy": float(100 * good[sl].mean()), "log_loss": float(loss[sl].mean())}
                for w, sl in windows(phase).items()
            }
            for phase in range(3)
        ]
        summary["models"][name] = result
    return summary


def summarize(folder):
    result = [summarize_array(*read(folder / w)) for w in WORKLOADS]
    write(folder / "summary.json", result)
    for work in result:
        print(work["workload"])
        for name in NAMES:
            model = work["models"][name]
            print(
                name,
                [round(p["last5000"]["accuracy"], 2) for p in model["phases"]],
                "cpu",
                round(model["median_cpu"], 4),
                "bytes",
                model["peak_bytes"],
            )
    return result


def freeze(base):
    if (base / "freeze.json").exists() or any((base / f"seed-{s}").exists() for s in SEEDS):
        raise ValueError("Freeze must precede evaluation and cannot be overwritten")
    validation = summarize(base / "seed-211")
    reference = {}
    for work in validation:
        candidates = ["fixed1", "fixed2", "fixed3", "fixed4", "mixture"]
        reference[work["workload"]] = min(
            candidates,
            key=lambda n: (
                work["models"][n]["full_stream_log_loss"],
                work["models"][n]["peak_bytes"],
                n,
            ),
        )
    binary = Path("build/paths2/paths2_experiment")
    result = {
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "references": reference,
        "source_sha256": {p: sha(p) for p in SOURCES},
        "binary": str(binary),
        "binary_sha256": sha(binary),
        "validation_sha256": sha(base / "seed-211" / "summary.json"),
        "development_sha256": sha(base / "seed-101" / "summary.json"),
        "evaluation_seeds": SEEDS,
        "workloads": WORKLOADS,
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "compiler": subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "parameters": {
            "active": 64,
            "candidate": 128,
            "dormant": 64,
            "admission_period": 8,
            "exploration_period": 64,
            "error_threshold": 0.12,
            "probe_min_visits": 32,
            "error_rate": 0.05,
            "reactivation_visits": 8,
            "dormant_trials": 65536,
            "decay": 0.99,
            "prior": 2,
            "utility_rate": 0.05,
            "rent": 0.02,
            "candidate_min_visits": 24,
            "stale_trials": 4096,
            "depth": 4,
            "alphabet": 16,
            "mixture_switch": 0.001,
            "mixture_prior": 1,
            "timing_repeats": 3,
            "bootstrap_draws": 10000,
            "bootstrap_seed": 20261208,
        },
    }
    write(base / "freeze.json", result)
    print("Frozen references:", reference)


def evaluate(base):
    frozen = json.loads((base / "freeze.json").read_text())
    for path, expected in frozen["source_sha256"].items():
        if sha(path) != expected:
            raise ValueError(f"Frozen source changed: {path}")
    if sha(frozen["binary"]) != frozen["binary_sha256"]:
        raise ValueError("Binary changed")
    if sha(base / "seed-211" / "summary.json") != frozen["validation_sha256"]:
        raise ValueError("Validation changed")
    report = {
        "references": frozen["references"],
        "primary_pass": True,
        "indexed_pass": True,
        "directed_pass": True,
        "retention_pass": True,
        "runs": [],
    }
    for seed in SEEDS:
        for workload in WORKLOADS:
            a, m = read(base / f"seed-{seed}" / workload)
            if m["seed"] != seed or m["workload"] != workload:
                raise ValueError("Wrong seed or workload")
            result = summarize_array(a, m)
            models = result["models"]
            ref = frozen["references"][workload]
            result["reference"] = ref
            result["retained_cpu_ratio"] = (
                models["retained"]["median_cpu"] / models[ref]["median_cpu"]
            )
            result["retained_memory_ratio"] = (
                models["retained"]["peak_bytes"] / models[ref]["peak_bytes"]
            )
            result["indexed_cpu_ratio"] = (
                models["indexed"]["median_cpu"] / models["legacy"]["median_cpu"]
            )
            primary = result["retained_cpu_ratio"] <= 1 and result["retained_memory_ratio"] <= 1
            result["comparisons"] = []
            for phase in range(3):
                for window, sl in windows(phase).items():
                    block = 200 if window == "first2000" else 500
                    row = {"phase": phase, "window": window}
                    for left, right in [
                        (ref, "retained"),
                        ("bounded", "directed"),
                        ("directed", "retained"),
                    ]:
                        row[f"{right}_vs_{left}"] = bound(
                            correct(a, left)[sl], correct(a, right)[sl], block
                        )
                    primary &= row[f"retained_vs_{ref}"]["upper95_pp"] <= 1
                    if workload != "noise" and window == "full":
                        report["directed_pass"] &= row["directed_vs_bounded"]["upper95_pp"] <= 1
                        report["retention_pass"] &= row["retained_vs_directed"]["upper95_pp"] <= 1
                    if workload != "noise" and phase == 2 and window == "first2000":
                        report["retention_pass"] &= row["retained_vs_directed"]["upper95_pp"] < 0
                    result["comparisons"].append(row)
            if workload == "noise":
                report["directed_pass"] &= (
                    models["directed"]["counters"]["proposals"]
                    <= 0.5 * models["bounded"]["counters"]["proposals"]
                )
            result["primary_pass"] = bool(primary)
            report["primary_pass"] &= bool(primary)
            report["indexed_pass"] &= result["indexed_cpu_ratio"] <= 0.5
            report["runs"].append(result)
    write(base / "analysis.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))


def compress(base):
    for path in sorted(base.glob("seed-*/*/predictions.csv")):
        dest = path.with_suffix(".csv.gz")
        if dest.exists():
            raise ValueError("Compressed predictions already exist")
        raw = path.read_bytes()
        dest.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
        if gzip.decompress(dest.read_bytes()) != raw:
            raise ValueError("Compression round trip")
        path.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["summarize", "freeze", "evaluate", "compress"])
    p.add_argument("directory", type=Path)
    a = p.parse_args()
    globals()[a.command](a.directory)


if __name__ == "__main__":
    main()
