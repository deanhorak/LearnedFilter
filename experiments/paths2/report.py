"""Post-evaluation presentation only; does not select models or alter frozen gates."""

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
COLORS = {
    "mixture": "#202d3a",
    "legacy": "#a2a6ac",
    "bounded": "#a85422",
    "directed": "#2473b0",
    "retained": "#08846f",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = json.loads((args.directory / "analysis.json").read_text())
    tables = [
        "# All controls on fresh evaluation streams\n",
        "Accuracy is percent, averaged equally over seeds 307, 401 and 503. "
        "A/B/A are entire 30,000-example phases; early/late restored A are its first "
        "2,000/last 5,000 examples. Log loss is the full-stream mean in nats. "
        "CPU is the median across the three per-seed medians, in milliseconds per "
        "90,000-example predict-and-learn loop. Payload is the largest observed "
        "model payload across these seeds, in bytes. These aggregates do not replace "
        "the per-seed gates in analysis.json.\n",
    ]
    for workload in WORKLOADS:
        runs = [r for r in report["runs"] if r["workload"] == workload]
        tables += [
            f"## {workload}\n",
            "| Model | A | B | Restored A | Early A | Late A | Log loss | CPU ms | Payload B |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in NAMES:
            models = [r["models"][name] for r in runs]
            accuracies = [
                stats.mean(m["phases"][p]["full"]["accuracy"] for m in models) for p in range(3)
            ]
            accuracies += [
                stats.mean(m["phases"][2][w]["accuracy"] for m in models)
                for w in ["first2000", "last5000"]
            ]
            values = " | ".join(f"{a:.2f}" for a in accuracies)
            tables.append(
                f"| {name} | {values} | "
                f"{stats.mean(m['full_stream_log_loss'] for m in models):.4f} | "
                f"{1000 * stats.median(m['median_cpu'] for m in models):.3f} | "
                f"{max(m['peak_bytes'] for m in models):,} |"
            )
        tables.append("")
    (args.output / "tables.md").write_text("\n".join(tables).rstrip() + "\n")

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, workload in zip(axes, WORKLOADS, strict=True):
        curves = {}
        for seed in [307, 401, 503]:
            with (args.directory / f"seed-{seed}" / workload / "learning.csv").open() as f:
                curves[seed] = list(csv.DictReader(f))
        for name, color in COLORS.items():
            y = np.array(
                [[int(r["correct"]) / 10 for r in curves[s] if r["model"] == name] for s in curves]
            )
            ax.plot(np.arange(1, 91), y.mean(axis=0), color=color, label=name, linewidth=1.5)
        for boundary in [30, 60]:
            ax.axvline(boundary, color="#aaaaaa", linestyle=":", linewidth=1)
        ax.set(
            title=workload,
            xlabel="Examples seen (thousands)",
            ylabel="Accuracy per 1,000 examples (%)",
            ylim=(45, 55) if workload == "noise" else (45, 100),
        )
        ax.grid(axis="y", alpha=0.15)
    axes[0].legend(loc="lower right", fontsize=9, ncol=2)
    fig.suptitle("Online prediction before each update · mean of three fresh streams")
    fig.savefig(args.output / "learning.png", dpi=160)
    fig.savefig(args.output / "learning.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for j, workload in enumerate(WORKLOADS):
        runs = [r for r in report["runs"] if r["workload"] == workload]
        for ax, key, factor in [(axes[0], "median_cpu", 1000), (axes[1], "peak_bytes", 1 / 1024)]:
            values = [factor * stats.median(r["models"][n][key] for r in runs) for n in NAMES]
            ax.barh(
                np.arange(len(NAMES)) + (j - 1) * 0.25,
                values,
                height=0.23,
                label=workload,
                color=["#2473b0", "#08846f", "#bd7835"][j],
            )
            ax.set_yticks(np.arange(len(NAMES)), NAMES)
            ax.set_xscale("log")
            ax.invert_yaxis() if j == 0 else None
            ax.grid(axis="x", alpha=0.15)
    axes[0].set(xlabel="Full predict-and-learn loop CPU (ms, log scale)", title="90,000 examples")
    axes[1].set(xlabel="Peak model payload (KiB, log scale)", title="All learning state charged")
    axes[1].legend(loc="lower right")
    fig.suptitle("Local costs · median across three per-seed measurements")
    fig.savefig(args.output / "costs.png", dpi=160)
    fig.savefig(args.output / "costs.svg")
    plt.close(fig)

    costs = {
        "streams": 15,
        "unique_examples": 1_350_000,
        "models_per_stream": 10,
        "timing_repeats": 3,
        "training_updates": 40_500_000,
        "frozen_prediction_replays": 40_500_000,
    }
    for field in ["loop_cpu", "construction_cpu", "frozen_prediction_cpu"]:
        costs[field + "_seconds_sum"] = sum(
            sum(m[field])
            for seed in [101, 211, 307, 401, 503]
            for workload in WORKLOADS
            for m in json.loads(
                (args.directory / f"seed-{seed}" / workload / "models.json").read_text()
            )["models"].values()
        )
    costs["excluded"] = (
        "Initial development attempt (8.1 million additional training updates and "
        "frozen predictions), generation, serialization, analysis, tests and compilation. "
        "This is measured model work, not total project CPU or wall time."
    )
    (args.output / "study-costs.json").write_text(json.dumps(costs, indent=2) + "\n")


if __name__ == "__main__":
    main()
