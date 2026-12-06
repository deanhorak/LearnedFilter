"""Create standalone scientific figures from the published local campaign artifacts."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from learnedfilter.io import read_json  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results", type=Path, default=Path("results/2026-12-06-local"))
args = parser.parse_args()
rows = read_json(args.results / "accuracy.json")["comparisons"]
selected_lambda = read_json(args.results / "frozen-selection.json").get(
    "primary_incremental_lambda"
)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
)
colors = {"summary": "#667085", "h64": "#2563eb", "h128": "#0d9488", "cnn": "#d97706"}
families = [
    name
    for name in ["summary", "h64", "h128", "cnn"]
    if any(r["model"].startswith(name + "-") for r in rows)
]
family_labels = {
    "summary": "Summary linear",
    "h64": "Recurrent 64",
    "h128": "Recurrent 128",
    "cnn": "Causal CNN",
}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
for index, family in enumerate(families):
    for shift, seed in zip((-0.12, 0, 0.12), (11, 23, 47), strict=True):
        row = next(
            r
            for r in rows
            if r["model"] == f"{family}-s{seed}" and r["mode"] in {"dense", "summary", "cnn"}
        )
        axes[0].scatter(
            index + shift,
            row["candidate_accuracy"] * 100,
            color=colors[family],
            marker={11: "o", 23: "s", 47: "^"}[seed],
            s=55,
        )
axes[0].set_xticks(range(len(families)), [family_labels[name] for name in families])
axes[0].set_ylim(0, 100)
axes[0].set_ylabel("Held-out clean accuracy (%)")
axes[0].set_title("Fixed models, three training seeds")
axes[0].grid(axis="y", alpha=0.2)
for family in [name for name in families if name.startswith("h")]:
    for seed, style in zip((11, 23, 47), ("-", "--", ":"), strict=True):
        values = sorted(
            [r for r in rows if r["model"] == f"{family}-s{seed}" and r["mode"] == "sparse"],
            key=lambda r: r["lambda"],
        )
        axes[1].plot(
            [r["lambda"] for r in values],
            [r["mean_activity_fraction"] * 100 for r in values],
            linestyle=style,
            color=colors[family],
            marker=".",
            label=f"{family}, seed {seed}",
        )
axes[1].set(
    xlabel="Threshold multiplier λ",
    ylabel="Changed coordinates per frame (%)",
    ylim=(0, 100),
    title="Incremental activity on each candidate's own trajectory",
)
axes[1].set_xticks([0, 0.05, 0.1, 0.2, 0.4])
if selected_lambda is not None:
    axes[1].axvline(
        selected_lambda,
        color="#667085",
        alpha=0.5,
        linewidth=1,
        label=f"Selected λ={selected_lambda:g}",
    )
axes[1].grid(alpha=0.2)
axes[1].legend(fontsize=8, ncol=2)
fig.savefig(args.results / "accuracy-and-activity.svg")
fig.savefig(args.results / "accuracy-and-activity.png", dpi=180)
plt.close(fig)

matched = read_json(args.results / "accuracy.json")["matched_dense_comparisons"]
fig, axis = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
for seed, shift, marker in zip((11, 23, 47), (-0.004, 0, 0.004), ("o", "s", "^"), strict=True):
    configs = sorted(
        [r for r in rows if r["model"] == f"h128-s{seed}" and r["mode"] == "sparse"],
        key=lambda r: r["lambda"],
    )
    values = [next(r for r in matched if r["id"] == c["id"]) for c in configs]
    if not values:
        continue
    center = np.array([v["accuracy_loss"] for v in values]) * 100
    bounds = np.array([v["loss_ci95"] for v in values]) * 100
    positions = np.array([c["lambda"] + shift for c in configs])
    (line,) = axis.plot(positions, center, marker=marker, label=f"Seed {seed}")
    axis.vlines(positions, bounds[:, 0], bounds[:, 1], color=line.get_color())
    for side in (0, 1):
        axis.hlines(bounds[:, side], positions - 0.002, positions + 0.002, color=line.get_color())
axis.axhline(1, color="#b42318", linestyle="--", label="1 percentage point")
axis.axhline(0, color="#667085", linewidth=0.8)
if selected_lambda is not None:
    axis.axvline(
        selected_lambda, color="#667085", alpha=0.4, linewidth=1, label="Validation-selected λ"
    )
axis.set_xticks([0, 0.05, 0.1, 0.2, 0.4])
axis.set(
    xlabel="Threshold multiplier λ",
    ylabel="Accuracy loss vs matched dense (pp)",
    title="Incremental recognition: paired speaker-bootstrap 95% intervals",
)
axis.legend()
axis.grid(alpha=0.2)
fig.savefig(args.results / "incremental-accuracy-loss.svg")
fig.savefig(args.results / "incremental-accuracy-loss.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
for family in families:
    for seed, style in zip((11, 23, 47), ("-", "--", ":"), strict=True):
        training = read_json(args.results / "models" / f"{family}-s{seed}" / "training.json")
        history = training["history"]
        elapsed = np.cumsum([r["epoch_seconds"] for r in history]) / 60
        accuracy = [r["validation_accuracy"] * 100 for r in history]
        axes[0].plot(
            [r["epoch"] for r in history],
            accuracy,
            color=colors[family],
            linestyle=style,
            label=family if seed == 11 else None,
        )
        axes[1].plot(elapsed, accuracy, color=colors[family], linestyle=style)
for axis in axes:
    axis.set_ylim(0, 100)
    axis.set_ylabel("Validation accuracy (%)")
    axis.grid(alpha=0.2)
axes[0].set(xlabel="Epoch", title="Same data-exposure budget")
axes[0].legend()
axes[1].set(
    xlabel="Elapsed training time per fit (minutes)", title="Local fit time, including validation"
)
fig.savefig(args.results / "training-curves.svg")
fig.savefig(args.results / "training-curves.png", dpi=180)
plt.close(fig)

history_path = args.results / "training-history/manifest.json"
if history_path.exists():
    records = read_json(history_path)["fits"]
    groups = [
        ("recurrent", 64, "Leaky final\nH=64"),
        ("recurrent", 128, "Leaky final\nH=128"),
        ("leaky_mean", 128, "Leaky mean\nH=128"),
        ("fastgrnn_last", 128, "FastGRNN final\nH=128"),
        ("fastgrnn_mean", 128, "FastGRNN mean\nH=128"),
        ("cnn", None, "Causal CNN"),
    ]
    fig, axis = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    for index, (family, width, _label) in enumerate(groups):
        for row in records:
            if row["family"] != family or (width is not None and row["hidden"] != width):
                continue
            shift = {11: -0.10, 23: 0, 47: 0.10}[row["seed"]]
            axis.scatter(
                index + shift,
                row["best_validation_accuracy"] * 100,
                marker={11: "o", 23: "s", 47: "^"}[row["seed"]],
                s=60,
                color="#0d9488" if family.startswith("fastgrnn") else "#667085",
            )
    axis.set_xticks(range(len(groups)), [g[2] for g in groups])
    axis.set(
        ylabel="Best-checkpoint validation accuracy (%)",
        ylim=(0, 100),
        title="Recorded model repair: every completed recurrent fit and CNN control",
    )
    axis.grid(axis="y", alpha=0.2)
    fig.savefig(args.results / "training-repair.svg")
    fig.savefig(args.results / "training-repair.png", dpi=180)
    plt.close(fig)
