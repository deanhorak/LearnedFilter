"""Publish compact auditable prediction tables and speaker-paired accuracy results."""

import argparse
import csv
import gzip
import shutil
from pathlib import Path

import numpy as np

from learnedfilter.io import read_json, sha256, write_json
from learnedfilter.statistics import accuracy_loss, simultaneous_loss_lower


def load_predictions(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/campaign-20261206"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--out", type=Path, default=Path("results/2026-12-06-local"))
    args = parser.parse_args()
    frozen = read_json(args.root / "frozen-selection.json")
    if frozen.get("family_selection_sha256") is not None:
        if sha256(args.root / "family-selection.json") != frozen["family_selection_sha256"]:
            raise ValueError("Validation architecture selection changed")
    for path, digest in frozen["analysis_sources_sha256"].items():
        if sha256(path) != digest:
            raise ValueError("Frozen analysis plan changed")
    evaluation = read_json(args.root / "test-evaluation.json")
    if evaluation["frozen_selection_sha256"] != sha256(args.root / "frozen-selection.json"):
        raise ValueError("Selection changed after test evaluation")
    args.out.mkdir(parents=True, exist_ok=True)
    configurations = frozen["configurations"]
    predictions, summaries = {}, {}
    for result in evaluation["results"]:
        prefix = result["prefix"]
        if sha256(prefix + ".csv") != result["predictions_sha256"]:
            raise ValueError("Test predictions changed")
        if sha256(prefix + ".json") != result["summary_sha256"]:
            raise ValueError("Test activity summary changed")
        predictions[result["id"]] = load_predictions(prefix + ".csv")
        summaries[result["id"]] = read_json(prefix + ".json")
    records = read_json(args.prepared / "test_clips.json")["clips"]
    speakers = [r["speaker"] for r in records]
    labels = read_json(args.prepared / "metadata.json")["labels"]
    rows, matched, execution = [], [], []
    for config in configurations:
        key, seed = config["id"], config["seed"]
        reference_name = frozen["quality_references"][str(seed)]
        reference_mode = "dense" if reference_name.startswith("h") else reference_name.split("-")[0]
        reference_key = f"{reference_name}-{reference_mode}-0"
        candidate, reference = predictions[key], predictions[reference_key]
        np.testing.assert_array_equal(candidate[:, :2], reference[:, :2])
        stats = accuracy_loss(reference[:, 2], candidate[:, 2], candidate[:, 1], speakers)
        histogram = np.asarray(summaries[key]["histogram"])
        activity = None
        if config["mode"] in {"accepted", "sparse"}:
            activity = float(
                np.arange(len(histogram)) @ histogram / histogram.sum() / (len(histogram) - 1)
            )
            dense = predictions[f"{config['model']}-dense-0"]
            matched.append(
                {
                    "id": key,
                    **accuracy_loss(dense[:, 2], candidate[:, 2], candidate[:, 1], speakers),
                }
            )
            if config["mode"] == "sparse":
                accepted_key = f"{config['model']}-accepted-{config['lambda']:g}"
                if accepted_key in predictions:
                    execution.append(
                        {
                            "id": key,
                            "accepted_reference": accepted_key,
                            **accuracy_loss(
                                predictions[accepted_key][:, 2],
                                candidate[:, 2],
                                candidate[:, 1],
                                speakers,
                            ),
                        }
                    )
        rows.append(
            {
                "id": key,
                "model": config["model"],
                "seed": seed,
                "mode": config["mode"],
                "purpose": config["purpose"],
                "lambda": config["lambda"],
                "quality_reference": reference_key,
                **stats,
                "quality_gate_passed": stats["loss_upper_95"] <= 0.01,
                "mean_activity_fraction": activity,
                "native_state_bytes": summaries[key]["state_bytes"],
                "quiet_frame_fraction": (
                    float(histogram[0] / histogram.sum()) if activity is not None else None
                ),
                "dense_frame_fraction": float(summaries[key]["dense_frames"] / histogram.sum()),
                "changed_coordinate_histogram": histogram.tolist(),
            }
        )
    recurrent = [
        c
        for c in configurations
        if c["model"].startswith("h") and c["purpose"] != "numeric diagnostic"
    ]
    reference_columns = []
    for config in recurrent:
        name = frozen["quality_references"][str(config["seed"])]
        mode = "dense" if name.startswith("h") else name.split("-")[0]
        reference_columns.append(predictions[f"{name}-{mode}-0"][:, 2])
    joint = simultaneous_loss_lower(
        np.stack(reference_columns, axis=1),
        np.stack([predictions[c["id"]][:, 2] for c in recurrent], axis=1),
        predictions[recurrent[0]["id"]][:, 1],
        speakers,
    )
    joint["ids"] = [c["id"] for c in recurrent]
    write_json(args.out / "simultaneous-quality-band.json", joint)
    write_json(
        args.out / "accuracy.json",
        {
            "frozen_selection_sha256": sha256(args.root / "frozen-selection.json"),
            "comparisons": rows,
            "matched_dense_comparisons": matched,
            "sparse_vs_accepted_comparisons": execution,
            "scope": "clean test accuracy; no wall-energy result inferred",
        },
    )
    with (args.out / "accuracy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for split in ("validation", "test"):
        clips = read_json(args.prepared / f"{split}_clips.json")["clips"]
        matrix = (
            predictions
            if split == "test"
            else {
                c["id"]: load_predictions(c["validation_prefix"] + ".csv") for c in configurations
            }
        )
        with gzip.open(args.out / f"{split}-predictions.csv.gz", "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "speaker", "target"] + [c["id"] for c in configurations])
            for index, record in enumerate(clips):
                writer.writerow(
                    [record["path"], record["speaker"], labels.index(record["label"])]
                    + [int(matrix[c["id"]][index, 2]) for c in configurations]
                )
    recalls = []
    for key, array in predictions.items():
        for target, label in enumerate(labels):
            selected = array[:, 1] == target
            recalls.append(
                {
                    "id": key,
                    "label": label,
                    "clips": int(selected.sum()),
                    "recall": float(np.mean(array[selected, 2] == target)),
                }
            )
    write_json(args.out / "per-class-recall.json", {"records": recalls, "labels": labels})
    models = sorted({c["model"] for c in configurations})
    model_manifest = []
    for name in models:
        source, destination = args.root / name, args.out / "models" / name
        destination.mkdir(parents=True, exist_ok=True)
        for filename in (
            "weights.npz",
            "frontend.npz",
            "training.json",
            "model.lf",
            "model.json",
            "model.bin",
            "audit.csv",
            "audit.json",
            "audit-rebuild8.csv",
            "audit-rebuild8.json",
            "evaluation-inputs.json",
            "training_source.json",
            "migration.json",
        ):
            if (source / filename).exists():
                shutil.copyfile(source / filename, destination / filename)
        if (source / "calibration").exists():
            (destination / "calibration").mkdir(exist_ok=True)
            for filename in ("scales.npz", "calibration.json"):
                shutil.copyfile(
                    source / "calibration" / filename, destination / "calibration" / filename
                )
        training = read_json(source / "training.json")
        with np.load(source / "weights.npz", allow_pickle=False) as weights:
            parameters = sum(
                weights[key].size
                for key in weights.files
                if key not in {"family", "leak", "pooling", "zeta", "nu"}
            )
            if "gate_bias" in weights and weights["gate_bias"].size:
                parameters += 2
        native = source / ("model.lf" if name.startswith("h") else "model.bin")
        selected = next(
            row for row in training["history"] if row["epoch"] == training["best_epoch"]
        )
        model_manifest.append(
            {
                "model": name,
                "parameters": parameters,
                "parameter_bytes_fp32": parameters * 4,
                "native_bundle_bytes": native.stat().st_size,
                "native_bundle_sha256": sha256(native),
                "epochs_run": len(training["history"]),
                "selected_epoch": training["best_epoch"],
                "selected_validation_accuracy": selected["validation_accuracy"],
                "fit_elapsed_seconds": training["duration_seconds"],
                "training_joules": None,
                "fit_time_scope": "fit/validation/checkpoints; excludes preparation and import",
                "family": training.get("family", name.split("-")[0]),
            }
        )
    write_json(
        args.out / "models/manifest.json",
        {
            "labels": labels,
            "models": model_manifest,
            "frontend_sha256": sha256(args.prepared / "frontend.npz"),
            "formats": {
                "recurrent": "LFLT0001 or LFLT0002 includes frontend/scales",
                "baselines": "LFBAS001; shared frontend supplied by a recurrent bundle",
            },
            "dataset_attribution": "Pete Warden, Speech Commands v0.02, CC BY 4.0 (audio excluded)",
        },
    )
    shutil.copyfile(args.prepared / "frontend.npz", args.out / "models/frontend.npz")
    (args.out / "models/labels.txt").write_text("\n".join(labels) + "\n")
    for name in (
        "frozen-selection.json",
        "family-selection.json",
        "test-evaluation.json",
        "environment.json",
        "build-environment.json",
        "frontend-audit.json",
        "training-memory-observations.json",
    ):
        if (args.root / name).exists():
            shutil.copyfile(args.root / name, args.out / name)
    print("Published analysis artifacts to", args.out, flush=True)


if __name__ == "__main__":
    main()
