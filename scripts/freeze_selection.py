"""Lock every evaluated configuration and quality reference before test evaluation."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from learnedfilter.io import read_json, sha256, write_json
from learnedfilter.statistics import accuracy_loss


def predictions(prefix):
    return np.loadtxt(str(prefix) + ".csv", delimiter=",", skiprows=1, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/campaign-20261206"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--sparse-thresholds", action="store_true")
    parser.add_argument("--plan", type=Path, default=Path("results/2026-12-06-local/PLAN.md"))
    parser.add_argument(
        "--native", type=Path, default=Path("build/release/learnedfilter_experiment")
    )
    args = parser.parse_args()
    destination = args.root / "frozen-selection.json"
    if destination.exists():
        raise FileExistsError("The selection is already frozen")
    records = read_json(args.prepared / "validation_clips.json")["clips"]
    speakers = [r["speaker"] for r in records]
    configs, references, comparisons = [], {}, []
    for seed in (11, 23, 47):
        dense_choices = []
        names = [f"h{h}-s{seed}" for h in args.hidden_sizes] + [f"summary-s{seed}", f"cnn-s{seed}"]
        for name in names:
            directory = args.root / name
            training = read_json(directory / "training.json")
            if sha256(directory / "weights.npz") != training["weights_sha256"]:
                raise ValueError("Model changed after training")
            provenance = read_json(directory / "evaluation-inputs.json")
            if (
                provenance["native_executable_sha256"] != sha256(args.native)
                or provenance["prepared_metadata_sha256"] != sha256(args.prepared / "metadata.json")
                or provenance["weights_sha256"] != training["weights_sha256"]
            ):
                raise ValueError("Validation provenance differs from the requested frozen inputs")
            prefix = directory / ("validation-dense-0" if name.startswith("h") else "validation")
            score = read_json(str(prefix) + ".json")["accuracy"]
            dense_choices.append((score, name, prefix))
            modes = [("dense", 0)] if name.startswith("h") else [(name.split("-")[0], 0)]
            if name.startswith("h"):
                modes += [("accepted", value) for value in (0, 0.05, 0.1, 0.2, 0.4)]
                modes.append(("sparse", 0))
                if args.sparse_thresholds:
                    modes.extend(("sparse", value) for value in (0.05, 0.1, 0.2, 0.4))
            for mode, value in modes:
                p = directory / (
                    f"validation-{mode}-{value:g}" if name.startswith("h") else "validation"
                )
                configs.append(
                    {
                        "id": f"{name}-{mode}-{value:g}",
                        "model": name,
                        "seed": seed,
                        "mode": mode,
                        "purpose": (
                            "numeric diagnostic"
                            if mode == "sparse" and not args.sparse_thresholds
                            else "quality study"
                        ),
                        "lambda": value,
                        "validation_prefix": str(p),
                        "validation_predictions_sha256": sha256(str(p) + ".csv"),
                        "validation_summary_sha256": sha256(str(p) + ".json"),
                        "weights_sha256": training["weights_sha256"],
                        "bundle_sha256": sha256(
                            directory / ("model.lf" if name.startswith("h") else "model.bin")
                        ),
                        "training_metadata_sha256": sha256(directory / "training.json"),
                    }
                )
        _, reference_name, reference_path = max(dense_choices)
        reference = predictions(reference_path)
        references[str(seed)] = reference_name
        for config in [c for c in configs if c["seed"] == seed]:
            candidate = predictions(config["validation_prefix"])
            np.testing.assert_array_equal(reference[:, :2], candidate[:, :2])
            result = accuracy_loss(reference[:, 2], candidate[:, 2], reference[:, 1], speakers)
            comparisons.append(
                {
                    "id": config["id"],
                    "reference": reference_name,
                    **result,
                    "validation_quality_eligible": result["loss_upper_95"] <= 0.01,
                }
            )
    selected_lambda = None
    if args.sparse_thresholds:
        # A single validation choice must qualify across every seed and width.
        eligible = []
        for value in (0, 0.05, 0.1, 0.2, 0.4):
            ids = {c["id"] for c in configs if c["mode"] == "sparse" and c["lambda"] == value}
            relevant = [r for r in comparisons if r["id"] in ids]
            if relevant and all(r["validation_quality_eligible"] for r in relevant):
                eligible.append(value)
        selected_lambda = max(eligible) if eligible else None
    write_json(
        destination,
        {
            "frozen_utc": datetime.now(UTC).isoformat(),
            "purpose": "locked accuracy-gate evaluation; no wall-meter energy selection",
            "shared_frontend_bundle": f"h{args.hidden_sizes[0]}-s11/model.lf",
            "family_selection_sha256": (
                sha256(args.root / "family-selection.json")
                if (args.root / "family-selection.json").exists()
                else None
            ),
            "quality_references": references,
            "configurations": configs,
            "validation_comparisons": comparisons,
            "primary_incremental_lambda": selected_lambda,
            "threshold_selection": "largest sparse lambda passing the 1 pp bound across seeds",
            "native_executable_sha256": sha256(args.native),
            "prepared_metadata_sha256": sha256(args.prepared / "metadata.json"),
            "implementation_sources_sha256": {
                str(path): sha256(path)
                for path in sorted(
                    list(Path("native").rglob("*.cpp"))
                    + list(Path("native").rglob("*.hpp"))
                    + [
                        Path("CMakeLists.txt"),
                        Path("src/learnedfilter/export.py"),
                        Path("src/learnedfilter/model.py"),
                    ]
                )
            },
            "analysis_sources_sha256": {
                path: sha256(path)
                for path in (
                    str(args.plan),
                    "src/learnedfilter/statistics.py",
                    "src/learnedfilter/io.py",
                    "src/learnedfilter/corpus.py",
                    "src/learnedfilter/dataset.py",
                    "src/learnedfilter/features.py",
                    "scripts/freeze_selection.py",
                    "scripts/prepare_evaluation.py",
                    "scripts/analyze_results.py",
                    "scripts/evaluate_test.py",
                    "scripts/evaluate_stress.py",
                    "scripts/verify_pcm.py",
                )
            },
            "bootstrap": {
                "unit": "speaker",
                "resamples": 10000,
                "seed": 20261206,
                "one_sided_upper": "95th percentile",
                "two_sided": "2.5th/97.5th percentiles",
            },
            "test_selection_policy": "evaluate all frozen settings without test-based selection",
            "energy_claim_status": "optional future study; measurement hooks retained",
        },
    )
    print("Frozen:", destination, "SHA256", sha256(destination), flush=True)


if __name__ == "__main__":
    main()
