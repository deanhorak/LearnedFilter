"""Export trained models, calibrate on training, and evaluate validation only."""

import argparse
import csv
import os
import subprocess
from pathlib import Path

import numpy as np

from learnedfilter.baselines import export_baseline
from learnedfilter.corpus import verify_corpus
from learnedfilter.experiment import _load_experiment
from learnedfilter.export import export_native, write_bundle
from learnedfilter.io import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/campaign-20261206"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--corpus", type=Path, default=Path("data/native"))
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--seeds", type=int, nargs="+", choices=(11, 23, 47), default=[11, 23, 47])
    parser.add_argument("--sparse-thresholds", action="store_true")
    parser.add_argument(
        "--native", type=Path, default=Path("build/release/learnedfilter_experiment")
    )
    args = parser.parse_args()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    inputs = {
        "native_executable_sha256": sha256(args.native),
        "prepared_metadata_sha256": sha256(args.prepared / "metadata.json"),
        "corpora_sha256": {
            split: verify_corpus(args.prepared, args.corpus / f"{split}.corpus", split)["sha256"]
            for split in ("train", "validation")
        },
    }

    def guard_cached_outputs(directory):
        record = {**inputs, "weights_sha256": sha256(directory / "weights.npz")}
        path = directory / "evaluation-inputs.json"
        if path.exists():
            if read_json(path) != record:
                raise ValueError(f"Evaluation inputs changed: {directory}; use a fresh output")
        elif any((directory / p).exists() for p in ("audit.json", "model.lf", "model.bin")):
            raise ValueError(f"Unversioned cached evaluation: {directory}; use a fresh output")
        else:
            write_json(path, record)

    # These are accuracy/provenance operations, never timing measurements.
    def run(command, model, **options):
        argv = [str(args.native), command, "--model", str(model)]
        for key, value in options.items():
            argv += ["--" + key, str(value)]
        subprocess.run(argv, check=True, env=env)

    for hidden in args.hidden_sizes:
        for seed in args.seeds:
            directory = args.root / f"h{hidden}-s{seed}"
            if not (directory / "training.json").exists():
                print("Not finished:", directory, flush=True)
                continue
            weights, _, _ = _load_experiment(args.prepared, directory)
            guard_cached_outputs(directory)
            preliminary = directory / "uncalibrated.lf"
            if not preliminary.exists():
                with np.load(directory / "frontend.npz", allow_pickle=False) as front:
                    write_bundle(weights, dict(front), np.ones(hidden + 40), preliminary)
            calibration = directory / "calibration"
            calibration.mkdir(exist_ok=True)
            scales = calibration / "scales.bin"
            if not scales.exists():
                run("calibrate", preliminary, data=args.corpus / "train.corpus", out=scales)
            if not (calibration / "calibration.json").exists():
                array = np.fromfile(scales, dtype="<f4")
                if (
                    array.shape != (hidden + 40,)
                    or not np.isfinite(array).all()
                    or np.any(array <= 0)
                ):
                    raise ValueError("Invalid native calibration scales")
                np.savez(calibration / "scales.npz", scale=array)
                write_json(
                    calibration / "calibration.json",
                    {
                        "schema_version": 1,
                        "split": "train",
                        "frames": read_json(args.corpus / "train.corpus.json")["clips"] * 98,
                        "weights_sha256": sha256(directory / "weights.npz"),
                        "prepared_metadata_sha256": sha256(args.prepared / "metadata.json"),
                        "scales_sha256": sha256(calibration / "scales.npz"),
                        "standard_deviation": "population Welford double; constant channels use 1",
                        "implementation": "native C++ dense training traces",
                        "native_executable_sha256": sha256(args.native),
                        "corpus_sha256": sha256(args.corpus / "train.corpus"),
                    },
                )
            bundle = directory / "model.lf"
            if not bundle.exists():
                export_native(args.prepared, directory, calibration, bundle)
            audit = directory / "audit.csv"
            if not audit.exists():
                run("audit", bundle, data=args.corpus / "validation.corpus", out=audit, limit=128)
            with audit.open() as stream:
                rows = list(csv.DictReader(stream))
            audit_summary = {
                "absolute_tolerance": 1e-5,
                "modes": {
                    mode: {
                        key: max(float(row[key]) for row in rows if row["mode"] == mode)
                        for key in ("max_state_error", "max_logit_error", "max_invariant_error")
                    }
                    for mode in ("dense", "accepted", "sparse", "hybrid")
                },
                "prediction_disagreements": sum(
                    int(row["prediction_disagreements"]) for row in rows
                ),
                "audit_sha256": sha256(audit),
                "native_executable_sha256": sha256(args.native),
            }
            audit_summary["passed"] = not audit_summary["prediction_disagreements"] and all(
                v <= 1e-5 for values in audit_summary["modes"].values() for v in values.values()
            )
            write_json(directory / "audit.json", audit_summary)
            candidates = [("dense", 0)] + [
                ("accepted", value) for value in (0, 0.05, 0.1, 0.2, 0.4)
            ]
            candidates.append(("sparse", 0))  # Retain failed numeric diagnostics too.
            if args.sparse_thresholds:
                candidates.extend(("sparse", value) for value in (0.05, 0.1, 0.2, 0.4))
            for mode, value in candidates:
                prefix = directory / f"validation-{mode}-{value:g}"
                if not Path(str(prefix) + ".json").exists():
                    run(
                        "evaluate",
                        bundle,
                        data=args.corpus / "validation.corpus",
                        out=prefix,
                        mode=mode,
                        **{"lambda": value},
                    )
            print("Validated", directory, audit_summary, flush=True)
            write_json(
                directory / "validation-settings.json",
                {
                    "candidates": candidates,
                    "native_executable_sha256": sha256(args.native),
                    "rebuild": 0,
                },
            )
    # A recurrent bundle supplies the shared frontend even when a baseline replaces its engine.
    shared = next(args.root.glob("h*/model.lf"), None)
    if shared is None:
        print("No completed recurrent bundle yet; auxiliary export will run on next invocation")
        return
    for family in ("summary", "cnn"):
        for seed in args.seeds:
            directory = args.root / f"{family}-s{seed}"
            if not (directory / "training.json").exists():
                continue
            metadata = read_json(directory / "training.json")
            if sha256(directory / "weights.npz") != metadata["weights_sha256"]:
                raise ValueError("Baseline weights changed since training")
            if sha256(args.prepared / "metadata.json") != metadata["prepared_metadata_sha256"]:
                raise ValueError("Baseline provenance mismatch")
            guard_cached_outputs(directory)
            baseline = directory / "model.bin"
            if not baseline.exists():
                export_baseline(directory / "weights.npz", baseline)
            prefix = directory / "validation"
            if not Path(str(prefix) + ".json").exists():
                run(
                    "evaluate",
                    shared,
                    data=args.corpus / "validation.corpus",
                    baseline=baseline,
                    out=prefix,
                )
            print("Validated", directory, flush=True)


if __name__ == "__main__":
    main()
