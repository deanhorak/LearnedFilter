"""Evaluate all frozen settings under the two predeclared held-out stress conditions."""

import argparse
import csv
import gzip
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from learnedfilter.corpus import export_stress, verify_corpus
from learnedfilter.io import read_json, sha256, write_json
from learnedfilter.statistics import accuracy_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/campaign-20261206"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--pcm-root", type=Path, default=Path("data/speech_commands_v0.02"))
    parser.add_argument("--corpora", type=Path, default=Path("data/native"))
    parser.add_argument("--out", type=Path, default=Path("results/2026-12-06-local"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--native", type=Path, default=Path("build/release/learnedfilter_experiment")
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        raise ValueError("Use 1 to 32 local evaluation workers")
    frozen_path = args.root / "frozen-selection.json"
    frozen = read_json(frozen_path)
    if sha256(args.native) != frozen["native_executable_sha256"]:
        raise ValueError("Native executable changed after selection")
    if sha256(args.prepared / "metadata.json") != frozen["prepared_metadata_sha256"]:
        raise ValueError("Prepared data changed after selection")
    for path, digest in frozen["analysis_sources_sha256"].items():
        if sha256(path) != digest:
            raise ValueError("Frozen analysis plan changed")
    records = read_json(args.prepared / "test_clips.json")["clips"]
    speakers = [r["speaker"] for r in records]
    labels = read_json(args.prepared / "metadata.json")["labels"]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    args.out.mkdir(parents=True, exist_ok=True)
    rows, recalls, provenance = [], [], {}
    for condition in ("gain", "noise"):
        corpus = args.corpora / f"test-{condition}.corpus"
        if not corpus.exists():
            export_stress(args.prepared, args.pcm_root, condition, corpus)
        provenance[condition] = verify_corpus(args.prepared, corpus, "test")
        if provenance[condition].get("condition") != condition:
            raise ValueError("Stress condition mismatch")

        def evaluate_config(config, condition=condition, corpus=corpus):
            directory = args.root / config["model"]
            recurrent = config["model"].startswith("h")
            bundle = directory / ("model.lf" if recurrent else "model.bin")
            if sha256(bundle) != config["bundle_sha256"]:
                raise ValueError("Frozen model changed")
            prefix = directory / f"stress-{condition}-{config['mode']}-{config['lambda']:g}"
            if not Path(str(prefix) + ".json").exists():
                command = [
                    str(args.native),
                    "evaluate",
                    "--model",
                    str(
                        bundle
                        if recurrent
                        else args.root / frozen.get("shared_frontend_bundle", "h64-s11/model.lf")
                    ),
                    "--data",
                    str(corpus),
                    "--out",
                    str(prefix),
                ]
                if recurrent:
                    command += ["--mode", config["mode"], "--lambda", str(config["lambda"])]
                else:
                    command += ["--baseline", str(bundle)]
                subprocess.run(command, env=env, check=True)
            prediction = np.loadtxt(str(prefix) + ".csv", delimiter=",", skiprows=1, dtype=np.int64)
            print(condition, config["id"], read_json(str(prefix) + ".json")["accuracy"], flush=True)
            return config["id"], prediction

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            predictions = dict(pool.map(evaluate_config, frozen["configurations"]))
        for config in frozen["configurations"]:
            key = config["id"]
            candidate = predictions[key]
            name = frozen["quality_references"][str(config["seed"])]
            mode = "dense" if name.startswith("h") else name.split("-")[0]
            reference = predictions[f"{name}-{mode}-0"]
            np.testing.assert_array_equal(candidate[:, :2], reference[:, :2])
            rows.append(
                {
                    "condition": condition,
                    "id": key,
                    "quality_reference": name,
                    **accuracy_loss(reference[:, 2], candidate[:, 2], candidate[:, 1], speakers),
                }
            )
            for target, label in enumerate(labels):
                selected = candidate[:, 1] == target
                recalls.append(
                    {
                        "condition": condition,
                        "id": key,
                        "label": label,
                        "clips": int(selected.sum()),
                        "recall": float(np.mean(candidate[selected, 2] == target)),
                    }
                )
        with gzip.open(args.out / f"{condition}-predictions.csv.gz", "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["path", "speaker", "target"] + [c["id"] for c in frozen["configurations"]]
            )
            for i, record in enumerate(records):
                writer.writerow(
                    [record["path"], record["speaker"], labels.index(record["label"])]
                    + [int(predictions[c["id"]][i, 2]) for c in frozen["configurations"]]
                )
    write_json(
        args.out / "stress-accuracy.json",
        {
            "frozen_selection_sha256": sha256(frozen_path),
            "conditions": provenance,
            "local_evaluation_workers": args.workers,
            "comparisons": rows,
            "scope": "secondary stress; no selection or tuning on these scores",
        },
    )
    write_json(args.out / "stress-per-class-recall.json", {"records": recalls})


if __name__ == "__main__":
    main()
