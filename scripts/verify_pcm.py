"""Verify the frozen primary recognizers through the complete native PCM frontend."""

import argparse
import csv
import gzip
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from learnedfilter.corpus import export_corpus, verify_corpus
from learnedfilter.io import read_json, sha256, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path("runs/recognition-20261206"))
parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
parser.add_argument("--pcm-root", type=Path, default=Path("data/speech_commands_v0.02"))
parser.add_argument("--corpus", type=Path, default=Path("data/native/test-pcm.corpus"))
parser.add_argument("--native", type=Path, default=Path("build/release/learnedfilter_experiment"))
parser.add_argument("--out", type=Path, default=Path("results/2026-12-06-local"))
parser.add_argument("--workers", type=int, default=1)
args = parser.parse_args()
if not 1 <= args.workers <= 32:
    raise ValueError("Use 1 to 32 local evaluation workers")
frozen_path = args.root / "frozen-selection.json"
frozen = read_json(frozen_path)
if sha256(args.native) != frozen["native_executable_sha256"]:
    raise ValueError("Native executable changed")
if sha256(args.prepared / "metadata.json") != frozen["prepared_metadata_sha256"]:
    raise ValueError("Prepared data changed")
for path, digest in frozen["analysis_sources_sha256"].items():
    if sha256(path) != digest:
        raise ValueError("Frozen analysis source changed")
evaluation = read_json(args.root / "test-evaluation.json")
if evaluation["frozen_selection_sha256"] != sha256(frozen_path):
    raise ValueError("Selection changed after feature evaluation")
if not args.corpus.exists():
    export_corpus(args.prepared, "test", args.corpus, args.pcm_root)
corpus_metadata = verify_corpus(args.prepared, args.corpus, "test")
if corpus_metadata["content"] != "resident_pcm":
    raise ValueError("Expected resident PCM")
configs = [
    c
    for c in frozen["configurations"]
    if c["mode"] == "dense"
    or (c["mode"] == "sparse" and c["lambda"] == frozen.get("primary_incremental_lambda"))
]


def evaluate_config(config):
    directory = args.root / config["model"]
    bundle = directory / "model.lf"
    if sha256(bundle) != config["bundle_sha256"]:
        raise ValueError("Frozen model changed")
    prefix = directory / f"pcm-{config['mode']}-{config['lambda']:g}"
    subprocess.run(
        [
            str(args.native),
            "evaluate",
            "--model",
            str(bundle),
            "--data",
            str(args.corpus),
            "--out",
            str(prefix),
            "--mode",
            config["mode"],
            "--lambda",
            str(config["lambda"]),
        ],
        check=True,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
    )
    feature = next(r for r in evaluation["results"] if r["id"] == config["id"])
    if sha256(feature["prefix"] + ".csv") != feature["predictions_sha256"]:
        raise ValueError("Feature predictions changed")
    expected = np.loadtxt(feature["prefix"] + ".csv", delimiter=",", skiprows=1, dtype=np.int64)
    actual = np.loadtxt(str(prefix) + ".csv", delimiter=",", skiprows=1, dtype=np.int64)
    np.testing.assert_array_equal(expected[:, :2], actual[:, :2])
    record = {
        "id": config["id"],
        "clips": len(actual),
        "feature_pcm_prediction_disagreements": int(np.sum(expected[:, 2] != actual[:, 2])),
        "native_pcm_accuracy": float(np.mean(actual[:, 1] == actual[:, 2])),
        "native_pcm_predictions_sha256": sha256(str(prefix) + ".csv"),
    }
    print(record, flush=True)
    return record, actual


with ThreadPoolExecutor(max_workers=args.workers) as pool:
    outputs = list(pool.map(evaluate_config, configs))
records = [record for record, _ in outputs]
matrix = {record["id"]: array[:, 2] for record, array in outputs}
args.out.mkdir(parents=True, exist_ok=True)
with gzip.open(args.out / "pcm-predictions.csv.gz", "wt", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["index", "target"] + [c["id"] for c in configs])
    for index, target in enumerate(outputs[0][1][:, 1]):
        writer.writerow([index, int(target)] + [int(matrix[c["id"]][index]) for c in configs])
write_json(
    args.out / "pcm-verification.json",
    {
        "records": records,
        "corpus": corpus_metadata,
        "local_evaluation_workers": args.workers,
        "frozen_selection_sha256": sha256(frozen_path),
        "scope": (
            "All held-out clips, complete native frontend plus recurrence; "
            "dense and validation-selected primary sparse settings only. No retuning."
        ),
    },
)
