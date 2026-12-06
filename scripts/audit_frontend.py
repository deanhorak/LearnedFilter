"""Check native WAV features against the independent Python frontend on validation."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from learnedfilter.features import log_mel, read_pcm
from learnedfilter.io import read_json, sha256, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
parser.add_argument("--pcm-root", type=Path, default=Path("data/speech_commands_v0.02"))
parser.add_argument("--native", type=Path, default=Path("build/release/learnedfilter"))
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
records = read_json(args.prepared / "validation_clips.json")["clips"]
indices = np.random.default_rng(20261206).choice(len(records), min(32, len(records)), replace=False)
with np.load(args.prepared / "frontend.npz", allow_pickle=False) as front:
    mean, scale = front["mean"], front["scale"]
cases = []
for index in indices:
    record = records[index]
    path = args.pcm_root / record["path"]
    if sha256(path) != record["sha256"]:
        raise ValueError("Validation PCM changed")
    result = subprocess.check_output(
        [str(args.native), "features", str(args.model), str(path)],
        text=True,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
    )
    actual = np.asarray(json.loads(result))
    expected = (log_mel(read_pcm(path)) - mean) / scale
    cases.append(
        {
            "validation_index": int(index),
            "path": record["path"],
            "clip_sha256": record["sha256"],
            "max_absolute_error": float(np.max(np.abs(actual - expected))),
            "passed": bool(np.allclose(actual, expected, atol=3e-6, rtol=1e-6)),
        }
    )
write_json(
    args.out,
    {
        "cases": cases,
        "atol": 3e-6,
        "rtol": 1e-6,
        "seed": 20261206,
        "passed": all(c["passed"] for c in cases),
        "split": "validation",
        "native_executable_sha256": sha256(args.native),
        "bundle_sha256": sha256(args.model),
        "prepared_metadata_sha256": sha256(args.prepared / "metadata.json"),
        "python_frontend_sha256": sha256("src/learnedfilter/features.py"),
    },
)
print(
    "Frontend audit:",
    all(c["passed"] for c in cases),
    "max absolute error",
    max(c["max_absolute_error"] for c in cases),
)
