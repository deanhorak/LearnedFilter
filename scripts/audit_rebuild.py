"""Diagnose FP32 accumulator drift without changing the frozen recognition settings."""

import argparse
import csv
import os
import subprocess
from pathlib import Path

from learnedfilter.io import sha256, write_json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path("runs/recognition-20261206"))
parser.add_argument("--native", type=Path, default=Path("build/release/learnedfilter_experiment"))
parser.add_argument("--corpus", type=Path, default=Path("data/native/validation.corpus"))
args = parser.parse_args()
for directory in sorted(args.root.glob("h128-s*")):
    path = directory / "audit-rebuild8.csv"
    if path.exists():
        raise FileExistsError(path)
    subprocess.run(
        [
            str(args.native),
            "audit",
            "--model",
            str(directory / "model.lf"),
            "--data",
            str(args.corpus),
            "--out",
            str(path),
            "--limit",
            "128",
            "--rebuild",
            "8",
        ],
        check=True,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
    )
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    modes = {
        mode: {
            key: max(float(r[key]) for r in rows if r["mode"] == mode)
            for key in ("max_state_error", "max_logit_error", "max_invariant_error")
        }
        for mode in ("dense", "accepted", "sparse", "hybrid")
    }
    disagreements = sum(int(r["prediction_disagreements"]) for r in rows)
    write_json(
        directory / "audit-rebuild8.json",
        {
            "modes": modes,
            "absolute_tolerance": 1e-5,
            "prediction_disagreements": disagreements,
            "passed": disagreements == 0
            and all(v <= 1e-5 for m in modes.values() for v in m.values()),
            "rebuild_interval": 8,
            "threshold": 0,
            "scope": "Validation-only numerical diagnostic; primary recognition uses rebuild=0.",
            "audit_sha256": sha256(path),
            "native_executable_sha256": sha256(args.native),
            "model_sha256": sha256(directory / "model.lf"),
            "corpus_sha256": sha256(args.corpus),
        },
    )
    print(directory.name, modes["sparse"], "label flips", disagreements, flush=True)
