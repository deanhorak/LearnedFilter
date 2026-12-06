"""Audit final native baseline logits against float64 PyTorch on fixed validation clips."""

import argparse
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch

from learnedfilter.baselines import CausalCNN, SummaryLinear
from learnedfilter.dataset import load_split
from learnedfilter.io import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/campaign-20261206"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument(
        "--native", type=Path, default=Path("build/release/learnedfilter_experiment")
    )
    args = parser.parse_args()
    features, targets, _ = load_split(args.prepared, "validation")
    indices = np.random.default_rng(20261206).choice(
        len(features), min(len(features), 128), replace=False
    )
    with np.load(args.prepared / "frontend.npz") as front:
        real = (features[indices] - front["mean"]) / front["scale"]
    synthetic = np.stack(
        [
            np.zeros((98, 40)),
            np.repeat(np.linspace(0, 0.1, 98)[:, None], 40, axis=1),
            np.repeat((2 * (np.arange(98) % 2) - 1)[:, None], 40, axis=1),
            np.random.default_rng(23).normal(0, 0.1, (98, 40)),
        ]
    ).astype(np.float32)
    inputs = np.concatenate((synthetic, real))
    corpus = args.root / "baseline-audit.corpus"
    if not corpus.exists():
        with corpus.open("xb") as stream:
            stream.write(struct.pack("<8sIII", b"LFCORP01", len(inputs), 98, 40))
            stream.write(np.concatenate((np.zeros(4), targets[indices])).astype("<u4").tobytes())
            stream.write(inputs.astype("<f4").tobytes())
    torch.set_num_threads(1)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    shared = next(args.root.glob("h*/model.lf"))
    for family in ("summary", "cnn"):
        for seed in (11, 23, 47):
            directory = args.root / f"{family}-s{seed}"
            training = read_json(directory / "training.json")
            if sha256(directory / "weights.npz") != training["weights_sha256"]:
                raise ValueError("Model changed since training")
            model = (CausalCNN if family == "cnn" else SummaryLinear)(
                classes=len(read_json(args.prepared / "metadata.json")["labels"])
            )
            with np.load(directory / "weights.npz") as data:
                model.load_state_dict(
                    {k: torch.from_numpy(data[k]) for k in data.files if k != "family"}
                )
            model.eval()
            prefix = directory / "audit-logits"
            if not Path(str(prefix) + ".json").exists():
                subprocess.run(
                    [
                        str(args.native),
                        "evaluate",
                        "--model",
                        str(shared),
                        "--baseline",
                        str(directory / "model.bin"),
                        "--data",
                        str(corpus),
                        "--logits",
                        "1",
                        "--out",
                        str(prefix),
                    ],
                    env=env,
                    check=True,
                )
            actual = np.loadtxt(str(prefix) + ".csv", delimiter=",", skiprows=1)[:, 3:]
            with torch.inference_mode():
                reference32 = model(torch.from_numpy(inputs)).numpy()
                reference64 = model.double()(torch.from_numpy(inputs).double()).numpy()
            errors = np.max(np.abs(actual - reference64), axis=1)
            disagreements = actual.argmax(axis=1) != reference64.argmax(axis=1)
            result = {
                "max_logit_error": float(errors.max()),
                "max_logit_error_vs_training_fp32": float(np.max(np.abs(actual - reference32))),
                "prediction_disagreements": int(disagreements.sum()),
                "absolute_tolerance": 1e-5,
                "passed": bool(errors.max() <= 1e-5 and not disagreements.any()),
                "validation_indices": indices.tolist(),
                "synthetic_cases": 4,
                "per_case_max_logit_error": errors.tolist(),
                "weights_sha256": training["weights_sha256"],
                "native_executable_sha256": sha256(args.native),
                "corpus_sha256": sha256(corpus),
                "oracle": "PyTorch float64 with exactly exported FP32 weights",
            }
            write_json(directory / "audit.json", result)
            print(family, seed, result["max_logit_error"], result["passed"], flush=True)


if __name__ == "__main__":
    main()
