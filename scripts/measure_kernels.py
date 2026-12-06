"""Measure controlled activity after training, then select a validated crossover."""

import argparse
import csv
import os
import subprocess
from pathlib import Path

import numpy as np

from learnedfilter.io import sha256, write_json
from learnedfilter.statistics import paired_ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/campaign-20261206"))
    parser.add_argument(
        "--native", type=Path, default=Path("build/release/learnedfilter_experiment")
    )
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    for name in [f"h{h}-s{s}" for h in (64, 128) for s in (11, 23, 47)] + [
        f"{family}-s{s}" for family in ("summary", "cnn") for s in (11, 23, 47)
    ]:
        if not (args.root / name / "training.json").exists():
            raise ValueError("Wait for every training job to finish before timing")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for hidden in (64, 128):
        bundle = args.root / f"h{hidden}-s11/model.lf"
        output = args.root / f"kernel-h{hidden}.csv"
        if not output.exists():
            subprocess.run(
                [
                    "taskset",
                    "-c",
                    str(args.cpu),
                    str(args.native),
                    "sweep",
                    "--model",
                    str(bundle),
                    "--out",
                    str(output),
                    "--blocks",
                    "10",
                    "--iterations",
                    "20000",
                ],
                check=True,
                env=env,
            )
        with output.open() as stream:
            rows = list(csv.DictReader(stream))
        summaries = []
        crossover = -1
        for changed in range(hidden + 41):
            times = {
                mode: np.array(
                    [
                        float(r["nanoseconds"])
                        for r in sorted(rows, key=lambda r: int(r["block"]))
                        if r["mode"] == mode and int(r["changed"]) == changed
                    ]
                )
                for mode in ("dense", "accepted", "sparse")
            }
            ratio = paired_ratio(times["accepted"], times["sparse"])
            summaries.append(
                {
                    "changed": changed,
                    "sparse_to_accepted": ratio,
                    "median_ns": {key: float(np.median(value)) for key, value in times.items()},
                }
            )
            if changed == crossover + 1 and ratio["ratio_upper_95"] < 1:
                crossover = changed
        write_json(
            args.root / f"kernel-h{hidden}.json",
            {
                "hidden": hidden,
                "cpu": args.cpu,
                "crossover": max(crossover, 0),
                "zero_activity_benefit_demonstrated": crossover >= 0,
                "selection": "largest contiguous prefix with one-sided upper ratio below one",
                "comparison": "sparse versus accepted-dense, both include detection/dispatch",
                "raw_sha256": sha256(output),
                "bundle_sha256": sha256(bundle),
                "native_executable_sha256": sha256(args.native),
                "activity": summaries,
                "scope": "controlled affine kernels; not clip accuracy or energy evidence",
            },
        )
        print("Width", hidden, "measured crossover", max(crossover, 0), flush=True)


if __name__ == "__main__":
    main()
