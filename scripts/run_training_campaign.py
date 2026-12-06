"""Launch the declared six CPU fits on distinct physical cores; no remote processing."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from learnedfilter.io import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("runs/campaign-20261206"))
    parser.add_argument("--cores", default="2,4,6,8,10,11")
    args = parser.parse_args()
    cores = [int(value) for value in args.cores.split(",")]
    if len(cores) != 6 or len(set(cores)) != 6:
        raise ValueError("Provide six distinct physical-core CPU IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        PYTHONUNBUFFERED="1",
    )
    jobs = []
    for (hidden, seed), core in zip(
        [(h, s) for h in (64, 128) for s in (11, 23, 47)], cores, strict=True
    ):
        name = f"h{hidden}-s{seed}"
        output = args.output / name
        if (output / "training.json").exists():
            print(f"Already complete: {name}", flush=True)
            continue
        command = [
            "nice",
            "-n",
            "10",
            "taskset",
            "-c",
            str(core),
            sys.executable,
            "-m",
            "learnedfilter",
            "train",
            "--prepared",
            str(args.prepared),
            "--hidden",
            str(hidden),
            "--seed",
            str(seed),
            "--out",
            str(output),
        ]
        if (output / "checkpoint.pt").exists():
            command.append("--resume")
        log = (args.output / f"{name}.log").open("a")
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        jobs.append((name, core, process, log, output))
        print(f"Started {name}: CPU {core}, PID {process.pid}", flush=True)
    while True:
        status = []
        for name, core, process, _, output in jobs:
            progress = (
                read_json(output / "progress.json") if (output / "progress.json").exists() else {}
            )
            history = progress.get("history", [])
            status.append(
                {
                    "model": name,
                    "cpu": core,
                    "pid": process.pid,
                    "exit_code": process.poll(),
                    "latest_epoch": history[-1] if history else None,
                }
            )
        write_json(
            args.output / "training_jobs.json", {"updated_unix": time.time(), "jobs": status}
        )
        print(status, flush=True)
        if all(process.poll() is not None for _, _, process, _, _ in jobs):
            break
        time.sleep(30)
    for _, _, _, log, _ in jobs:
        log.close()
    if any(process.returncode != 0 for _, _, process, _, _ in jobs):
        raise SystemExit("At least one fit failed; inspect the per-model logs")


if __name__ == "__main__":
    main()
