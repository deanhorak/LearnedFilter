"""Randomized equal-work native replay with local RAPL telemetry, never wall energy."""

import argparse
import gzip
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

from learnedfilter.energy import fetch_power, integrate_power
from learnedfilter.io import read_json, sha256, write_json
from learnedfilter.statistics import paired_ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="Frozen JSON with reference/candidate native option dictionaries",
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--native", type=Path, default=Path("build/release/learnedfilter_experiment")
    )
    parser.add_argument("--cpu", type=int, default=2)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--paced", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    if args.blocks < 10 or args.seconds < 180:
        raise ValueError("Energy campaign requires at least ten blocks and 180 seconds per run")
    plan = read_json(args.plan)
    args.out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(20261206)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if set(plan) != {"reference", "candidate"}:
        raise ValueError("Plan must name exactly reference and candidate")
    allowed = {"model", "baseline", "mode", "lambda", "crossover", "rebuild"}
    for options in plan.values():
        if set(options) - allowed or "model" not in options:
            raise ValueError("Unexpected native option in paired plan")
    manifest = {
        "plan": plan,
        "plan_sha256": sha256(args.plan),
        "data_sha256": sha256(args.data),
        "native_sha256": sha256(args.native),
        "cpu": args.cpu,
        "paced": bool(args.paced),
        "blocks": args.blocks,
        "minimum_seconds": args.seconds,
        "warmup_seconds": 30,
        "random_seed": 20261206,
        "energy_boundary": "RAPL domains, not tower AC",
        "models": {
            str(options[key]): sha256(options[key])
            for options in plan.values()
            for key in ("model", "baseline")
            if key in options
        },
    }
    write_json(args.out / "manifest.json", manifest)

    def run(arm, clips, seed, name, warmup=30):
        destination = args.out / (name + ".json")
        command = [
            "taskset",
            "-c",
            str(args.cpu),
            str(args.native),
            "benchmark",
            "--data",
            str(args.data),
            "--out",
            str(destination),
            "--clips",
            str(clips),
            "--seed",
            str(seed),
            "--paced",
            str(args.paced),
            "--warmup",
            str(warmup),
        ]
        for key, value in plan[arm].items():
            command += ["--" + key, str(value)]
        write_json(args.out / "active.json", {"run": name, "arm": arm, "started_unix": time.time()})
        print("Starting", name, arm, "clips", clips, flush=True)
        subprocess.run(command, env=env, check=True)
        return read_json(destination)

    clips = math.ceil(args.seconds)
    if not args.paced:
        pilots = [
            run(arm, 2000, 20261206, f"pilot-{arm}", warmup=2) for arm in ("reference", "candidate")
        ]
        clips = math.ceil(args.seconds * max(r["clips_per_second"] for r in pilots) * 1.2)
    blocks = []
    for block in range(args.blocks):
        order = ["reference", "candidate"]
        rng.shuffle(order)
        record = {"block": block, "order": order, "clips_per_arm": clips, "runs": {}}
        for arm in order:
            name = f"block-{block:02d}-{arm}"
            result = run(arm, clips, 20261206 + block, name)
            if abs(result["unix_end"] - result["unix_start"] - result["seconds"]) > 0.01:
                raise RuntimeError("System and steady clocks diverged; energy interval is invalid")
            if result["seconds"] < args.seconds:
                raise RuntimeError(
                    "Run below minimum duration; retain outputs and restart with longer plan"
                )
            # Allow the existing collector to close the final normalized storage slot.
            time.sleep(3)
            raw = fetch_power(result["unix_start"], result["unix_end"])
            with gzip.open(args.out / (name + "-power.json.gz"), "wt") as stream:
                json.dump(raw, stream)
            domains = {
                domain: integrate_power(data, result["unix_start"], result["unix_end"])
                for domain, data in raw.items()
            }
            result["energy"] = domains
            record["runs"][arm] = result
            write_json(args.out / (name + "-energy.json"), domains)
        if record["runs"]["reference"]["clips"] != record["runs"]["candidate"]["clips"]:
            raise ValueError("Unequal work within a pair")
        blocks.append(record)
        write_json(args.out / "paired-blocks.json", {"blocks": blocks})
        print("Completed paired block", block, flush=True)
    summaries = {}
    for metric in ("seconds", "cpu_seconds"):
        summaries[metric] = paired_ratio(
            [b["runs"]["reference"][metric] for b in blocks],
            [b["runs"]["candidate"][metric] for b in blocks],
        )
    for domain, dimension in (("package", "power"), ("subzones", "core"), ("subzones", "dram")):
        summaries[dimension + "_joules"] = paired_ratio(
            [b["runs"]["reference"]["energy"][domain]["joules"][dimension] for b in blocks],
            [b["runs"]["candidate"]["energy"][domain]["joules"][dimension] for b in blocks],
        )
    write_json(
        args.out / "summary.json",
        {
            "paired_comparisons": summaries,
            "scope": "domain telemetry includes background load; not calibrated AC wall energy",
            "systematic_and_boundary_uncertainty": "per-run values outside bootstrap intervals",
        },
    )


if __name__ == "__main__":
    main()
