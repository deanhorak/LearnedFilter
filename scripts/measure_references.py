"""Descriptive native latency/throughput for the locked, numerically audited references."""

import argparse
import gzip
import json
import os
import random
import subprocess
import time
from pathlib import Path

from learnedfilter.corpus import export_corpus
from learnedfilter.energy import fetch_power, integrate_power
from learnedfilter.io import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/campaign-20261206"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--pcm-root", type=Path, default=Path("data/speech_commands_v0.02"))
    parser.add_argument("--corpus", type=Path, default=Path("data/native/test-pcm.corpus"))
    parser.add_argument(
        "--native", type=Path, default=Path("build/release/learnedfilter_experiment")
    )
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    if len(list(args.root.glob("*/training.json"))) != 12:
        raise ValueError("Wait for all training jobs before measuring")
    frozen = read_json(args.root / "frozen-selection.json")
    if sha256(args.prepared / "metadata.json") != frozen["prepared_metadata_sha256"]:
        raise ValueError("Prepared data changed after selection")
    if sha256(args.native) != frozen["native_executable_sha256"]:
        raise ValueError("Executable changed after selection")
    if not args.corpus.exists():
        export_corpus(args.prepared, "test", args.corpus, args.pcm_root)
    if sha256(args.corpus) != read_json(str(args.corpus) + ".json")["sha256"]:
        raise ValueError("PCM corpus changed")
    output = args.root / "reference-measurements"
    output.mkdir(exist_ok=True)
    seeds = [11, 23, 47]
    random.Random(20261206).shuffle(seeds)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    results = []
    for seed in seeds:
        name = frozen["quality_references"][str(seed)]
        directory = args.root / name
        audit = read_json(directory / "audit.json")
        if not audit["passed"]:
            raise ValueError("Reference failed numeric audit; timing gate remains closed")
        config = next(
            c for c in frozen["configurations"] if c["model"] == name and c["mode"] != "accepted"
        )
        recurrent = name.startswith("h")
        bundle = directory / ("model.lf" if recurrent else "model.bin")
        if sha256(bundle) != config["bundle_sha256"]:
            raise ValueError("Frozen reference changed")
        for paced in (0, 1):
            label = "paced" if paced else "fast"
            destination = output / f"{name}-{label}.json"
            clips = 180 if paced else read_json(str(args.corpus) + ".json")["clips"]
            if not destination.exists():
                command = [
                    "taskset",
                    "-c",
                    str(args.cpu),
                    str(args.native),
                    "benchmark",
                    "--model",
                    str(bundle if recurrent else args.root / "h64-s11/model.lf"),
                    "--data",
                    str(args.corpus),
                    "--out",
                    str(destination),
                    "--paced",
                    str(paced),
                    "--clips",
                    str(clips),
                    "--warmup",
                    "30",
                    "--seed",
                    "20261206",
                ]
                command += ["--mode", "dense"] if recurrent else ["--baseline", str(bundle)]
                print("Measuring", name, label, clips, "clips", flush=True)
                subprocess.run(command, check=True, env=env)
            result = read_json(destination)
            result.update(
                {
                    "model": name,
                    "seed": seed,
                    "cpu": args.cpu,
                    "native_executable_sha256": frozen["native_executable_sha256"],
                    "scope": "one descriptive replay; not a paired speedup or energy comparison",
                }
            )
            if paced:
                raw_path = output / f"{name}-paced-power.json.gz"
                try:
                    if raw_path.exists():
                        with gzip.open(raw_path, "rt") as stream:
                            raw = json.load(stream)
                    else:
                        time.sleep(3)
                        raw = fetch_power(result["unix_start"], result["unix_end"])
                        with gzip.open(raw_path, "wt") as stream:
                            json.dump(raw, stream)
                    if abs(result["unix_end"] - result["unix_start"] - result["seconds"]) > 0.01:
                        raise ValueError("System clock changed relative to steady clock")
                    result["domain_rate_integrals"] = {
                        domain: integrate_power(data, result["unix_start"], result["unix_end"])
                        for domain, data in raw.items()
                    }
                except (ValueError, OSError) as error:
                    result["domain_rate_integrals"] = None
                    result["energy_status"] = str(error)
            results.append(result)
            write_json(
                output / "summary.json",
                {
                    "frozen_selection_sha256": sha256(args.root / "frozen-selection.json"),
                    "cpu": args.cpu,
                    "seed_order": seeds,
                    "clip_order_seed": 20261206,
                    "corpus_sha256": sha256(args.corpus),
                    "runs": results,
                    "scope": "descriptive reference measurements; no comparative energy claim",
                },
            )


if __name__ == "__main__":
    main()
