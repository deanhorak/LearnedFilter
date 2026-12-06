"""Evaluate exactly the frozen configurations on held-out clean features."""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from learnedfilter.corpus import export_corpus, verify_corpus
from learnedfilter.io import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/campaign-20261206"))
    parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
    parser.add_argument("--corpus", type=Path, default=Path("data/native/test.corpus"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--native", type=Path, default=Path("build/release/learnedfilter_experiment")
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        raise ValueError("Use 1 to 32 local evaluation workers")
    frozen_path = args.root / "frozen-selection.json"
    frozen = read_json(frozen_path)
    for path, digest in frozen["analysis_sources_sha256"].items():
        if sha256(path) != digest:
            raise ValueError("Frozen analysis plan changed")
    for path, key in [
        (args.native, "native_executable_sha256"),
        (args.prepared / "metadata.json", "prepared_metadata_sha256"),
    ]:
        if sha256(path) != frozen[key]:
            raise ValueError("Frozen executable/data changed")
    corpus = args.corpus
    if not corpus.exists():
        export_corpus(args.prepared, "test", corpus)
    corpus_metadata = verify_corpus(args.prepared, corpus, "test")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    shared = args.root / frozen.get("shared_frontend_bundle", "h64-s11/model.lf")

    def evaluate_config(config):
        directory = args.root / config["model"]
        recurrent = config["model"].startswith("h")
        bundle = directory / ("model.lf" if recurrent else "model.bin")
        if sha256(bundle) != config["bundle_sha256"]:
            raise ValueError("Frozen bundle changed")
        prefix = directory / f"test-{config['mode']}-{config['lambda']:g}"
        argv = [
            str(args.native),
            "evaluate",
            "--model",
            str(bundle if recurrent else shared),
            "--data",
            str(corpus),
            "--out",
            str(prefix),
        ]
        if recurrent:
            argv += ["--mode", config["mode"], "--lambda", str(config["lambda"])]
        else:
            argv += ["--baseline", str(bundle)]
        if not Path(str(prefix) + ".json").exists():
            subprocess.run(argv, env=env, check=True)
        print(config["id"], read_json(str(prefix) + ".json")["accuracy"], flush=True)
        return {
            "id": config["id"],
            "prefix": str(prefix),
            "predictions_sha256": sha256(str(prefix) + ".csv"),
            "summary_sha256": sha256(str(prefix) + ".json"),
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(evaluate_config, frozen["configurations"]))
    write_json(
        args.root / "test-evaluation.json",
        {
            "frozen_selection_sha256": sha256(frozen_path),
            "corpus_sha256": corpus_metadata["sha256"],
            "local_evaluation_workers": args.workers,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
