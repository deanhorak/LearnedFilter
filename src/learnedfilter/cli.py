"""Commands for the first milestone. There is deliberately no test-tuning command."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np

from learnedfilter.dataset import build_manifest, prepare_features
from learnedfilter.experiment import calibrate, validate, verify
from learnedfilter.io import write_json
from learnedfilter.model import Weights
from learnedfilter.provenance import environment


def main() -> None:
    parser = argparse.ArgumentParser(prog="learnedfilter", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("verify", help="Check recurrence against a float64 oracle")
    check.add_argument(
        "--model", type=Path, help="Optional weights.npz; otherwise synthetic weights"
    )
    check.add_argument("--features", type=Path, help="Optional standardized real features .npy")
    check.add_argument("--out", type=Path)
    env = sub.add_parser("environment", help="Capture software and CPU provenance")
    env.add_argument("--out", type=Path)
    manifest = sub.add_parser("manifest", help="Audit official splits, speakers, labels and hashes")
    manifest.add_argument("--data", type=Path, required=True)
    manifest.add_argument("--archive", type=Path, required=True)
    manifest.add_argument("--out", type=Path, required=True)
    prepare = sub.add_parser("prepare", help="Cache features; fit normalization on train only")
    prepare.add_argument("--data", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    fit = sub.add_parser("train", help="Train a dense recurrent reference on CPU")
    fit.add_argument("--prepared", type=Path, required=True)
    fit.add_argument("--config", type=Path, default=Path("configs/speech_commands.toml"))
    fit.add_argument("--hidden", type=int, choices=(64, 128), default=128)
    fit.add_argument("--seed", type=int, choices=(11, 23, 47), default=11)
    fit.add_argument("--epochs", type=int, help="Override only for shorter development runs")
    fit.add_argument(
        "--resume", action="store_true", help="Resume a trusted local epoch checkpoint"
    )
    fit.add_argument("--out", type=Path, required=True)
    calibration = sub.add_parser(
        "calibrate", help="Fit threshold scales from dense training traces"
    )
    validation = sub.add_parser("validate", help="Explore thresholds on validation only")
    export = sub.add_parser(
        "export", help="Export a model/frontend bundle for native C++ inference"
    )
    export.add_argument("--calibration", type=Path, required=True)
    for command in (calibration, validation, export):
        command.add_argument("--prepared", type=Path, required=True)
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    validation.add_argument("--calibration", type=Path, required=True)
    validation.add_argument("--config", type=Path, default=Path("configs/speech_commands.toml"))
    validation.add_argument("--save-traces", action="store_true")
    args = parser.parse_args()
    result = None
    if args.command == "verify":
        result = verify(
            Weights.load(args.model) if args.model else None,
            np.load(args.features, allow_pickle=False) if args.features else None,
        )
    elif args.command == "environment":
        result = environment()
    elif args.command == "manifest":
        result = build_manifest(args.data, args.archive)
    elif args.command == "prepare":
        prepare_features(args.data, args.manifest, args.out)
    elif args.command == "train":
        from learnedfilter.training import train

        with args.config.open("rb") as stream:
            config = tomllib.load(stream)
        train(args.prepared, args.out, config, args.hidden, args.seed, args.epochs, args.resume)
    elif args.command == "calibrate":
        calibrate(args.prepared, args.model, args.out)
    elif args.command == "export":
        from learnedfilter.export import export_native

        export_native(args.prepared, args.model, args.calibration, args.out)
    elif args.command == "validate":
        with args.config.open("rb") as stream:
            config = tomllib.load(stream)
        result = validate(
            args.prepared,
            args.model,
            args.calibration,
            args.out,
            config["thresholds"]["lambdas"],
            args.save_traces,
        )
        print(json.dumps(result, indent=2))
        return
    if result is not None:
        if args.out:
            write_json(args.out, result)
            print(f"Wrote {args.out}")
        else:
            print(json.dumps(result, indent=2))
        if args.command == "verify" and not result["passed"]:
            raise SystemExit(1)
