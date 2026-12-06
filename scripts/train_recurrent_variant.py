"""Local validation-only repair of the inadequate final-frame leaky reference."""

import argparse
import tomllib
from pathlib import Path

from learnedfilter.io import read_json, sha256, write_json
from learnedfilter.training import train

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--family", choices=("leaky_mean", "fastgrnn_mean", "fastgrnn_last"), required=True
)
parser.add_argument("--hidden", type=int, default=128)
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--resume", action="store_true")
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
parser.add_argument("--compile", action="store_true", dest="compile_model")
args = parser.parse_args()
with Path("configs/recurrent_repair.toml").open("rb") as stream:
    config = tomllib.load(stream)
if args.resume and (args.out / "training.json").exists():
    completed = read_json(args.out / "training.json")
    last_epoch = completed["history"][-1]["epoch"]
    if (
        completed["config"] == config
        and completed["family"] == args.family
        and completed["seed"] == args.seed
        and completed["hidden"] == args.hidden
        and completed["weights_sha256"] == sha256(args.out / "weights.npz")
        and completed["prepared_metadata_sha256"] == sha256("data/prepared/metadata.json")
        and (
            last_epoch == config["training"]["max_epochs"]
            or last_epoch - completed["best_epoch"] >= config["training"]["early_stopping_patience"]
        )
    ):
        print("Already complete:", args.out, flush=True)
        raise SystemExit(0)
    raise ValueError("Existing training metadata does not match the requested completed fit")
source = {
    str(p): sha256(p)
    for p in [
        Path("src/learnedfilter/training.py"),
        Path("src/learnedfilter/model.py"),
        Path("configs/recurrent_repair.toml"),
    ]
}
train(
    Path("data/prepared"),
    args.out,
    config,
    hidden=args.hidden,
    seed=args.seed,
    resume=args.resume,
    family=args.family,
    device=args.device,
    compile_model=args.compile_model,
)
write_json(args.out / "training_source.json", source)
