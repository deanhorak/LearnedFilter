"""Fit one declared auxiliary family/seed locally with the shared training loop."""

import argparse
import tomllib
from pathlib import Path

from learnedfilter.training import train

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--family", choices=("summary", "cnn"), required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--resume", action="store_true")
args = parser.parse_args()
with Path("configs/speech_commands.toml").open("rb") as stream:
    config = tomllib.load(stream)
train(
    args.prepared,
    args.out,
    config,
    hidden=64,
    seed=args.seed,
    resume=args.resume,
    family=args.family,
)
