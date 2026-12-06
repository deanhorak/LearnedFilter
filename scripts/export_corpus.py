import argparse
from pathlib import Path

from learnedfilter.corpus import export_corpus

parser = argparse.ArgumentParser(description="Prepare a native resident corpus with provenance")
parser.add_argument("--prepared", type=Path, default=Path("data/prepared"))
parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--pcm-root", type=Path)
args = parser.parse_args()
export_corpus(args.prepared, args.split, args.out, args.pcm_root)
