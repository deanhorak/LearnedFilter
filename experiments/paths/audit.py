"""Post-run correctness audit; does not change the frozen outcome analysis."""

import argparse
import csv
import gzip
import json
from pathlib import Path


def rows(path):
    if path.exists():
        handle = path.open()
    else:
        handle = gzip.open(path.with_suffix(".csv.gz"), "rt")
    with handle:
        return list(csv.DictReader(handle))


def audit(directory):
    predictions = rows(directory / "predictions.csv")
    events = rows(directory / "events.csv")
    metadata = json.loads((directory / "models.json").read_text())
    # Independent chronological tuple keys, rather than the native integer
    # encoding. Replay all five baselines through both unannounced switches.
    maximum_error = 0.0
    comparisons = 0
    for order in range(5):
        name = f"fixed{order}" if order else "root"
        counts = {}
        for row in predictions:
            sequence = tuple(int(row[f"event{i}"]) for i in range(4))
            keys = [()] + [sequence[-depth:] for depth in range(1, order + 1)]
            probability = 0.5
            for key in keys:
                zero, one = counts.get(key, (0.0, 0.0))
                probability = (one + 2.0 * probability) / (zero + one + 2.0)
            error = abs(probability - float(row[name]))
            maximum_error = max(maximum_error, error)
            comparisons += 1
            if error > 1e-12:
                raise ValueError(f"Independent prediction mismatch: {name}, trial {row['trial']}")
            label = int(row["label"])
            for key in keys:
                zero, one = counts.get(key, (0.0, 0.0))
                counts[key] = (zero * 0.99 + (1 - label), one * 0.99 + label)
    structural = {}
    for name in ["adaptive", "grow_only", "support_only"]:
        model = metadata["models"][name]
        active = set()
        totals = [0, 0, 0, 0]
        for row in events:
            if row["model"] != name:
                continue
            key, kind = int(row["key"]), int(row["kind"])
            totals[kind] += 1
            if kind == 0:
                if key in active:
                    raise ValueError("Promoted an already active path")
                if name != "support_only" and float(row["utility"]) <= 0.02:
                    raise ValueError("Promoted without paying utility charge")
                active.add(key)
            else:
                if key not in active:
                    raise ValueError("Removed an inactive path")
                active.remove(key)
            if len(active) > 64:
                raise ValueError("Active budget exceeded between snapshots")
        expected = {r["key"] for r in model["records"] if r["active"]}
        if active != expected or len(active) != model["contexts"]:
            raise ValueError("Event replay disagrees with exported active structure")
        if len(model["records"]) - len(active) > 128:
            raise ValueError("Candidate budget exceeded")
        counters = model["counters"]
        for kind, field in enumerate(
            ["promotions", "utility_removals", "stale_removals", "replacements"]
        ):
            if counters[field] != totals[kind]:
                raise ValueError("Event counts disagree with counters")
        if name != "adaptive" and sum(totals[1:]):
            raise ValueError("Disabled maintenance nevertheless removed active paths")
        structural[name] = {"events": sum(totals), "final_active": len(active)}
    return {
        "seed": metadata["seed"],
        "independent_probability_comparisons": comparisons,
        "maximum_absolute_error": maximum_error,
        "structural_replay": structural,
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    results = [audit(args.directory / f"seed-{seed}") for seed in [11, 23, 47, 71, 89]]
    text = json.dumps(results, indent=2, allow_nan=False) + "\n"
    (args.directory / "audit.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
