"""Independent conditional-mixture replay and structural accounting audit."""

import argparse
import csv
import gzip
import json
from pathlib import Path


def predictions(folder):
    path = folder / "predictions.csv"
    handle = path.open() if path.exists() else gzip.open(path.with_suffix(".csv.gz"), "rt")
    with handle:
        yield from csv.DictReader(handle)


def audit(folder):
    # Chronological tuple keys are independent of the C++ integer encoding.
    nodes = {}
    maximum = 0.0
    count = 0
    for row in predictions(folder):
        sequence = tuple(int(row[f"x{i}"]) for i in range(4))
        keys = [()] + [sequence[-depth:] for depth in range(1, 5)]
        local, mixed = [0.0] * 5, [0.0] * 5
        for j in range(4, -1, -1):
            zero, one, weight = nodes.get(keys[j], (0.0, 0.0, 0.5))
            local[j] = (one + 0.5) / (zero + one + 1)
            mixed[j] = local[j] if j == 4 else weight * local[j] + (1 - weight) * mixed[j + 1]
        error = abs(mixed[0] - float(row["mixture"]))
        maximum = max(maximum, error)
        if error > 1e-12:
            raise ValueError(f"Mixture mismatch {folder} trial {row['trial']}: {error}")
        label = int(row["label"])
        for j, key in enumerate(keys):
            zero, one, weight = nodes.get(key, (0.0, 0.0, 0.5))
            if j < 4:
                posterior = weight * (local[j] if label else 1 - local[j])
                posterior /= mixed[j] if label else 1 - mixed[j]
                weight = 0.001 + 0.998 * posterior
            nodes[key] = (0.99 * zero + (1 - label), 0.99 * one + label, weight)
        count += 1
    metadata = json.loads((folder / "models.json").read_text())
    for name in ["legacy", "indexed", "bounded", "directed", "retained"]:
        model = metadata["models"][name]
        c = model["counters"]
        active = c["promotions"] - c["utility_removals"] - c["stale_removals"] - c["replacements"]
        if active != model["active"] or active > 64:
            raise ValueError("Active path accounting")
        dormant = c["retirements"] - c["reactivations"] - c["forgotten"]
        if dormant != model["dormant"] or dormant > 64:
            raise ValueError("Dormant accounting")
        for stage, field in [(0, "candidate"), (1, "active"), (2, "dormant")]:
            if sum(r["stage"] == stage for r in model["records"]) != model[field]:
                raise ValueError("Exported record counts")
        if model["candidate"] > 128:
            raise ValueError("Candidate budget")
    with (folder / "learning.csv").open() as handle:
        for row in csv.DictReader(handle):
            if int(row["active"]) > 64 or int(row["candidate"]) > 128 or int(row["dormant"]) > 64:
                raise ValueError("Intermediate budget violation")
    return {
        "seed": metadata["seed"],
        "workload": metadata["workload"],
        "probabilities_checked": count,
        "max_absolute_error": maximum,
        "structure_accounting_pass": True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    results = [
        audit(args.directory / f"seed-{s}" / w)
        for s in [101, 211, 307, 401, 503]
        for w in ["switch", "gaps", "noise"]
    ]
    (args.directory / "audit.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        f"Audited {sum(r['probabilities_checked'] for r in results):,} mixture predictions; "
        f"max absolute error {max(r['max_absolute_error'] for r in results)}; "
        "budgets and accounting pass."
    )


if __name__ == "__main__":
    main()
