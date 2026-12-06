"""Milestone-one trace calibration and validation-only threshold exploration."""

from pathlib import Path

import numpy as np

from learnedfilter.dataset import load_split
from learnedfilter.features import Moments
from learnedfilter.io import read_json, sha256, write_json
from learnedfilter.model import RecurrentFilter, Weights, random_weights
from learnedfilter.provenance import environment


def _load_experiment(prepared: Path, model_dir: Path) -> tuple[Weights, np.ndarray, np.ndarray]:
    metadata = read_json(model_dir / "training.json")
    if sha256(prepared / "metadata.json") != metadata["prepared_metadata_sha256"]:
        raise ValueError("Prepared data do not match the model's training provenance")
    if sha256(model_dir / "weights.npz") != metadata["weights_sha256"]:
        raise ValueError("Model weights changed since training")
    for path in (prepared / "frontend.npz", model_dir / "frontend.npz"):
        if sha256(path) != metadata["frontend_sha256"]:
            raise ValueError("Frontend does not match training")
    with np.load(model_dir / "frontend.npz", allow_pickle=False) as front:
        mean, scale = front["mean"], front["scale"]
    return Weights.load(model_dir / "weights.npz"), mean, scale


def calibrate(prepared: Path, model_dir: Path, output: Path) -> None:
    weights, mean, scale = _load_experiment(prepared, model_dir)
    features, _, _ = load_split(prepared, "train")
    moments = Moments()
    model = RecurrentFilter(weights)
    for clip in features:
        model.reset()
        joined = np.empty((len(clip), weights.matrix.shape[1]), dtype=np.float32)
        for t, frame in enumerate((clip - mean) / scale):
            model.step(frame)
            joined[t] = model.joined
        moments.update(joined)
    _, scales = moments.finish()
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "scales.npz", scale=scales)
    write_json(
        output / "calibration.json",
        {
            "schema_version": 1,
            "split": "train",
            "frames": moments.count,
            "weights_sha256": sha256(model_dir / "weights.npz"),
            "prepared_metadata_sha256": sha256(prepared / "metadata.json"),
            "scales_sha256": sha256(output / "scales.npz"),
            "standard_deviation": "population; constant channels use 1",
        },
    )


def validate(
    prepared: Path,
    model_dir: Path,
    calibration: Path,
    output: Path,
    lambdas: list[float],
    save_traces: bool = False,
) -> dict:
    weights, mean, scale = _load_experiment(prepared, model_dir)
    calibration_meta = read_json(calibration / "calibration.json")
    for key, path in (
        ("weights_sha256", model_dir / "weights.npz"),
        ("prepared_metadata_sha256", prepared / "metadata.json"),
        ("scales_sha256", calibration / "scales.npz"),
    ):
        if sha256(path) != calibration_meta[key]:
            raise ValueError(f"Calibration provenance mismatch: {key}")
    if calibration_meta["split"] != "train":
        raise ValueError("Threshold scales must come from training traces")
    features, targets, _ = load_split(prepared, "validation")
    records = read_json(prepared / "validation_clips.json")["clips"]
    with np.load(calibration / "scales.npz", allow_pickle=False) as data:
        scales = data["scale"]
    output.mkdir(parents=True, exist_ok=False)
    dense = RecurrentFilter(weights)
    models = [RecurrentFilter(weights, "accepted", threshold=value * scales) for value in lambdas]
    histograms = [np.zeros(weights.matrix.shape[1] + 1, dtype=np.int64) for _ in models]
    predictions = np.empty((len(features), len(models) + 1), dtype=np.int64)
    traces = None
    if save_traces:
        traces = np.lib.format.open_memmap(
            output / "validation_dense_u.npy",
            mode="w+",
            dtype=np.float32,
            shape=(*features.shape[:2], len(scales)),
        )
    for i, clip in enumerate(features):
        dense.reset()
        for model in models:
            model.reset()
        for t, frame in enumerate((clip - mean) / scale):
            dense.step(frame)
            if traces is not None:
                traces[i, t] = dense.joined
            for model, histogram in zip(models, histograms, strict=True):
                model.step(frame)
                histogram[model.changed_count] += 1
        predictions[i] = [dense.logits().argmax()] + [m.logits().argmax() for m in models]
    if traces is not None:
        traces.flush()
    np.savez(
        output / "predictions.npz",
        predictions=predictions,
        targets=targets,
        lambdas=np.asarray(lambdas),
    )
    write_json(output / "clips.json", {"clips": records})
    result = {
        "schema_version": 1,
        "split": "validation",
        "clips": len(features),
        "dense_accuracy": float((predictions[:, 0] == targets).mean()),
        "candidates": [
            {
                "lambda": value,
                "accuracy": float((predictions[:, j + 1] == targets).mean()),
                "prediction_disagreements": int((predictions[:, j + 1] != predictions[:, 0]).sum()),
                "changed_coordinate_histogram": histogram.tolist(),
                "mean_activity_fraction": float(
                    np.dot(np.arange(len(histogram)), histogram) / histogram.sum() / len(scales)
                ),
            }
            for j, (value, histogram) in enumerate(zip(lambdas, histograms, strict=True))
        ],
        "weights_sha256": sha256(model_dir / "weights.npz"),
        "calibration_sha256": sha256(calibration / "calibration.json"),
        "prepared_metadata_sha256": sha256(prepared / "metadata.json"),
        "environment": environment(),
        "execution": "dense recomputation on accepted q",
        "status": "exploratory validation; no timing or energy claim; test set unopened",
    }
    write_json(output / "validation.json", result)
    return result


def verify(weights: Weights | None = None, real_features: np.ndarray | None = None) -> dict:
    supplied_weights = weights is not None
    weights = weights or random_weights()
    inputs = weights.input_size
    cases = {
        "silence": np.zeros((98, inputs), dtype=np.float32),
        "slow_ramp": np.repeat(np.linspace(0, 0.1, 98)[:, None], inputs, axis=1).astype(np.float32),
        "alternating": np.repeat((2 * (np.arange(98) % 2) - 1)[:, None], inputs, axis=1).astype(
            np.float32
        ),
        "random": np.random.default_rng(23).normal(0, 0.1, (98, inputs)).astype(np.float32),
    }
    if real_features is not None:
        if real_features.ndim == 2:
            real_features = real_features[None]
        if real_features.ndim != 3 or real_features.shape[2] != inputs:
            raise ValueError("Real features must be standardized [clips, frames, inputs]")
        cases.update({f"real_{i}": clip for i, clip in enumerate(real_features)})
    results = []
    for name, features in cases.items():
        oracle = RecurrentFilter(weights.astype(np.float64))
        states = np.asarray([oracle.step(x) for x in features])
        oracle_logits = oracle.logits()
        for mode in ("dense", "accepted", "sparse", "hybrid"):
            model = RecurrentFilter(weights.astype(np.float32), mode, crossover=8)
            candidate_states, invariant_errors = [], []
            for frame in features:
                candidate_states.append(model.step(frame))
                if mode != "dense":
                    invariant_errors.append(
                        float(
                            np.max(
                                np.abs(
                                    model.accumulator.astype(np.float64)
                                    - (
                                        weights.bias.astype(np.float64)
                                        + weights.matrix.astype(np.float64)
                                        @ model.accepted.astype(np.float64)
                                    )
                                )
                            )
                        )
                    )
            state_error = float(np.max(np.abs(np.asarray(candidate_states) - states)))
            logit_error = float(np.max(np.abs(model.logits() - oracle_logits)))
            invariant_error = max(invariant_errors, default=0.0)
            first = model.run(features)
            model.run(cases["alternating"])
            reset_ok = bool(np.array_equal(first, model.run(features)))
            results.append(
                {
                    "case": name,
                    "mode": mode,
                    "max_state_error": state_error,
                    "max_logit_error": logit_error,
                    "max_invariant_error": invariant_error,
                    "prediction_disagreement": bool(first.argmax() != oracle_logits.argmax()),
                    "reset_ok": reset_ok,
                }
            )
    passed = all(
        max(r["max_state_error"], r["max_logit_error"], r["max_invariant_error"]) <= 1e-5
        and r["reset_ok"]
        and not r["prediction_disagreement"]
        for r in results
    )
    return {
        "schema_version": 1,
        "absolute_tolerance": 1e-5,
        "passed": passed,
        "supplied_weights": supplied_weights,
        "results": results,
        "status": "correctness only; no benchmark result",
    }
