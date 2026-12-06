"""Scientific checks for resident replay, native calibration and measurement output."""

import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from learnedfilter.corpus import export_corpus, export_stress, verify_corpus
from learnedfilter.export import write_bundle
from learnedfilter.features import Moments
from learnedfilter.model import RecurrentFilter, random_weights

NATIVE = os.environ.get("LEARNEDFILTER_NATIVE_BIN")
pytestmark = pytest.mark.skipif(not NATIVE, reason="Set LEARNEDFILTER_NATIVE_BIN")


@pytest.fixture
def experiment(prepared_dataset, tiny_dataset, tmp_path):
    executable = str(Path(NATIVE).with_name("learnedfilter_experiment"))
    weights = random_weights(hidden=16, classes=2)
    with np.load(prepared_dataset / "frontend.npz") as data:
        frontend = dict(data)
    model = tmp_path / "model.lf"
    write_bundle(weights, frontend, np.ones(56, dtype=np.float32), model)
    features, pcm = tmp_path / "features.corpus", tmp_path / "pcm.corpus"
    export_corpus(prepared_dataset, "validation", features)
    export_corpus(prepared_dataset, "validation", pcm, tiny_dataset)

    def run(command, corpus=features, **options):
        arguments = [executable, command, "--model", str(model), "--data", str(corpus)]
        for key, value in options.items():
            arguments.extend(["--" + key, str(value)])
        return subprocess.run(arguments, text=True, capture_output=True, check=True)

    return run, weights, frontend, features, pcm


def test_native_evaluation_pcm_and_features_agree(experiment, tmp_path):
    run, _, _, features, pcm = experiment
    for mode in ("dense", "accepted", "sparse", "hybrid"):
        prefixes = [tmp_path / f"{mode}-{kind}" for kind in ("features", "pcm")]
        for path, data in zip(prefixes, (features, pcm), strict=True):
            run("evaluate", data, out=path, mode=mode, **{"lambda": 0.1, "crossover": 3})
        assert (
            prefixes[0].with_suffix(".csv").read_text()
            == prefixes[1].with_suffix(".csv").read_text()
        )
        stats = json.loads(prefixes[0].with_suffix(".json").read_text())
        assert sum(stats["histogram"]) == 196


def test_native_calibration_matches_independent_moments(experiment, prepared_dataset, tmp_path):
    run, weights, front, _, _ = experiment
    path = tmp_path / "scale.bin"
    run("calibrate", out=path)
    recurrent, moments = RecurrentFilter(weights), Moments()
    for clip in np.load(prepared_dataset / "validation.npy"):
        recurrent.reset()
        joined = []
        for frame in (clip - front["mean"]) / front["scale"]:
            recurrent.step(frame)
            joined.append(recurrent.joined.copy())
        moments.update(np.asarray(joined))
    _, expected = moments.finish()
    np.testing.assert_allclose(np.fromfile(path, dtype="<f4"), expected, atol=2e-7, rtol=1e-6)


def test_native_audit_and_fast_measurement(experiment, tmp_path):
    run, _, _, _, _ = experiment
    audit = tmp_path / "audit.csv"
    run("audit", out=audit, limit=2, crossover=3)
    with audit.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24
    assert all(float(row["max_state_error"]) < 1e-5 for row in rows)
    assert all(int(row["prediction_disagreements"]) == 0 for row in rows)
    path = tmp_path / "benchmark.json"
    run("benchmark", out=path, clips=3, mode="dense")
    result = json.loads(path.read_text())
    latency = np.fromfile(str(path) + ".latency.bin", dtype="<f8")
    assert len(latency) == 3 * 98
    assert result["p99_seconds"] == np.sort(latency)[int(np.ceil(0.99 * len(latency))) - 1]
    assert result["unix_end"] > result["unix_start"]
    assert result["seconds"] > result["reset_total_seconds"] > 0


def test_corrupt_corpus_rejected(experiment, tmp_path):
    run, _, _, features, _ = experiment
    truncated = tmp_path / "truncated.corpus"
    truncated.write_bytes(features.read_bytes()[:-4])
    with pytest.raises(subprocess.CalledProcessError, match="non-zero"):
        run("evaluate", truncated, out=tmp_path / "bad")


def test_corpus_provenance_rejects_split_leak_and_modified_values(experiment, prepared_dataset):
    _, _, _, features, _ = experiment
    verify_corpus(prepared_dataset, features, "validation")
    with pytest.raises(ValueError, match="provenance"):
        verify_corpus(prepared_dataset, features, "train")
    data = bytearray(features.read_bytes())
    data[-4] ^= 1  # Same valid shape, different feature value.
    features.write_bytes(data)
    with pytest.raises(ValueError, match="provenance"):
        verify_corpus(prepared_dataset, features, "validation")


def test_stress_is_deterministic_and_preserves_labels(prepared_dataset, tiny_dataset, tmp_path):
    paths = [tmp_path / f"noise-{i}.corpus" for i in range(2)]
    for path in paths:
        export_stress(prepared_dataset, tiny_dataset, "noise", path)
    assert paths[0].read_bytes() == paths[1].read_bytes()
    targets = np.frombuffer(paths[0].read_bytes(), dtype="<u4", count=2, offset=20)
    np.testing.assert_array_equal(targets, np.load(prepared_dataset / "test_labels.npy"))


@pytest.mark.parametrize("family", ["summary", "cnn"])
def test_native_baseline_logits_match_torch(experiment, prepared_dataset, tmp_path, family):
    torch = pytest.importorskip("torch")
    from learnedfilter.baselines import CausalCNN, SummaryLinear, export_baseline

    run, _, front, _, _ = experiment
    torch.manual_seed(47)
    torch.set_num_threads(1)
    model = (CausalCNN if family == "cnn" else SummaryLinear)(classes=2)
    weights, native = tmp_path / "weights.npz", tmp_path / "baseline.bin"
    model.export().save(weights)
    export_baseline(weights, native)
    prefix = tmp_path / family
    run("evaluate", out=prefix, baseline=native, logits=1)
    actual = np.loadtxt(prefix.with_suffix(".csv"), delimiter=",", skiprows=1)[:, 3:]
    features = (np.load(prepared_dataset / "validation.npy") - front["mean"]) / front["scale"]
    with torch.inference_mode():
        expected = model(torch.from_numpy(features)).numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-5)
    # Independent stream reset must reproduce both clips, not retain convolution history.
    again = tmp_path / f"{family}-again"
    run("evaluate", out=again, baseline=native, logits=1)
    assert prefix.with_suffix(".csv").read_bytes() == again.with_suffix(".csv").read_bytes()
