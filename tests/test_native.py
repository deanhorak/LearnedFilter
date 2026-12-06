"""Run with LEARNEDFILTER_NATIVE_BIN pointing to a freshly built C++ executable."""

import json
import os
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from learnedfilter.export import write_bundle
from learnedfilter.features import hann_window, log_mel, mel_matrix, read_pcm
from learnedfilter.model import RecurrentFilter, random_weights

NATIVE = os.environ.get("LEARNEDFILTER_NATIVE_BIN")
pytestmark = pytest.mark.skipif(
    not NATIVE, reason="Build the C++ target and set LEARNEDFILTER_NATIVE_BIN"
)


@pytest.fixture(params=["leaky_last", "leaky_mean", "fastgrnn_last", "fastgrnn_mean"])
def bundle(tmp_path, request):
    weights = random_weights(hidden=16, classes=3)
    weights.pooling = request.param.split("_")[1]
    if request.param.startswith("fastgrnn"):
        weights.gate_bias = np.linspace(0.9, 1.1, 16).astype(np.float32)
        weights.zeta, weights.nu = 0.73, 0.018
    frontend = {
        "mean": np.linspace(-1, 1, 40).astype(np.float32),
        "scale": np.linspace(1, 2, 40).astype(np.float32),
        "mel": mel_matrix(),
        "window": hann_window(),
    }
    path = tmp_path / "model.lf"
    write_bundle(weights, frontend, np.ones(56, dtype=np.float32), path)
    return weights, frontend, path


@pytest.mark.parametrize("signal", ["silence", "tone", "noise"])
def test_cpp_features_and_all_modes_match_python(bundle, tmp_path, signal):
    weights, frontend, model_path = bundle
    if signal == "silence":
        pcm = np.zeros(16000)
    elif signal == "tone":
        pcm = 0.2 * np.sin(2 * np.pi * 700 * np.arange(16000) / 16000)
    else:
        pcm = np.random.default_rng(23).normal(0, 0.1, 9000)  # Also exercises right padding.
    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, len(pcm), "NONE", "not compressed"))
        audio.writeframes((pcm * 32767).astype("<i2").tobytes())
    features = (log_mel(read_pcm(path)) - frontend["mean"]) / frontend["scale"]
    native_features = json.loads(
        subprocess.check_output([NATIVE, "features", str(model_path), str(path)], text=True)
    )
    np.testing.assert_allclose(native_features, features, atol=3e-6, rtol=1e-6)
    for mode in ("dense", "accepted", "sparse", "hybrid"):
        result = json.loads(
            subprocess.check_output(
                [
                    NATIVE,
                    "infer",
                    str(model_path),
                    str(path),
                    "--mode",
                    mode,
                    "--lambda",
                    "0.1",
                    "--crossover",
                    "3",
                ],
                text=True,
            )
        )
        expected = RecurrentFilter(weights, mode, threshold=0.1, crossover=3).run(features)
        np.testing.assert_allclose(result["logits"], expected, atol=1e-5, rtol=1e-5)
        assert result["label_index"] == expected.argmax()
        assert result["frames"] == 98


def test_cpp_rejects_truncated_bundle(bundle, tmp_path):
    _, _, model_path = bundle
    model_path.write_bytes(model_path.read_bytes()[:-4])
    result = subprocess.run(
        [NATIVE, "infer", str(model_path), str(tmp_path / "missing.wav")],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    assert "byte count" in result.stderr


def test_export_refuses_overwrite(bundle):
    weights, frontend, path = bundle
    with pytest.raises(FileExistsError):
        write_bundle(weights, frontend, np.ones(56, dtype=np.float32), Path(path))


def test_cpp_returns_a_word_from_explicit_label_order(bundle, tmp_path):
    _, _, model_path = bundle
    path, labels = tmp_path / "clip.wav", tmp_path / "labels.txt"
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 16000, "NONE", "not compressed"))
        audio.writeframes(np.zeros(16000, dtype="<i2").tobytes())
    labels.write_text("yes\nno\nstop\n")
    result = json.loads(
        subprocess.check_output(
            [NATIVE, "infer", str(model_path), str(path), "--labels", str(labels)], text=True
        )
    )
    assert result["label"] == ["yes", "no", "stop"][result["label_index"]]
    labels.write_text("yes\n")
    result = subprocess.run(
        [NATIVE, "infer", str(model_path), str(path), "--labels", str(labels)],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1 and "Label count" in result.stderr
