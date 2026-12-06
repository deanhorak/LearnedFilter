import tomllib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from learnedfilter.experiment import calibrate, validate  # noqa: E402
from learnedfilter.model import RecurrentFilter  # noqa: E402
from learnedfilter.training import DenseLeakyRNN, train  # noqa: E402


def test_torch_and_exported_numpy_recurrence_agree():
    torch.manual_seed(11)
    model = DenseLeakyRNN(inputs=3, hidden=8, classes=2)
    features = torch.randn(2, 12, 3)
    with torch.inference_mode():
        expected = model(features).numpy()
    reference = RecurrentFilter(model.export())
    actual = np.stack([reference.run(clip) for clip in features.numpy()])
    np.testing.assert_allclose(actual, expected, atol=2e-7)


def test_train_calibrate_validate_pipeline(prepared_dataset, tmp_path):
    with (Path(__file__).parents[1] / "configs/speech_commands.toml").open("rb") as stream:
        config = tomllib.load(stream)
    model, calibration, output = [
        tmp_path / name for name in ("model", "calibration", "validation")
    ]
    train(prepared_dataset, model, config, hidden=64, seed=11, epochs=1)
    calibrate(prepared_dataset, model, calibration)
    # The validation command must have no dependency on held-out test data.
    (prepared_dataset / "test.npy").unlink()
    result = validate(prepared_dataset, model, calibration, output, [0, 0.1], save_traces=True)
    assert result["split"] == "validation"
    assert result["clips"] == 2
    assert result["candidates"][0]["prediction_disagreements"] == 0
    assert sum(result["candidates"][0]["changed_coordinate_histogram"]) == 196
    assert np.load(output / "validation_dense_u.npy", allow_pickle=False).shape == (2, 98, 104)
