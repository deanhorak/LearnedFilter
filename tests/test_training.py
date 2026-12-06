import tomllib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from learnedfilter.experiment import calibrate, validate  # noqa: E402
from learnedfilter.model import RecurrentFilter, Weights  # noqa: E402
from learnedfilter.training import DenseLeakyRNN, FastGRNN, train  # noqa: E402


@pytest.mark.parametrize("model_class", [DenseLeakyRNN, FastGRNN])
@pytest.mark.parametrize("pooling", ["last", "mean"])
def test_torch_and_exported_numpy_recurrence_agree(model_class, pooling):
    torch.manual_seed(11)
    model = model_class(inputs=3, hidden=8, classes=2, pooling=pooling)
    features = torch.randn(2, 12, 3)
    with torch.inference_mode():
        expected = model(features).numpy()
    reference = RecurrentFilter(model.export())
    actual = np.stack([reference.run(clip) for clip in features.numpy()])
    np.testing.assert_allclose(actual, expected, atol=2e-7)


@pytest.mark.parametrize("model_class", [DenseLeakyRNN, FastGRNN])
def test_scripted_training_keeps_gradients_and_exports(model_class, tmp_path):
    torch.manual_seed(23)
    eager = model_class(inputs=3, hidden=8, classes=2, pooling="mean")
    scripted_source = model_class(inputs=3, hidden=8, classes=2, pooling="mean")
    scripted_source.load_state_dict(eager.state_dict())
    scripted = torch.jit.script(scripted_source)
    optimizers = [torch.optim.Adam(m.parameters(), lr=0.001) for m in (eager, scripted)]
    features, targets = torch.randn(4, 12, 3), torch.tensor([0, 1, 1, 0])
    for _ in range(3):
        for model, optimizer in zip((eager, scripted), optimizers, strict=True):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(features), targets).backward()
            optimizer.step()
    for a, b in zip(eager.parameters(), scripted_source.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    path = tmp_path / "weights.npz"
    scripted_source.export().save(path)
    loaded = RecurrentFilter(Weights.load(path))
    with torch.no_grad():
        expected = scripted(features).numpy()
    np.testing.assert_allclose(
        np.stack([loaded.run(c) for c in features.numpy()]), expected, atol=2e-7
    )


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


def test_resume_preserves_training_trajectory(prepared_dataset, tmp_path):
    with (Path(__file__).parents[1] / "configs/speech_commands.toml").open("rb") as stream:
        config = tomllib.load(stream)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    train(prepared_dataset, full, config, hidden=64, seed=11, epochs=2)
    train(prepared_dataset, resumed, config, hidden=64, seed=11, epochs=1)
    train(prepared_dataset, resumed, config, hidden=64, seed=11, epochs=2, resume=True)
    left, right = Weights.load(full / "weights.npz"), Weights.load(resumed / "weights.npz")
    np.testing.assert_array_equal(left.matrix, right.matrix)
    np.testing.assert_array_equal(left.readout, right.readout)
