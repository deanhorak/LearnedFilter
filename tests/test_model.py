import numpy as np
import pytest

from learnedfilter.experiment import verify
from learnedfilter.model import RecurrentFilter, Weights, random_weights


def test_zero_threshold_matches_float64_oracle():
    result = verify()
    assert result["passed"], result
    assert not result["supplied_weights"]
    assert len(result["results"]) == 16


def single_unit(bias=0.0, recurrent=0.0):
    return Weights(
        np.array([[1, recurrent]], dtype=np.float32),
        np.array([bias], dtype=np.float32),
        np.ones((1, 1), dtype=np.float32),
        np.zeros(1, dtype=np.float32),
    )


def test_threshold_uses_last_accepted_value_and_strict_comparison():
    model = RecurrentFilter(single_unit(), "sparse", threshold=[0.25, 100])
    for value in (0.0625, 0.125, 0.1875, 0.25):
        model.step([value])
        assert model.changed_count == 0
        assert model.accepted[0] == 0
    model.step([0.3125])
    assert model.changed_count == 1
    assert model.accepted[0] == 0.3125


def test_fallback_uses_accepted_vector():
    weights = Weights(
        np.array([[1, 2, 0]], dtype=np.float32),
        np.zeros(1, dtype=np.float32),
        np.ones((1, 1), dtype=np.float32),
        np.zeros(1, dtype=np.float32),
    )
    model = RecurrentFilter(weights, "hybrid", threshold=[0.1, 0.1, 100], crossover=0)
    model.step([1, 0.05])
    assert model.used_dense
    np.testing.assert_array_equal(model.accepted, [1, 0, 0])
    np.testing.assert_allclose(model.accumulator, [1])


def test_quiet_frames_still_advance_hidden_state():
    model = RecurrentFilter(single_unit(bias=0.5), "sparse", threshold=100)
    first = model.step([0])
    second = model.step([0])
    assert model.changed_count == 0
    assert second[0] > first[0] > 0


@pytest.mark.parametrize("mode", ["accepted", "sparse", "hybrid"])
def test_invariant_and_local_error_bound_with_positive_thresholds(mode):
    weights = random_weights(hidden=8, inputs=3, classes=2).astype(np.float64)
    model = RecurrentFilter(weights, mode, threshold=0.1, crossover=2)
    for frame in np.random.default_rng(47).normal(size=(80, 3)):
        model.step(frame)
        np.testing.assert_allclose(
            model.accumulator, weights.bias + weights.matrix @ model.accepted, atol=1e-12
        )
        assert np.all(np.abs(model.joined - model.accepted) <= 0.1 + 1e-15)
        error = np.abs(weights.matrix @ (model.joined - model.accepted))
        assert np.all(error <= np.abs(weights.matrix) @ model.threshold + 1e-12)


def test_forced_kernels_share_accepted_state():
    weights = single_unit(recurrent=0.125)
    sparse = RecurrentFilter(weights, "sparse", threshold=[0.125, 100])
    accepted = RecurrentFilter(weights, "accepted", threshold=[0.125, 100])
    for value in (0, 0.25, 0.3, 0.5, -0.25, 0):
        np.testing.assert_allclose(sparse.step([value]), accepted.step([value]), atol=1e-7)
        np.testing.assert_array_equal(sparse.accepted, accepted.accepted)


def test_reset_clears_all_clip_state():
    model = RecurrentFilter(random_weights(inputs=3, hidden=8, classes=2), "sparse", threshold=0.1)
    clip = np.ones((7, 3), dtype=np.float32)
    first = model.run(clip)
    model.run(-clip)
    np.testing.assert_array_equal(first, model.run(clip))
    model.reset()
    assert np.count_nonzero(model.hidden) == np.count_nonzero(model.accepted) == 0
    np.testing.assert_array_equal(model.accumulator, model.weights.bias)


def test_periodic_rebuild_and_weight_roundtrip(tmp_path):
    weights = random_weights(inputs=3, hidden=8, classes=2)
    weights.save(tmp_path / "weights.npz")
    loaded = Weights.load(tmp_path / "weights.npz")
    assert loaded.matrix.flags.f_contiguous
    model = RecurrentFilter(loaded, "sparse", threshold=0.1, rebuild_interval=2)
    model.step([1, 2, 3])
    assert not model.used_dense
    model.step([1, 2, 3])
    assert model.used_dense


@pytest.mark.parametrize(
    "kwargs",
    [{"mode": "hybrid"}, {"threshold": -0.1}, {"threshold": float("nan")}, {"rebuild_interval": 0}],
)
def test_reject_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        RecurrentFilter(single_unit(), **kwargs)
