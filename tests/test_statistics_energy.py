import numpy as np
import pytest

from learnedfilter.energy import integrate_power
from learnedfilter.statistics import accuracy_loss, paired_ratio, simultaneous_loss_lower


def test_speaker_bootstrap_preserves_clusters_and_pairing():
    result = accuracy_loss([0, 0, 0], [1, 1, 0], [0, 0, 0], ["a", "a", "b"])
    assert result["accuracy_loss"] == 2 / 3
    assert result["loss_upper_95"] == 1
    exact = accuracy_loss([0, 1], [0, 1], [0, 0], ["a", "b"])
    assert exact["loss_ci95"] == [0, 0]


def test_paired_ratios_resample_complete_blocks():
    result = paired_ratio([1, 20, 3], [2, 40, 6])
    assert result["ratio_ci95"] == [2, 2]
    with pytest.raises(ValueError):
        paired_ratio([0], [1])


def test_simultaneous_band_preserves_perfectly_correlated_columns():
    reference = np.zeros((3, 2), dtype=int)
    candidate = np.array([[1, 1], [1, 1], [0, 0]])
    result = simultaneous_loss_lower(reference, candidate, [0, 0, 0], ["a", "a", "b"])
    assert result["simultaneous_lower_95"][0] == result["simultaneous_lower_95"][1]
    perfect = simultaneous_loss_lower(reference, reference, [0, 0, 0], ["a", "a", "b"])
    assert perfect["simultaneous_lower_95"] == [0, 0]


def test_energy_fractional_endpoints_and_missing_data():
    payload = {"labels": ["time", "power"], "data": [[3, 30], [2, 20], [1, 10]]}
    result = integrate_power(payload, 0.5, 2.5)
    assert result["joules"]["power"] == 40
    assert result["seconds"] == 2
    assert result["boundary_sensitivity_joules"]["power"] == 60
    with pytest.raises(ValueError, match="cover"):
        integrate_power(payload, 0, 4)
    payload["data"][1][1] = None
    with pytest.raises(ValueError, match="Missing"):
        integrate_power(payload, 0.5, 2.5)


def test_no_aggregation_or_nan_energy():
    payload = {"labels": ["time", "power"], "data": [[1, 20], [3, 20]]}
    with pytest.raises(ValueError, match="missing"):
        integrate_power(payload, 0, 3)
    payload["data"] = [[1, np.nan]]
    with pytest.raises(ValueError, match="Missing"):
        integrate_power(payload, 0, 1)
