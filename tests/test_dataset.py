import numpy as np
import pytest

from learnedfilter.dataset import LABELS, build_manifest, load_split


def test_manifest_labels_hashes_and_partitions(tiny_dataset):
    result = build_manifest(tiny_dataset, labels=("no", "yes"))
    assert len(LABELS) == 35
    assert result["counts"] == {"train": 2, "validation": 2, "test": 2}
    assert not result["archive_verified"]
    assert all(len(record["sha256"]) == 64 for record in result["clips"])


def test_speaker_leak_is_rejected(tiny_dataset):
    path = tiny_dataset / "validation_list.txt"
    path.write_text("no/speaker1_nohash_0.wav\n")
    with pytest.raises(ValueError, match="crosses splits"):
        build_manifest(tiny_dataset, labels=("no", "yes"))


def test_invalid_split_path_is_rejected(tiny_dataset):
    (tiny_dataset / "validation_list.txt").write_text("../outside.wav\n")
    with pytest.raises(ValueError, match="Invalid split path"):
        build_manifest(tiny_dataset, labels=("no", "yes"))


def test_wrong_archive_is_rejected(tiny_dataset, tmp_path):
    archive = tmp_path / "wrong.tar.gz"
    archive.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        build_manifest(tiny_dataset, archive, labels=("no", "yes"))


def test_preparation_uses_training_statistics(prepared_dataset):
    features, labels, metadata = load_split(prepared_dataset, "train")
    assert features.shape == (2, 98, 40)
    assert labels.tolist() == [0, 1]
    with np.load(prepared_dataset / "frontend.npz", allow_pickle=False) as frontend:
        np.testing.assert_allclose(
            frontend["mean"], features.astype(np.float64).mean(axis=(0, 1)), atol=1e-6
        )
    assert metadata["normalization_split"] == "train"


def test_changed_cache_is_rejected(prepared_dataset):
    np.save(prepared_dataset / "train_labels.npy", np.array([1, 0]))
    with pytest.raises(ValueError, match="artifact changed"):
        load_split(prepared_dataset, "train")
