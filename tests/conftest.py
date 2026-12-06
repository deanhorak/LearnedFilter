import wave

import numpy as np
import pytest

from learnedfilter.dataset import build_manifest, prepare_features
from learnedfilter.io import write_json


@pytest.fixture
def tiny_dataset(tmp_path):
    root = tmp_path / "raw"
    validation, test = [], []
    for label_index, label in enumerate(("yes", "no")):
        (root / label).mkdir(parents=True)
        for split_index, split in enumerate(("train", "validation", "test")):
            name = f"speaker{split_index}_nohash_0.wav"
            signal = 0.2 * np.sin(2 * np.pi * (400 + 200 * label_index) * np.arange(16000) / 16000)
            with wave.open(str(root / label / name), "wb") as audio:
                audio.setparams((1, 2, 16000, 16000, "NONE", "not compressed"))
                audio.writeframes((signal * 32767).astype("<i2").tobytes())
            if split == "validation":
                validation.append(f"{label}/{name}")
            elif split == "test":
                test.append(f"{label}/{name}")
    (root / "validation_list.txt").write_text("\n".join(validation) + "\n")
    (root / "testing_list.txt").write_text("\n".join(test) + "\n")
    return root


@pytest.fixture
def prepared_dataset(tiny_dataset, tmp_path):
    manifest = tmp_path / "manifest.json"
    write_json(manifest, build_manifest(tiny_dataset, labels=("no", "yes")))
    output = tmp_path / "prepared"
    prepare_features(tiny_dataset, manifest, output)
    return output
