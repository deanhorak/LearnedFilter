"""Export FP32 weights/frontend/scales to the versioned, pickle-free C++ bundle."""

import struct
from pathlib import Path

import numpy as np

from learnedfilter.experiment import _load_experiment
from learnedfilter.io import read_json, sha256, write_json
from learnedfilter.model import Weights


def write_bundle(weights: Weights, frontend: dict, scales: np.ndarray, path: Path) -> None:
    hidden, joined = weights.matrix.shape
    classes = weights.readout.shape[0]
    if weights.input_size != 40 or not 1 <= hidden <= 4096 or not 1 <= classes <= 4096:
        raise ValueError("Native bundle requires D=40 and hidden/classes in [1, 4096]")
    arrays = [
        weights.matrix.ravel(order="F"),
        weights.bias,
        weights.readout.ravel(order="C"),
        weights.readout_bias,
        frontend["mean"],
        frontend["scale"],
        frontend["window"],
        frontend["mel"].ravel(order="C"),
        scales,
    ]
    sizes = [hidden * joined, hidden, classes * hidden, classes, 40, 40, 400, 40 * 257, joined]
    if any(
        np.asarray(a).size != size or not np.isfinite(a).all()
        for a, size in zip(arrays, sizes, strict=True)
    ):
        raise ValueError("Invalid frontend or scale dimensions/values")
    if np.any(frontend["scale"] <= 0) or np.any(scales <= 0):
        raise ValueError("Scales must be positive")
    path.parent.mkdir(parents=True, exist_ok=True)
    version2 = weights.pooling != "last" or weights.gate_bias is not None
    with path.open("xb") as stream:
        stream.write(
            struct.pack(
                "<8sIIIf",
                b"LFLT0002" if version2 else b"LFLT0001",
                weights.input_size,
                hidden,
                classes,
                weights.leak,
            )
        )
        if version2:
            stream.write(
                struct.pack(
                    "<IIff",
                    int(weights.gate_bias is not None),
                    int(weights.pooling == "mean"),
                    weights.zeta,
                    weights.nu,
                )
            )
        for array in arrays:
            stream.write(np.asarray(array, dtype="<f4").tobytes())
        if weights.gate_bias is not None:
            stream.write(np.asarray(weights.gate_bias, dtype="<f4").tobytes())


def export_native(prepared: Path, model_dir: Path, calibration: Path, output: Path) -> None:
    weights, _, _ = _load_experiment(prepared, model_dir)
    metadata = read_json(calibration / "calibration.json")
    for key, path in (
        ("weights_sha256", model_dir / "weights.npz"),
        ("prepared_metadata_sha256", prepared / "metadata.json"),
        ("scales_sha256", calibration / "scales.npz"),
    ):
        if sha256(path) != metadata[key]:
            raise ValueError(f"Calibration provenance mismatch: {key}")
    if metadata["split"] != "train":
        raise ValueError("Calibration must use training traces")
    with np.load(model_dir / "frontend.npz", allow_pickle=False) as data:
        frontend = {name: data[name] for name in data.files}
    with np.load(calibration / "scales.npz", allow_pickle=False) as data:
        scales = data["scale"]
    write_bundle(weights, frontend, scales, output)
    write_json(
        output.with_suffix(".json"),
        {
            "format": "LFLT0002"
            if weights.pooling != "last" or weights.gate_bias is not None
            else "LFLT0001",
            "bundle_sha256": sha256(output),
            "weights_sha256": metadata["weights_sha256"],
            "calibration_sha256": sha256(calibration / "calibration.json"),
            "prepared_metadata_sha256": metadata["prepared_metadata_sha256"],
            "labels": read_json(prepared / "metadata.json")["labels"],
            "purpose": "native inference; crossover must be measured and supplied separately",
        },
    )
