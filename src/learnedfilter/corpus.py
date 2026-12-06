"""Export audited standardized features or decoded PCM for native resident replay."""

import struct
from pathlib import Path

import numpy as np

from learnedfilter.dataset import load_split
from learnedfilter.features import log_mel, read_pcm
from learnedfilter.io import read_json, sha256, write_json


def verify_corpus(prepared: Path, corpus: Path, split: str) -> dict:
    metadata = read_json(str(corpus) + ".json")
    if (
        metadata["split"] != split
        or metadata["prepared_metadata_sha256"] != sha256(prepared / "metadata.json")
        or metadata["clips_metadata_sha256"] != sha256(prepared / f"{split}_clips.json")
        or metadata["sha256"] != sha256(corpus)
    ):
        raise ValueError(f"Corpus provenance mismatch: {corpus}")
    return metadata


def export_corpus(prepared: Path, split: str, output: Path, pcm_root: Path | None = None):
    features, targets, metadata = load_split(prepared, split)
    records = read_json(prepared / f"{split}_clips.json")["clips"]
    with np.load(prepared / "frontend.npz", allow_pickle=False) as front:
        mean, scale = front["mean"], front["scale"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(
            struct.pack(
                "<8sIII",
                b"LFCORP01",
                len(targets),
                16000 if pcm_root else 98,
                1 if pcm_root else 40,
            )
        )
        stream.write(np.asarray(targets, dtype="<u4").tobytes())
        if pcm_root:
            for record in records:
                path = (pcm_root / record["path"]).resolve()
                if not path.is_relative_to(pcm_root.resolve()) or sha256(path) != record["sha256"]:
                    raise ValueError("PCM changed since dataset audit")
                samples = read_pcm(path)
                resident = np.zeros(16000, dtype="<f4")
                resident[: min(len(samples), 16000)] = samples[:16000]
                stream.write(resident.tobytes())
        else:
            for start in range(0, len(features), 512):
                values = (features[start : start + 512] - mean) / scale
                stream.write(np.asarray(values, dtype="<f4").tobytes())
    write_json(
        output.with_suffix(output.suffix + ".json"),
        {
            "format": "LFCORP01",
            "split": split,
            "clips": len(targets),
            "content": "resident_pcm" if pcm_root else "standardized_features",
            "sha256": sha256(output),
            "prepared_metadata_sha256": sha256(prepared / "metadata.json"),
            "manifest_sha256": metadata["manifest_sha256"],
            "clips_metadata_sha256": sha256(prepared / f"{split}_clips.json"),
        },
    )


def export_stress(prepared: Path, pcm_root: Path, condition: str, output: Path):
    """Predeclared held-out stress: gain .25 or seeded Gaussian noise at 10 dB SNR.

    The padded one-second signal defines RMS. Silent clips remain silent. Additive
    noise is clipped to [-1, 1] without PCM requantization; noise is generated in
    audited clip order with one generator, seed 20261206. No stress-specific tuning.
    """
    if condition not in {"gain", "noise"}:
        raise ValueError("Unknown stress condition")
    _, targets, _ = load_split(prepared, "test")
    records = read_json(prepared / "test_clips.json")["clips"]
    with np.load(prepared / "frontend.npz", allow_pickle=False) as front:
        mean, scale = front["mean"], front["scale"]
    rng = np.random.default_rng(20261206)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(struct.pack("<8sIII", b"LFCORP01", len(targets), 98, 40))
        stream.write(np.asarray(targets, dtype="<u4").tobytes())
        for record in records:
            path = (pcm_root / record["path"]).resolve()
            if not path.is_relative_to(pcm_root.resolve()) or sha256(path) != record["sha256"]:
                raise ValueError("Stress source changed since audit")
            original = read_pcm(path)
            samples = np.zeros(16000, dtype=np.float32)
            samples[: min(16000, len(original))] = original[:16000]
            if condition == "gain":
                samples *= 0.25
            else:
                rms = np.sqrt(np.mean(samples.astype(np.float64) ** 2))
                noise = rng.normal(0, rms / np.sqrt(10), samples.shape)
                samples = np.clip(samples + noise, -1, 1).astype(np.float32)
            features = (log_mel(samples) - mean) / scale
            stream.write(np.asarray(features, dtype="<f4").tobytes())
    write_json(
        output.with_suffix(output.suffix + ".json"),
        {
            "format": "LFCORP01",
            "split": "test",
            "condition": condition,
            "clips": len(targets),
            "seed": 20261206,
            "sha256": sha256(output),
            "noise": "Gaussian, padded RMS, 10 dB expected SNR, clip [-1,1], no requantization",
            "gain": 0.25,
            "silent_policy": "zero-RMS clips remain silent",
            "prepared_metadata_sha256": sha256(prepared / "metadata.json"),
            "clips_metadata_sha256": sha256(prepared / "test_clips.json"),
        },
    )
