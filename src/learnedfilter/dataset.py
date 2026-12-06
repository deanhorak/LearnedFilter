"""Audit the original 35-class archive and prepare reproducible feature caches."""

from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

from learnedfilter.features import FRAMES, MELS, Moments, hann_window, log_mel, mel_matrix, read_pcm
from learnedfilter.io import read_json, sha256, write_json

ARCHIVE_URL = "https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
ARCHIVE_SHA256 = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
LABELS = tuple(
    sorted(
        "backward bed bird cat dog down eight five follow forward four go happy house "
        "learn left marvin nine no off on one right seven sheila six stop three tree "
        "two up visual wow yes zero".split()
    )
)


def _read_list(path: Path) -> set[str]:
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if len(lines) != len(set(lines)):
        raise ValueError(f"Duplicate entry in {path.name}")
    for line in lines:
        parts = PurePosixPath(line).parts
        if len(parts) != 2 or ".." in parts or PurePosixPath(line).is_absolute():
            raise ValueError(f"Invalid split path: {line}")
    return set(lines)


def build_manifest(
    root: Path, archive: Path | None = None, labels: tuple[str, ...] = LABELS
) -> dict:
    root = root.resolve()
    if archive is not None and sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("Archive SHA-256 does not match Speech Commands v0.02")
    validation = _read_list(root / "validation_list.txt")
    test = _read_list(root / "testing_list.txt")
    if validation & test:
        raise ValueError("Validation and test lists overlap")
    found_labels = {
        p.parent.name for p in root.glob("*/*.wav") if not p.parent.name.startswith("_")
    }
    if found_labels != set(labels):
        raise ValueError(f"Expected label set {labels}; found {sorted(found_labels)}")
    records, speakers, paths = [], {}, set()
    for label in labels:
        for path in sorted((root / label).glob("*.wav")):
            if not path.resolve().is_relative_to(root):
                raise ValueError("WAV path escapes dataset root")
            relative = path.relative_to(root).as_posix()
            split = (
                "validation" if relative in validation else "test" if relative in test else "train"
            )
            if "_nohash_" not in path.stem:
                raise ValueError(f"Cannot identify speaker: {relative}")
            speaker, utterance = path.stem.split("_nohash_", 1)
            if not speaker or not utterance.isdigit():
                raise ValueError(f"Invalid speaker/utterance identifier: {relative}")
            if speaker in speakers and speakers[speaker] != split:
                raise ValueError(f"Speaker {speaker} crosses splits")
            speakers[speaker] = split
            paths.add(relative)
            records.append(
                {
                    "path": relative,
                    "label": label,
                    "speaker": speaker,
                    "split": split,
                    "sha256": sha256(path),
                }
            )
    missing = (validation | test) - paths
    if missing:
        raise ValueError(f"Split lists reference absent clips: {sorted(missing)[:5]}")
    counts = dict(Counter(record["split"] for record in records))
    if set(counts) != {"train", "validation", "test"}:
        raise ValueError("All three partitions must be nonempty")
    return {
        "schema_version": 1,
        "dataset": "speech_commands_v0.02",
        "labels": list(labels),
        "archive_url": ARCHIVE_URL,
        "archive_sha256": ARCHIVE_SHA256 if archive else None,
        "archive_verified": archive is not None,
        "split_sha256": {
            name: sha256(root / name) for name in ("validation_list.txt", "testing_list.txt")
        },
        "counts": counts,
        "clips": records,
    }


def prepare_features(root: Path, manifest_path: Path, output: Path) -> None:
    manifest = read_json(manifest_path)
    output.mkdir(parents=True, exist_ok=False)
    labels = manifest["labels"]
    moments = Moments()
    for split in ("train", "validation", "test"):
        records = [r for r in manifest["clips"] if r["split"] == split]
        if not records:
            raise ValueError(f"Empty {split} split")
        array = np.lib.format.open_memmap(
            output / f"{split}.npy", mode="w+", dtype=np.float32, shape=(len(records), FRAMES, MELS)
        )
        targets = []
        for i, record in enumerate(records):
            source = (root / record["path"]).resolve()
            if not source.is_relative_to(root.resolve()) or sha256(source) != record["sha256"]:
                raise ValueError(f"Clip changed since manifest audit: {record['path']}")
            array[i] = log_mel(read_pcm(source))
            targets.append(labels.index(record["label"]))
            if split == "train":
                moments.update(array[i])
        array.flush()
        np.save(output / f"{split}_labels.npy", np.asarray(targets, dtype=np.int64))
        write_json(output / f"{split}_clips.json", {"clips": records})
    mean, scale = moments.finish()
    np.savez(
        output / "frontend.npz", mean=mean, scale=scale, mel=mel_matrix(), window=hann_window()
    )
    write_json(
        output / "metadata.json",
        {
            "schema_version": 1,
            "manifest_sha256": sha256(manifest_path),
            "labels": labels,
            "archive_verified": manifest["archive_verified"],
            "normalization_split": "train",
            "frontend": "periodic-hann_htk-mel_peak-triangles_unscaled-power_v1",
            "artifact_sha256": {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()},
        },
    )


def load_split(prepared: Path, split: str) -> tuple[np.ndarray, np.ndarray, dict]:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown split: {split}")
    metadata = read_json(prepared / "metadata.json")
    for name in (f"{split}.npy", f"{split}_labels.npy", f"{split}_clips.json", "frontend.npz"):
        if sha256(prepared / name) != metadata["artifact_sha256"][name]:
            raise ValueError(f"Prepared artifact changed: {name}")
    return (
        np.load(prepared / f"{split}.npy", mmap_mode="r", allow_pickle=False),
        np.load(prepared / f"{split}_labels.npy", allow_pickle=False),
        metadata,
    )
