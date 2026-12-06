"""Exercise selection/provenance/publication on tiny fixtures, never real test scores."""

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from learnedfilter.corpus import export_corpus
from learnedfilter.io import read_json, write_json

NATIVE = os.environ.get("LEARNEDFILTER_NATIVE_BIN")
pytestmark = pytest.mark.skipif(not NATIVE, reason="Set LEARNEDFILTER_NATIVE_BIN")


@pytest.mark.parametrize("repair", [False, True])
def test_frozen_campaign_pipeline(prepared_dataset, tiny_dataset, tmp_path, repair):
    pytest.importorskip("torch")
    from learnedfilter.training import train

    repository = Path(__file__).parents[1]
    with (repository / "configs/speech_commands.toml").open("rb") as stream:
        config = tomllib.load(stream)
    root, corpus, report = tmp_path / "runs", tmp_path / "corpora", tmp_path / "report"
    for seed in (11, 23, 47):
        for hidden in (128,) if repair else (64, 128):
            train(
                prepared_dataset,
                root / f"h{hidden}-s{seed}",
                config,
                hidden,
                seed,
                epochs=1,
                family="fastgrnn_mean" if repair else "recurrent",
            )
        for family in ("summary", "cnn"):
            train(
                prepared_dataset,
                root / f"{family}-s{seed}",
                config,
                64,
                seed,
                epochs=1,
                family=family,
            )
    for split in ("train", "validation"):
        export_corpus(prepared_dataset, split, corpus / f"{split}.corpus")
    executable = str(Path(NATIVE).with_name("learnedfilter_experiment"))
    common = ["--root", str(root), "--prepared", str(prepared_dataset), "--native", executable]
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )

    def run(script, options):
        return subprocess.run(
            [sys.executable, str(repository / "scripts" / script), *options],
            cwd=repository,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

    selection_options = ["--hidden-sizes", "128", "--sparse-thresholds"] if repair else []
    run("prepare_evaluation.py", common + ["--corpus", str(corpus)] + selection_options)
    # Cached predictions cannot acquire a new executable identity on reuse.
    provenance = root / "h128-s11/evaluation-inputs.json"
    original = read_json(provenance)
    write_json(provenance, {**original, "native_executable_sha256": "changed"})
    with pytest.raises(subprocess.CalledProcessError):
        run("prepare_evaluation.py", common + ["--corpus", str(corpus)] + selection_options)
    write_json(provenance, original)
    run("audit_baselines.py", common)
    assert not (corpus / "test.corpus").exists()
    run("freeze_selection.py", common + selection_options)
    frozen = read_json(root / "frozen-selection.json")
    assert len(frozen["configurations"]) == (39 if repair else 48)
    # A frozen plan is immutable, and test predictions require that exact lock.
    with pytest.raises(subprocess.CalledProcessError):
        run("freeze_selection.py", common)
    run("evaluate_test.py", common + ["--corpus", str(corpus / "test.corpus"), "--workers", "2"])
    run(
        "verify_pcm.py",
        common
        + [
            "--pcm-root",
            str(tiny_dataset),
            "--corpus",
            str(corpus / "test-pcm.corpus"),
            "--out",
            str(report),
            "--workers",
            "2",
        ],
    )
    assert all(
        row["feature_pcm_prediction_disagreements"] == 0
        for row in read_json(report / "pcm-verification.json")["records"]
    )
    write_json(root / "environment.json", {"fixture": True})
    run(
        "analyze_results.py",
        ["--root", str(root), "--prepared", str(prepared_dataset), "--out", str(report)],
    )
    results = read_json(report / "accuracy.json")
    assert len(results["comparisons"]) == (39 if repair else 48)
    assert len(results["matched_dense_comparisons"]) == (30 if repair else 36)
    assert len(results["sparse_vs_accepted_comparisons"]) == (15 if repair else 6)
    assert (report / "test-predictions.csv.gz").exists()
    evaluation = read_json(root / "test-evaluation.json")
    summary = Path(evaluation["results"][0]["prefix"] + ".json")
    saved_summary = summary.read_bytes()
    summary.write_text("{}")
    with pytest.raises(subprocess.CalledProcessError):
        run(
            "analyze_results.py",
            ["--root", str(root), "--prepared", str(prepared_dataset), "--out", str(report)],
        )
    summary.write_bytes(saved_summary)
    assert len(read_json(report / "simultaneous-quality-band.json")["ids"]) == (
        33 if repair else 36
    )
    run(
        "evaluate_stress.py",
        common
        + [
            "--pcm-root",
            str(tiny_dataset),
            "--corpora",
            str(corpus),
            "--out",
            str(report),
            "--workers",
            "2",
        ],
    )
    assert len(read_json(report / "stress-accuracy.json")["comparisons"]) == (78 if repair else 96)
