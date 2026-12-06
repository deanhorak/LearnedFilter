"""Paired inference with speakers and complete run blocks as resampling units."""

import numpy as np


def accuracy_loss(reference, candidate, targets, speakers, *, samples=10000, seed=20261206):
    reference, candidate, targets = map(np.asarray, (reference, candidate, targets))
    if reference.shape != targets.shape or candidate.shape != targets.shape:
        raise ValueError("Predictions must be paired on identical clips")
    _, groups = np.unique(speakers, return_inverse=True)
    if len(groups) != len(targets) or not len(targets):
        raise ValueError("One speaker identifier is required per clip")
    losses = (reference == targets).astype(float) - (candidate == targets)
    numerators = np.bincount(groups, weights=losses)
    denominators = np.bincount(groups)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(
        len(denominators), np.full(len(denominators), 1 / len(denominators)), samples
    )
    boot = (draws @ numerators) / (draws @ denominators)
    return {
        "reference_accuracy": float(np.mean(reference == targets)),
        "candidate_accuracy": float(np.mean(candidate == targets)),
        "prediction_disagreements": int(np.sum(reference != candidate)),
        "accuracy_loss": float(losses.mean()),
        "loss_upper_95": float(np.quantile(boot, 0.95)),
        "loss_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "speakers": len(denominators),
        "clips": len(targets),
        "bootstrap_samples": samples,
        "bootstrap_seed": seed,
    }


def paired_ratio(reference, candidate, *, samples=10000, seed=20261206):
    reference, candidate = np.asarray(reference, dtype=float), np.asarray(candidate, dtype=float)
    if (
        reference.shape != candidate.shape
        or reference.ndim != 1
        or not len(reference)
        or not np.isfinite(reference).all()
        or not np.isfinite(candidate).all()
        or np.any(reference <= 0)
        or np.any(candidate < 0)
    ):
        raise ValueError("Provide finite paired values with positive reference values")
    indices = np.random.default_rng(seed).integers(0, len(reference), (samples, len(reference)))
    boot = candidate[indices].sum(axis=1) / reference[indices].sum(axis=1)
    return {
        "ratio": float(candidate.sum() / reference.sum()),
        "ratio_upper_95": float(np.quantile(boot, 0.95)),
        "ratio_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "paired_blocks": len(reference),
        "bootstrap_samples": samples,
        "bootstrap_seed": seed,
    }


def simultaneous_loss_lower(
    reference, candidate, targets, speakers, *, samples=10000, seed=20261206
):
    """One-sided joint lower band using the maximum centered bootstrap deviation.

    Columns are all predeclared recurrent configurations, paired to each seed's
    validation-selected reference. One common speaker resample preserves their
    dependence and avoids selecting a favorable isolated confidence interval.
    """
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    targets = np.asarray(targets)
    if (
        reference.shape != candidate.shape
        or candidate.ndim != 2
        or candidate.shape[0] != len(targets)
        or candidate.shape[1] == 0
    ):
        raise ValueError("Provide paired [clips, configurations] predictions")
    _, groups = np.unique(speakers, return_inverse=True)
    if len(groups) != len(targets) or not len(targets):
        raise ValueError("One speaker per clip is required")
    losses = (reference == targets[:, None]).astype(float) - (candidate == targets[:, None])
    denominators = np.bincount(groups)
    totals = np.zeros((len(denominators), candidate.shape[1]))
    np.add.at(totals, groups, losses)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(
        len(denominators), np.full(len(denominators), 1 / len(denominators)), samples
    )
    boot = (draws @ totals) / (draws @ denominators)[:, None]
    estimate = losses.mean(axis=0)
    critical = max(0.0, float(np.quantile(np.max(boot - estimate, axis=1), 0.95)))
    return {
        "loss_estimates": estimate.tolist(),
        "simultaneous_lower_95": (estimate - critical).tolist(),
        "critical_max_deviation": critical,
        "configurations": candidate.shape[1],
        "bootstrap_samples": samples,
        "bootstrap_seed": seed,
        "method": "one-sided common-speaker bootstrap maximum centered deviation band",
    }
