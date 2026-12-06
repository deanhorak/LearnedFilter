"""Auditable NumPy oracle and incremental recurrence, not a benchmark runtime."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Weights:
    matrix: np.ndarray
    bias: np.ndarray
    readout: np.ndarray
    readout_bias: np.ndarray
    leak: float = 0.5
    pooling: str = "last"
    gate_bias: np.ndarray | None = None
    zeta: float = 1.0
    nu: float = 0.0

    def __post_init__(self) -> None:
        self.matrix = np.asfortranarray(self.matrix)
        self.bias = np.asarray(self.bias, dtype=self.matrix.dtype)
        self.readout = np.asarray(self.readout, dtype=self.matrix.dtype)
        self.readout_bias = np.asarray(self.readout_bias, dtype=self.matrix.dtype)
        if self.matrix.ndim != 2 or self.readout.ndim != 2:
            raise ValueError("Weight matrices must be two-dimensional")
        hidden, joined = self.matrix.shape
        if self.pooling not in {"last", "mean"}:
            raise ValueError("Unknown temporal pooling")
        if self.gate_bias is not None:
            self.gate_bias = np.asarray(self.gate_bias, dtype=self.matrix.dtype)
            if (
                self.gate_bias.shape != (hidden,)
                or not np.isfinite(self.gate_bias).all()
                or not 0 <= self.zeta <= 1
                or not 0 <= self.nu <= 1
            ):
                raise ValueError("Invalid FastGRNN gates")
        classes, readout_hidden = self.readout.shape
        if (
            joined <= hidden
            or hidden != readout_hidden
            or self.bias.shape != (hidden,)
            or self.readout_bias.shape != (classes,)
        ):
            raise ValueError("Inconsistent weight dimensions")
        if self.matrix.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("Weights must be FP32 or FP64")
        if not 0 < self.leak <= 1 or not all(
            np.isfinite(x).all() for x in (self.matrix, self.bias, self.readout, self.readout_bias)
        ):
            raise ValueError("Weights and leak must be finite; leak must be in (0, 1]")

    @property
    def input_size(self) -> int:
        return self.matrix.shape[1] - self.matrix.shape[0]

    def astype(self, dtype: np.dtype) -> "Weights":
        return Weights(
            *(x.astype(dtype) for x in (self.matrix, self.bias, self.readout, self.readout_bias)),
            leak=self.leak,
            pooling=self.pooling,
            gate_bias=None if self.gate_bias is None else self.gate_bias.astype(dtype),
            zeta=self.zeta,
            nu=self.nu,
        )

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            matrix=self.matrix,
            bias=self.bias,
            readout=self.readout,
            readout_bias=self.readout_bias,
            leak=self.leak,
            pooling=self.pooling,
            gate_bias=np.array([]) if self.gate_bias is None else self.gate_bias,
            zeta=self.zeta,
            nu=self.nu,
        )

    @classmethod
    def load(cls, path: str | Path) -> "Weights":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                data["matrix"],
                data["bias"],
                data["readout"],
                data["readout_bias"],
                float(data["leak"]),
                str(data["pooling"]) if "pooling" in data else "last",
                data["gate_bias"] if "gate_bias" in data and data["gate_bias"].size else None,
                float(data["zeta"]) if "zeta" in data else 1.0,
                float(data["nu"]) if "nu" in data else 0.0,
            )


class RecurrentFilter:
    """All modes advance hidden state each frame, including frames with no changes.

    dense: raw u, no detection. accepted: recompute from q every frame.
    sparse: always apply columns. hybrid: dispatch by an explicit crossover.
    """

    def __init__(
        self,
        weights: Weights,
        mode: str = "dense",
        threshold=0.0,
        crossover: int | None = None,
        rebuild_interval: int | None = None,
    ):
        if mode not in {"dense", "accepted", "sparse", "hybrid"}:
            raise ValueError(f"Unknown mode: {mode}")
        self.weights, self.mode = weights, mode
        self.threshold = np.broadcast_to(
            np.asarray(threshold, dtype=weights.matrix.dtype), (weights.matrix.shape[1],)
        ).copy()
        if np.any(self.threshold < 0) or not np.isfinite(self.threshold).all():
            raise ValueError("Thresholds must be finite and nonnegative")
        if mode == "hybrid" and (crossover is None or not 0 <= crossover <= len(self.threshold)):
            raise ValueError("Hybrid mode requires an explicit crossover in [0, D+H]")
        if rebuild_interval is not None and rebuild_interval < 1:
            raise ValueError("Rebuild interval must be positive")
        self.crossover, self.rebuild_interval = crossover, rebuild_interval
        self.reset()

    def reset(self) -> None:
        w = self.weights
        self.hidden = np.zeros(w.matrix.shape[0], dtype=w.matrix.dtype)
        self.hidden_sum = self.hidden.copy()
        self.accepted = np.zeros(w.matrix.shape[1], dtype=w.matrix.dtype)
        self.accumulator = w.bias.copy()
        self.joined = self.accepted.copy()
        self.changed_count = 0
        self.used_dense = False
        self.frames = 0

    def step(self, frame: np.ndarray) -> np.ndarray:
        w = self.weights
        frame = np.asarray(frame, dtype=w.matrix.dtype)
        if frame.shape != (w.input_size,) or not np.isfinite(frame).all():
            raise ValueError("Invalid input frame")
        self.joined[: w.input_size] = frame
        self.joined[w.input_size :] = self.hidden
        self.frames += 1
        if self.mode == "dense":
            self.accumulator = w.bias + w.matrix @ self.joined
            self.changed_count = 0  # Dense execution performs no detection.
            self.used_dense = True
        else:
            delta = self.joined - self.accepted
            changed = np.flatnonzero(np.abs(delta) > self.threshold)
            self.changed_count = len(changed)
            self.accepted[changed] = self.joined[changed]
            rebuild = self.rebuild_interval is not None and self.frames % self.rebuild_interval == 0
            self.used_dense = (
                self.mode == "accepted"
                or rebuild
                or (self.mode == "hybrid" and len(changed) > self.crossover)
            )
            if self.used_dense:
                # Never substitute raw joined values here: the invariant is b + M q.
                self.accumulator = w.bias + w.matrix @ self.accepted
            else:
                for j in changed:  # Ascending, contiguous columns (Fortran layout).
                    self.accumulator += w.matrix[:, j] * delta[j]
        if w.gate_bias is None:
            self.hidden = (1 - w.leak) * self.hidden + w.leak * np.tanh(self.accumulator)
        else:
            gate = 1 / (1 + np.exp(-(self.accumulator + w.gate_bias - w.bias)))
            self.hidden = gate * self.hidden + (w.zeta * (1 - gate) + w.nu) * np.tanh(
                self.accumulator
            )
        self.hidden_sum += self.hidden
        return self.hidden.copy()

    def logits(self) -> np.ndarray:
        state = (
            self.hidden_sum / max(1, self.frames) if self.weights.pooling == "mean" else self.hidden
        )
        return self.weights.readout @ state + self.weights.readout_bias

    def run(self, features: np.ndarray) -> np.ndarray:
        if len(features) == 0:
            raise ValueError("A clip must have at least one frame")
        self.reset()
        for frame in features:
            self.step(frame)
        return self.logits()


def random_weights(
    seed: int = 11, inputs: int = 40, hidden: int = 128, classes: int = 35
) -> Weights:
    """Small stable random weights for correctness tests only; never trained results."""
    rng = np.random.default_rng(seed)
    return Weights(
        (rng.normal(size=(hidden, inputs + hidden)) * 0.03).astype(np.float32),
        rng.normal(0, 0.01, hidden).astype(np.float32),
        rng.normal(0, 0.03, (classes, hidden)).astype(np.float32),
        np.zeros(classes, dtype=np.float32),
    )
