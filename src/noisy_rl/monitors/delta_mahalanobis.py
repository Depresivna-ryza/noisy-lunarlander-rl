"""Mahalanobis distance on a window of the last WINDOW observation increments.

A frozen sensor keeps its value constant while the other five keep moving, so the
step-to-step increments expose the failure much earlier than the raw levels do. The
feature stacks the last WINDOW six-sensor increments; the joint Gaussian models
healthy dynamics, and the threshold is calibrated from healthy episode maxima.
"""

from collections import deque
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from noisy_rl.agent import Agent
from noisy_rl.faults import Observation
from noisy_rl.monitor import Monitor, Prediction
from noisy_rl.monitors.mahalanobis import (
    CALIBRATION_EPISODES,
    CALIBRATION_SEED,
    COVARIANCE_REGULARIZATION,
    THRESHOLD_QUANTILE,
    TRAIN_EPISODES,
    TRAIN_SEED,
    healthy_episodes,
)

WINDOW = 15
FEATURE = "increments"

type Matrix = NDArray[np.float64]


def fit_gaussian(training: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    mean = training.mean(axis=0)
    scale = np.maximum(training.std(axis=0), 1e-8)
    standardized = (training - mean) / scale
    covariance = np.cov(standardized, rowvar=False)
    dimensions = training.shape[1]
    precision = np.linalg.solve(
        covariance + COVARIANCE_REGULARIZATION * np.eye(dimensions), np.eye(dimensions)
    )
    return mean, scale, precision


def mahalanobis(features: Matrix, mean: Matrix, scale: Matrix, precision: Matrix) -> Matrix:
    difference = (features - mean) / scale
    squared = np.sum((difference @ precision) * difference, axis=-1)
    return np.sqrt(np.maximum(squared, 0.0))


class DeltaMahalanobisMonitor(Monitor):
    """Mahalanobis distance on the last WINDOW six-sensor observation increments.

    reset() has no history yet, and the first WINDOW steps stay unscored, so their
    prediction is score 0 without an alarm. Scores are distances, not squared
    distances or probabilities.
    """

    name = "delta-mahalanobis"

    mean: Matrix
    scale: Matrix
    precision: Matrix
    threshold: float
    window: int
    prediction: Prediction
    previous: Matrix
    buffer: deque[Matrix]

    def __init__(self, window: int = WINDOW) -> None:
        if window < 2:
            raise ValueError("window must be at least 2.")
        self.window = window

    def windows(self, episodes: list[Matrix]) -> Matrix:
        """All within-episode windows of WINDOW consecutive observation increments."""
        blocks: list[Matrix] = []
        for observations in episodes:
            increments = np.diff(observations, axis=0)
            count = len(increments) - self.window + 1
            if count <= 0:
                continue
            blocks.append(
                np.concatenate(
                    [increments[index : index + count] for index in range(self.window)],
                    axis=1,
                )
            )
        return np.concatenate(blocks)

    def train(self, agent: Agent) -> None:
        training = self.windows(healthy_episodes(agent, TRAIN_EPISODES, TRAIN_SEED))
        calibration = [
            self.windows([episode])
            for episode in healthy_episodes(agent, CALIBRATION_EPISODES, CALIBRATION_SEED)
        ]
        self.fit(training, calibration)

    def fit(self, training: Matrix, calibration: list[Matrix]) -> None:
        """Fit from healthy windows; threshold from one maximum score per episode."""
        self.mean, self.scale, self.precision = fit_gaussian(training)
        maxima = [
            float(mahalanobis(episode, self.mean, self.scale, self.precision).max())
            for episode in calibration
        ]
        self.threshold = float(np.quantile(maxima, THRESHOLD_QUANTILE))
        self.prediction = Prediction(0.0, False)

    def reset(self, observation: Observation) -> Prediction:
        self.previous = np.asarray(observation[:6], dtype=np.float64)
        self.buffer = deque(maxlen=self.window)
        self.prediction = Prediction(0.0, False)
        return self.prediction

    def step(self, action: int, observation: Observation) -> Prediction:
        current = np.asarray(observation[:6], dtype=np.float64)
        self.buffer.append(current - self.previous)
        self.previous = current
        if len(self.buffer) < self.window:
            self.prediction = Prediction(0.0, False)
            return self.prediction
        feature = np.concatenate(list(self.buffer))
        score = float(mahalanobis(feature[None, :], self.mean, self.scale, self.precision)[0])
        self.prediction = Prediction(score, score > self.threshold)
        return self.prediction

    @property
    def settings(self) -> dict[str, object]:
        return {
            "window": self.window,
            "features": f"observation[:6] increments, {self.window} deltas",
            "calibration_unit": "healthy_episode_maximum",
            "train_episodes": TRAIN_EPISODES,
            "calibration_episodes": CALIBRATION_EPISODES,
            "train_seed": TRAIN_SEED,
            "calibration_seed": CALIBRATION_SEED,
            "threshold_quantile": THRESHOLD_QUANTILE,
            "covariance_regularization": COVARIANCE_REGULARIZATION,
            "score": "Mahalanobis distance (square root of quadratic form)",
        }

    def _save(self, folder: Path) -> None:
        path = folder / "monitor.npz"
        np.savez(
            path,
            mean=self.mean,
            scale=self.scale,
            precision=self.precision,
            threshold=self.threshold,
            window=self.window,
            feature=np.asarray(FEATURE),
        )

    @classmethod
    def _load(cls, folder: Path, agent: Agent | None = None) -> "DeltaMahalanobisMonitor":
        path = folder / "monitor.npz"
        monitor = cls()
        with np.load(path, allow_pickle=False) as data:
            monitor.mean = cast(Matrix, data["mean"])
            monitor.scale = cast(Matrix, data["scale"])
            monitor.precision = cast(Matrix, data["precision"])
            monitor.threshold = float(data["threshold"])
            monitor.window = int(data["window"])
            feature = str(data["feature"].item())
            if feature != FEATURE:
                raise ValueError(f"Saved monitor feature {feature!r} is not {FEATURE!r}.")
        monitor.prediction = Prediction(0.0, False)
        return monitor
